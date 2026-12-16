#include "lamer_engine.hpp"
#if defined(LAMER_HAS_GGUF_BACKEND)
#include "gguf_engine.hpp"
#endif
#include "quant_kernels.hpp"
#include "cpu_pool.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <utility>
#include <limits>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <map>
#include <new>
#include <unordered_map>
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__x86_64__)
extern "C" bool lamer_cpu_has_avx2_fma();
extern "C" bool lamer_cpu_has_f16c();
extern "C" float lamer_dot_f32_avx2(const float*,const float*,size_t);
extern "C" float lamer_dot_f16_avx2(const uint8_t*,const float*,size_t);
extern "C" void lamer_axpy_f32_avx2(float*,const float*,float,size_t);
#endif

namespace lamer {
namespace {
constexpr uint32_t MAX_VOCAB=262144, MAX_HIDDEN=8192, MAX_FFN=32768, MAX_LAYERS=128, MAX_CTX=32768;
constexpr uint64_t MAX_FILE=12ULL*1024*1024*1024, MAX_KV=512ULL*1024*1024;
bool bytes(std::ifstream &f, void *p, size_t n) { if (!n) return true; f.read(static_cast<char*>(p), n); return f.good() || static_cast<size_t>(f.gcount())==n; }
bool u32(std::ifstream &f,uint32_t &v) { uint8_t b[4]{}; if(!bytes(f,b,4))return false; v=uint32_t(b[0])|(uint32_t(b[1])<<8)|(uint32_t(b[2])<<16)|(uint32_t(b[3])<<24); return true; }
bool u64(std::ifstream &f,uint64_t &v) { uint8_t b[8]{}; if(!bytes(f,b,8))return false; v=0; for(int i=0;i<8;++i)v|=uint64_t(b[i])<<(i*8); return true; }
bool f32(std::ifstream &f,float &v) { uint32_t b=0; if(!u32(f,b))return false; std::memcpy(&v,&b,4); return std::isfinite(v); }
bool str(std::ifstream &f,std::string &s,uint32_t max) { uint32_t n=0; if(!u32(f,n)||n>max)return false; s.resize(n); return bytes(f,s.data(),n); }
float half(uint16_t h) {
    uint32_t sign=uint32_t(h&0x8000)<<16, e=(h>>10)&31, m=h&1023, b=0;
    if(e==0) { if(!m)b=sign; else { int sh=0; while(!(m&0x400)){m<<=1;++sh;} m&=1023; b=sign|(uint32_t(127-15-sh+1)<<23)|(m<<13); } }
    else if(e==31)b=sign|0x7f800000|(m<<13);
    else b=sign|((e+112)<<23)|(m<<13);
    float v; std::memcpy(&v,&b,4); return v;
}
struct ModelMap {
    const uint8_t *base=nullptr; size_t length=0;
    ~ModelMap(){if(base)::munmap(const_cast<uint8_t*>(base),length);}
    bool openReadOnly(const std::string&path,uint64_t expected,std::string&error){
        if(expected==0||expected>SIZE_MAX){error="Model is too large for this process address space.";return false;}
        int fd=::open(path.c_str(),O_RDONLY|O_CLOEXEC);
        if(fd<0){error="Cannot open model for memory mapping.";return false;}
        struct stat st{};
        if(::fstat(fd,&st)!=0||st.st_size<0||uint64_t(st.st_size)!=expected){
            ::close(fd);error="Model size changed while opening.";return false;
        }
        void *p=::mmap(nullptr,size_t(expected),PROT_READ,MAP_PRIVATE,fd,0);
        const int saved=errno;::close(fd);
        if(p==MAP_FAILED){errno=saved;error="Cannot memory-map model weights.";return false;}
        base=static_cast<const uint8_t*>(p);length=size_t(expected);return true;
    }
};
struct Tensor {
    uint32_t type=0; std::vector<uint64_t> dims; const uint8_t *mapped=nullptr; uint64_t byteCount=0;
    const uint8_t* raw()const{return mapped;}
    float get(uint64_t i) const {
        if(type==0){float v;std::memcpy(&v,raw()+i*4,4);return v;}
        if(type==2)return quant::q4kValue(raw(),size_t(i));
        if(type==3)return quant::q6kValue(raw(),size_t(i));
        uint16_t h;std::memcpy(&h,raw()+i*2,2);return half(h);
    }
};
struct Node { std::map<uint8_t,uint32_t> next; int32_t token=-1; };
bool shape(const Tensor &t,std::initializer_list<uint64_t> d){return t.dims==std::vector<uint64_t>(d);}
float dotF32Weights(const uint8_t*,const float*,size_t);
void norm(const std::vector<float>&x,const Tensor&w,float eps,std::vector<float>&y){
    if(x.empty())throw std::invalid_argument("RMSNorm cannot normalize an empty vector.");
    const float squareSum=dotF32Weights(reinterpret_cast<const uint8_t*>(x.data()),x.data(),x.size());
    const float scale=1.0f/std::sqrt(squareSum/float(x.size())+eps);
    y.resize(x.size());
    if(w.type==0){
        for(size_t i=0;i<x.size();++i){
            float weight=0.0f;std::memcpy(&weight,w.raw()+i*4,4);
            y[i]=(x[i]*scale)*weight;
        }
    }else{
        for(size_t i=0;i<x.size();++i)y[i]=(x[i]*scale)*w.get(i);
    }
}
float dotF32Weights(const uint8_t *a,const float *b,size_t n){
#if defined(__x86_64__)
    if(lamer_cpu_has_avx2_fma())
        return lamer_dot_f32_avx2(reinterpret_cast<const float*>(a),b,n);
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t a0=vdupq_n_f32(0),a1=vdupq_n_f32(0),a2=vdupq_n_f32(0),a3=vdupq_n_f32(0);
    size_t i=0;
    for(;i+16<=n;i+=16){
        a0=vfmaq_f32(a0,vreinterpretq_f32_u8(vld1q_u8(a+i*4)),vld1q_f32(b+i));
        a1=vfmaq_f32(a1,vreinterpretq_f32_u8(vld1q_u8(a+(i+4)*4)),vld1q_f32(b+i+4));
        a2=vfmaq_f32(a2,vreinterpretq_f32_u8(vld1q_u8(a+(i+8)*4)),vld1q_f32(b+i+8));
        a3=vfmaq_f32(a3,vreinterpretq_f32_u8(vld1q_u8(a+(i+12)*4)),vld1q_f32(b+i+12));
    }
    float sum=vaddvq_f32(vaddq_f32(vaddq_f32(a0,a1),vaddq_f32(a2,a3)));
    for(;i<n;++i){float w=0;std::memcpy(&w,a+i*4,4);sum=std::fma(w,b[i],sum);}
    return sum;
#else
    float s0=0,s1=0,s2=0,s3=0;size_t i=0;
    for(;i+4<=n;i+=4){
        float w0=0,w1=0,w2=0,w3=0;
        std::memcpy(&w0,a+i*4,4);std::memcpy(&w1,a+(i+1)*4,4);
        std::memcpy(&w2,a+(i+2)*4,4);std::memcpy(&w3,a+(i+3)*4,4);
        s0=std::fma(w0,b[i],s0);s1=std::fma(w1,b[i+1],s1);
        s2=std::fma(w2,b[i+2],s2);s3=std::fma(w3,b[i+3],s3);
    }
    float sum=(s0+s1)+(s2+s3);
    for(;i<n;++i){float w=0;std::memcpy(&w,a+i*4,4);sum=std::fma(w,b[i],sum);}
    return sum;
#endif
}
float dotFloat(const float* a,const float* b,size_t n) {
    return dotF32Weights(reinterpret_cast<const uint8_t*>(a),b,n);
}
#if defined(__aarch64__) && defined(__ARM_NEON)
float32x4_t half4ToFloat(uint16x4_t input){
    const uint32x4_t bits=vmovl_u16(input);
    const uint32x4_t sign=vshlq_n_u32(vandq_u32(bits,vdupq_n_u32(0x8000U)),16);
    const uint32x4_t exponent=vandq_u32(vshrq_n_u32(bits,10),vdupq_n_u32(31U));
    const uint32x4_t mantissa=vandq_u32(bits,vdupq_n_u32(1023U));
    const uint32x4_t normalExponent=vshlq_n_u32(vaddq_u32(exponent,vdupq_n_u32(112U)),23);
    const uint32x4_t floatMantissa=vshlq_n_u32(mantissa,13);
    const uint32x4_t floatBits=vorrq_u32(sign,vorrq_u32(normalExponent,floatMantissa));
    alignas(16) uint16_t source[4];
    alignas(16) float output[4];
    vst1_u16(source,input);
    vst1q_f32(output,vreinterpretq_f32_u32(floatBits));
    for(unsigned lane=0;lane<4;++lane){
        const unsigned e=source[lane]&0x7c00U;
        if(e==0||e==0x7c00U)output[lane]=half(source[lane]);
    }
    return vld1q_f32(output);
}
#endif
float dotF16Weights(const uint8_t* weights,const float* input,size_t n){
#if defined(__x86_64__)
    if(lamer_cpu_has_avx2_fma()&&lamer_cpu_has_f16c())
        return lamer_dot_f16_avx2(weights,input,n);
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t a0=vdupq_n_f32(0),a1=vdupq_n_f32(0),a2=vdupq_n_f32(0),a3=vdupq_n_f32(0);
    size_t i=0;
    for(;i+16<=n;i+=16){
        const uint16x8_t h0=vreinterpretq_u16_u8(vld1q_u8(weights+i*2));
        const uint16x8_t h1=vreinterpretq_u16_u8(vld1q_u8(weights+(i+8)*2));
        a0=vfmaq_f32(a0,half4ToFloat(vget_low_u16(h0)),vld1q_f32(input+i));
        a1=vfmaq_f32(a1,half4ToFloat(vget_high_u16(h0)),vld1q_f32(input+i+4));
        a2=vfmaq_f32(a2,half4ToFloat(vget_low_u16(h1)),vld1q_f32(input+i+8));
        a3=vfmaq_f32(a3,half4ToFloat(vget_high_u16(h1)),vld1q_f32(input+i+12));
    }
    float sum=vaddvq_f32(vaddq_f32(vaddq_f32(a0,a1),vaddq_f32(a2,a3)));
    for(;i<n;++i){uint16_t h=0;std::memcpy(&h,weights+i*2,2);sum=std::fma(half(h),input[i],sum);}
    return sum;
#else
    float sum=0.0f;
    for(size_t i=0;i<n;++i){uint16_t h=0;std::memcpy(&h,weights+i*2,2);sum=std::fma(half(h),input[i],sum);}
    return sum;
#endif
}
struct Q8Scratch {
    std::vector<int8_t> values;
    std::vector<float> scales;
    std::vector<int16_t> sums;
    size_t valueCount=0;
    void prepare(const std::vector<float>& input) {
        quant::quantizeQ8K(input.data(),input.size(),values,scales,sums);
        valueCount=input.size();
    }
};
bool isKQuant(const Tensor& w) { return w.type==2||w.type==3; }
void mvBatch(const Tensor*const* weights,std::vector<float>*const* outputs,
             size_t count,const std::vector<float>&x,CpuPool*pool=nullptr,
             const Q8Scratch*prepared=nullptr){
    if(!weights||!outputs||!count||count>3)
        throw std::invalid_argument("Invalid batched matrix-vector projection list.");
    std::array<size_t,4> offsets{},q4RowBytes{},q6RowBytes{},taskOffsets{};
    bool needsQ8=false,hasQ4=false;
    for(size_t i=0;i<count;++i) {
        if(!weights[i]||!outputs[i]||weights[i]->dims.size()!=2||
           size_t(weights[i]->dims[1])!=x.size())
            throw std::invalid_argument("Batched projection input width mismatch.");
        const Tensor& w=*weights[i];
        const size_t rows=size_t(w.dims[0]),cols=size_t(w.dims[1]);
        if(rows>SIZE_MAX-offsets[i])
            throw std::invalid_argument("Batched projection row count overflow.");
        offsets[i+1]=offsets[i]+rows;
        outputs[i]->assign(rows,0.0f);
        if(w.type==2)q4RowBytes[i]=quant::q4kByteCount(cols);
        if(w.type==3)q6RowBytes[i]=quant::q6kByteCount(cols);
        needsQ8=needsQ8||isKQuant(w);
        hasQ4=hasQ4||(w.type==2);
    }
    Q8Scratch local;
    const Q8Scratch* q8=prepared;
    if(needsQ8) {
        if(!q8){local.prepare(x);q8=&local;}
        if(q8->valueCount!=x.size())
            throw std::invalid_argument("Prepared Q8_K activation has the wrong width.");
    }
    if(hasQ4) {
        // Q4_K jobs run four adjacent rows together. Other formats stay
        // row-granular, so mixed Q4/Q6/F16/F32 projection batches also benefit.
        for(size_t i=0;i<count;++i) {
            const size_t rows=size_t(weights[i]->dims[0]);
            const size_t tasks=weights[i]->type==2?(rows+3U)/4U:rows;
            if(tasks>SIZE_MAX-taskOffsets[i])
                throw std::invalid_argument("Batched projection task count overflow.");
            taskOffsets[i+1]=taskOffsets[i]+tasks;
        }
        const auto calculateTask=[&](size_t flatTask) {
            size_t job=0;
            while(job+1<count&&flatTask>=taskOffsets[job+1])++job;
            const size_t localTask=flatTask-taskOffsets[job];
            const Tensor& w=*weights[job];
            std::vector<float>& y=*outputs[job];
            const size_t rows=size_t(w.dims[0]),cols=size_t(w.dims[1]);
            if(w.type==2) {
                const size_t firstRow=localTask*4U;
                const size_t rowCount=std::min(size_t(4),rows-firstRow);
                const uint8_t* rowWeights[4]{};
                for(size_t row=0;row<rowCount;++row)
                    rowWeights[row]=w.raw()+(firstRow+row)*q4RowBytes[job];
                quant::q4kDotQ8K4(rowWeights,rowCount,q8->values.data(),
                                  q8->scales.data(),q8->sums.data(),cols,
                                  y.data()+firstRow);
            } else {
                const size_t row=localTask;
                if(w.type==0)y[row]=dotF32Weights(w.raw()+row*cols*4,x.data(),cols);
                else if(w.type==3)y[row]=quant::q6kDotQ8K(w.raw()+row*q6RowBytes[job],q8->values.data(),q8->scales.data(),q8->sums.data(),cols);
                else y[row]=dotF16Weights(w.raw()+row*cols*2,x.data(),cols);
            }
        };
        if(pool)pool->parallelFor(taskOffsets[count],calculateTask);
        else for(size_t task=0;task<taskOffsets[count];++task)calculateTask(task);
        return;
    }
    const auto calculate=[&](size_t flatRow){
        size_t job=0;
        while(job+1<count&&flatRow>=offsets[job+1])++job;
        const Tensor& w=*weights[job];
        std::vector<float>& y=*outputs[job];
        const size_t row=flatRow-offsets[job],cols=size_t(w.dims[1]);
        if(w.type==0)y[row]=dotF32Weights(w.raw()+row*cols*4,x.data(),cols);
        else if(w.type==3)y[row]=quant::q6kDotQ8K(w.raw()+row*q6RowBytes[job],q8->values.data(),q8->scales.data(),q8->sums.data(),cols);
        else y[row]=dotF16Weights(w.raw()+row*cols*2,x.data(),cols);
    };
    if(pool)pool->parallelFor(offsets[count],calculate);
    else for(size_t row=0;row<offsets[count];++row)calculate(row);
}
void mv(const Tensor&w,const std::vector<float>&x,std::vector<float>&y,
        CpuPool*pool=nullptr,const Q8Scratch*prepared=nullptr){
    const Tensor* weights[]={&w};
    std::vector<float>* outputs[]={&y};
    mvBatch(weights,outputs,1,x,pool,prepared);
}
void add(std::vector<float>&a,const std::vector<float>&b){for(size_t i=0;i<a.size();++i)a[i]+=b[i];}
void makeRopeAngles(uint32_t d,uint32_t pos,float theta,std::vector<float>&cosine,std::vector<float>&sine){
    cosine.resize(d/2);sine.resize(d/2);
    for(uint32_t i=0;i<d;i+=2){float angle=float(pos)/std::pow(theta,float(i)/d);cosine[i/2]=std::cos(angle);sine[i/2]=std::sin(angle);}
}
void rope(std::vector<float>&x,uint32_t heads,uint32_t d,const std::vector<float>&cosine,const std::vector<float>&sine){
    for(uint32_t h=0;h<heads;++h)for(uint32_t i=0;i<d/2;++i){size_t p=size_t(h)*d+size_t(i)*2;float c=cosine[i],s=sine[i],u=x[p],v=x[p+1];x[p]=u*c-v*s;x[p+1]=u*s+v*c;}
}
#if defined(__x86_64__)
void addScaled(float*dst,const float*src,float scale,size_t count) {
    if(!dst||!src||!count)return;
    if(lamer_cpu_has_avx2_fma()) {
        lamer_axpy_f32_avx2(dst,src,scale,count);
        return;
    }
    for(size_t i=0;i<count;++i)dst[i]=std::fma(scale,src[i],dst[i]);
}
#endif
std::string promptFor(const std::vector<std::string>&r,const std::vector<std::string>&c){
    std::string p;for(size_t i=0;i<r.size();++i)p+="<|"+r[i]+"|>\n"+c[i]+"\n";return p+"<|assistant|>\n";
}
}
struct InferenceEngine::Impl {
#if defined(LAMER_HAS_GGUF_BACKEND)
    std::unique_ptr<GgufEngine> gguf;
#endif
    uint32_t vocabN=0,hidden=0,ffn=0,layers=0,heads=0,kvHeads=0,maxCtx=0,bos=UINT32_MAX,eos=UINT32_MAX,maxNew=256,headDim=0;
    int context=0; float eps=1e-5f,theta=10000.f;
    unsigned cpuThreads=1;
    struct PerfStats { double prefillSeconds=0,decodeSeconds=0; uint32_t promptTokens=0,generatedTokens=0; bool valid=false; } perf;
    std::vector<std::string> vocab; std::vector<Node> trie;
    ModelMap modelMap;
    std::unordered_map<std::string,Tensor> weights;
    struct LayerWeights { const Tensor *attnNorm=nullptr,*q=nullptr,*k=nullptr,*v=nullptr,*attnOut=nullptr,*ffnNorm=nullptr,*ffnGate=nullptr,*ffnUp=nullptr,*ffnDown=nullptr; };
    std::vector<LayerWeights> layerWeights;
    std::unique_ptr<CpuPool> cpuPool;
    const Tensor *tokenEmbedding=nullptr,*outputWeight=nullptr,*outputNorm=nullptr,*outputBias=nullptr;
    struct Workspace {
        std::vector<float> x,n,q,k,v,att,scores,proj,gate,up,cosine,sine;
        Q8Scratch q8;
    } workspace;
    std::vector<float> keys,values;
    const Tensor* t(const std::string&n)const{auto i=weights.find(n);return i==weights.end()?nullptr:&i->second;}
    void bindTensors(){
        tokenEmbedding=t("token_embd.weight");outputWeight=t("output.weight");outputNorm=t("output_norm.weight");outputBias=t("output.bias");
        layerWeights.resize(layers);
        for(uint32_t i=0;i<layers;++i){std::string p="layers."+std::to_string(i)+".";auto &w=layerWeights[i];
            w.attnNorm=t(p+"attn_norm.weight");w.q=t(p+"attn_q.weight");w.k=t(p+"attn_k.weight");w.v=t(p+"attn_v.weight");w.attnOut=t(p+"attn_output.weight");
            w.ffnNorm=t(p+"ffn_norm.weight");w.ffnGate=t(p+"ffn_gate.weight");w.ffnUp=t(p+"ffn_up.weight");w.ffnDown=t(p+"ffn_down.weight");
        }
    }
    bool buildTrie(std::string&e){
        trie.clear();trie.emplace_back();
        for(uint32_t id=0;id<vocab.size();++id){uint32_t n=0;for(uint8_t b:vocab[id]){auto i=trie[n].next.find(b);if(i==trie[n].next.end()){uint32_t q=trie.size();trie[n].next.emplace(b,q);trie.emplace_back();n=q;}else n=i->second;}if(trie[n].token>=0){e="Duplicate token string in vocabulary.";return false;}trie[n].token=int32_t(id);}
        return true;
    }
    bool tokenize(const std::string&s,std::vector<uint32_t>&out,std::string&e)const{
        size_t p=0;while(p<s.size()){uint32_t n=0;size_t q=p,best=p;int32_t id=-1;while(q<s.size()){auto i=trie[n].next.find(uint8_t(s[q]));if(i==trie[n].next.end())break;n=i->second;++q;if(trie[n].token>=0){id=trie[n].token;best=q;}}if(id<0){e="Tokenizer has no fallback token for an input byte.";return false;}out.push_back(uint32_t(id));p=best;}return true;
    }
    bool load(const std::string&path,int ctx,std::string&e){
        std::ifstream f(path,std::ios::binary);if(!f){e="Cannot open .lmodel package.";return false;}
        f.seekg(0,std::ios::end);auto size=f.tellg();if(size<0||uint64_t(size)>MAX_FILE){e="Model exceeds the 12 GiB package limit.";return false;}f.seekg(0);
        if(!modelMap.openReadOnly(path,uint64_t(size),e))return false;
        char magic[8];uint32_t version=0,count=0,tokenizer=0;
        if(!bytes(f,magic,8)||std::memcmp(magic,"LAMERLM1",8)||!u32(f,version)||version!=1){e="Expected a LAMER-LM v1 (.lmodel) package.";return false;}
        if(!u32(f,vocabN)||!u32(f,hidden)||!u32(f,ffn)||!u32(f,layers)||!u32(f,heads)||!u32(f,kvHeads)||!u32(f,maxCtx)||!u32(f,bos)||!u32(f,eos)||!u32(f,maxNew)||!f32(f,eps)||!f32(f,theta)||!u32(f,count)||!u32(f,tokenizer)){e="Truncated LAMER-LM header.";return false;}
        if(tokenizer!=0||!vocabN||vocabN>MAX_VOCAB||!count||count>2048){e="Unsupported tokenizer or invalid descriptor count.";return false;}
        if(ctx<2||uint32_t(ctx)>maxCtx||uint32_t(ctx)>MAX_CTX){e="Context exceeds model or runtime limit.";return false;}
        context=ctx;headDim=heads?hidden/heads:0;if(!maxNew||maxNew>4096)maxNew=256;
        vocab.clear();vocab.reserve(vocabN);
        for(uint32_t i=0;i<vocabN;++i){std::string s;if(!str(f,s,1024*1024)){e="Truncated or oversized vocabulary entry.";return false;}vocab.push_back(std::move(s));}
        weights.clear();uint64_t total=0;
        for(uint32_t i=0;i<count;++i){
            std::string name;uint32_t type=0,rank=0;
            if(!str(f,name,1024)||name.empty()||!u32(f,type)||!u32(f,rank)||!rank||rank>4){e="Malformed tensor descriptor.";return false;}
            Tensor x;x.type=type;uint64_t elems=1;
            for(uint32_t j=0;j<rank;++j){uint64_t d=0;if(!u64(f,d)||!d||elems>UINT64_MAX/d){e="Invalid tensor shape.";return false;}x.dims.push_back(d);elems*=d;}
            uint64_t n=0,expected=0;
            if(type==0||type==1){
                const uint64_t unit=type==0?4:2;
                if(elems>UINT64_MAX/unit){e="Tensor byte count overflow.";return false;}
                expected=elems*unit;
            } else if(type==2||type==3){
                const uint64_t blockBytes=type==2?quant::Q4K_BLOCK_BYTES:quant::Q6K_BLOCK_BYTES;
                if(elems%quant::Q4K_BLOCK_VALUES){e="K-quant tensor element count must be a multiple of 256.";return false;}
                if(elems/quant::Q4K_BLOCK_VALUES>UINT64_MAX/blockBytes){e="K-quant tensor byte count overflow.";return false;}
                expected=(elems/quant::Q4K_BLOCK_VALUES)*blockBytes;
            } else {e="Unsupported tensor data type.";return false;}
            if(!u64(f,n)||n!=expected||n>MAX_FILE-total||n>SIZE_MAX){e="Unsupported tensor payload byte count.";return false;}
            total+=n;
            const auto payloadOffset=f.tellg();
            if(payloadOffset<0||uint64_t(payloadOffset)>modelMap.length||n>modelMap.length-uint64_t(payloadOffset)){e="Tensor payload points outside the mapped model.";return false;}
            x.mapped=modelMap.base+uint64_t(payloadOffset);x.byteCount=n;
            f.seekg(static_cast<std::streamoff>(n),std::ios::cur);
            if(!f){e="Truncated tensor payload.";return false;}
            if(!weights.emplace(name,std::move(x)).second){e="Duplicate tensor name.";return false;}
        }
        if(!buildTrie(e)||!validate(e))return false;
        bindTensors();
        const unsigned cores=std::max(1U,std::thread::hardware_concurrency());
        cpuThreads=std::min(cores,4U);
        if(cpuThreads>1)cpuPool.reset(new CpuPool(cpuThreads-1));
        uint64_t kv=uint64_t(layers)*uint64_t(ctx)*kvHeads*headDim;
        if(kv>MAX_KV/(2*sizeof(float))){e="KV cache exceeds 512 MiB. Choose a smaller context or model.";return false;}
        try{keys.assign(size_t(kv),0);values.assign(size_t(kv),0);}catch(const std::bad_alloc&){e="Not enough memory for this model's KV cache.";return false;}
        return true;
    }
    bool validate(std::string&e)const{
        if(vocab.size()!=vocabN||vocabN<2||hidden==0||hidden>MAX_HIDDEN||!ffn||ffn>MAX_FFN||!layers||layers>MAX_LAYERS||!heads||!kvHeads||heads%kvHeads||hidden%heads||headDim<2||headDim%2||maxCtx<2||maxCtx>MAX_CTX||(bos>=vocabN&&bos!=UINT32_MAX)||eos>=vocabN||!std::isfinite(eps)||eps<=0||!std::isfinite(theta)||theta<=1){e="Invalid model dimensions, context, or special-token IDs.";return false;}
        auto req=[&](const std::string&n,std::initializer_list<uint64_t>d){
            auto x=t(n);
            if(!x||!shape(*x,d))return false;
            if((x->type==2||x->type==3)&&d.size()>1&&(*(d.end()-1) % quant::Q4K_BLOCK_VALUES)!=0)return false;
            return true;
        };
        if(!req("token_embd.weight",{vocabN,hidden})||!req("output.weight",{vocabN,hidden})||!req("output_norm.weight",{hidden})){e="Missing embedding, output, or final norm tensor.";return false;}
        for(uint32_t i=0;i<layers;++i){std::string p="layers."+std::to_string(i)+".";if(!req(p+"attn_norm.weight",{hidden})||!req(p+"attn_q.weight",{heads*headDim,hidden})||!req(p+"attn_k.weight",{kvHeads*headDim,hidden})||!req(p+"attn_v.weight",{kvHeads*headDim,hidden})||!req(p+"attn_output.weight",{hidden,heads*headDim})||!req(p+"ffn_norm.weight",{hidden})||!req(p+"ffn_gate.weight",{ffn,hidden})||!req(p+"ffn_up.weight",{ffn,hidden})||!req(p+"ffn_down.weight",{hidden,ffn})){e="Missing or incompatible dense decoder tensors in layer "+std::to_string(i)+".";return false;}}
        auto bias=t("output.bias");if(bias&&!shape(*bias,{vocabN})){e="Invalid output.bias shape.";return false;}return true;
    }
    bool step(uint32_t token,uint32_t pos,std::vector<float>&logits,std::atomic<bool>&cancel,std::string&e,bool produceLogits=true){
        if(pos>=uint32_t(context)){e="Context window exhausted.";return false;}
        auto& x=workspace.x; x.resize(hidden);
        const Tensor&emb=*tokenEmbedding;const size_t embBase=size_t(token)*hidden;
        for(uint32_t i=0;i<hidden;++i)x[i]=emb.get(embBase+i);
        const uint32_t group=heads/kvHeads;const float scale=1/std::sqrt(float(headDim));
        auto& n=workspace.n; auto& q=workspace.q; auto& k=workspace.k; auto& v=workspace.v;
        auto& att=workspace.att; auto& scores=workspace.scores; auto& proj=workspace.proj;
        auto& gate=workspace.gate; auto& up=workspace.up;
        auto& cosine=workspace.cosine; auto& sine=workspace.sine;
        Q8Scratch& q8=workspace.q8;
        makeRopeAngles(headDim,pos,theta,cosine,sine);
        for(uint32_t l=0;l<layers;++l){
            if(cancel.load()){e="Generation cancelled.";return false;}
            const LayerWeights &w=layerWeights[l];
            norm(x,*w.attnNorm,eps,n);
            const bool qkvQuant=isKQuant(*w.q)||isKQuant(*w.k)||isKQuant(*w.v);
            if(qkvQuant)q8.prepare(n);
            const Tensor* qkvWeights[]={w.q,w.k,w.v};
            std::vector<float>* qkvOutputs[]={&q,&k,&v};
            mvBatch(qkvWeights,qkvOutputs,3,n,cpuPool.get(),qkvQuant?&q8:nullptr);
            rope(q,heads,headDim,cosine,sine);rope(k,kvHeads,headDim,cosine,sine);
            const uint64_t base=uint64_t(l)*context*kvHeads*headDim;
            const uint64_t at=base+uint64_t(pos)*kvHeads*headDim;
            std::copy(k.begin(),k.end(),keys.begin()+std::ptrdiff_t(at));
            std::copy(v.begin(),v.end(),values.begin()+std::ptrdiff_t(at));
            att.assign(size_t(heads)*headDim,0.0f);scores.resize(size_t(pos)+1);
            for(uint32_t h=0;h<heads;++h){
                const uint32_t kh=h/group;const size_t qb=size_t(h)*headDim,kb=size_t(kh)*headDim;
                float mx=-std::numeric_limits<float>::infinity();
                for(uint32_t past=0;past<=pos;++past){
                    const uint64_t cp=base+uint64_t(past)*kvHeads*headDim+kb;
                    scores[past]=dotFloat(q.data()+qb,keys.data()+cp,headDim)*scale;
                    mx=std::max(mx,scores[past]);
                }
                float den=0.0f;
                for(float &z:scores){z=std::exp(z-mx);den+=z;}
                if(!std::isfinite(den)||den<=0){e="Attention softmax failed.";return false;}
#if defined(__aarch64__) && defined(__ARM_NEON)
                for(uint32_t past=0;past<=pos;++past){
                    const float prob=scores[past]/den;
                    const uint64_t cp=base+uint64_t(past)*kvHeads*headDim+kb;
                    uint32_t d=0;
                    const float32x4_t weight=vdupq_n_f32(prob);
                    for(;d+4<=headDim;d+=4){
                        float32x4_t accum=vld1q_f32(att.data()+qb+d);
                        accum=vfmaq_f32(accum,vld1q_f32(values.data()+cp+d),weight);
                        vst1q_f32(att.data()+qb+d,accum);
                    }
                    for(;d<headDim;++d)att[qb+d]=std::fma(prob,values[cp+d],att[qb+d]);
                }
#elif defined(__x86_64__)
                for(uint32_t past=0;past<=pos;++past){
                    const float prob=scores[past]/den;
                    const uint64_t cp=base+uint64_t(past)*kvHeads*headDim+kb;
                    addScaled(att.data()+qb,values.data()+cp,prob,headDim);
                }
#else
                for(uint32_t past=0;past<=pos;++past){
                    const float prob=scores[past]/den;
                    const uint64_t cp=base+uint64_t(past)*kvHeads*headDim+kb;
                    for(uint32_t d=0;d<headDim;++d)att[qb+d]+=prob*values[cp+d];
                }
#endif
            }
            if(isKQuant(*w.attnOut))q8.prepare(att);
            mv(*w.attnOut,att,proj,cpuPool.get(),isKQuant(*w.attnOut)?&q8:nullptr);
            add(x,proj);norm(x,*w.ffnNorm,eps,n);
            const bool ffnQuant=isKQuant(*w.ffnGate)||isKQuant(*w.ffnUp);
            if(ffnQuant)q8.prepare(n);
            const Tensor* ffnWeights[]={w.ffnGate,w.ffnUp};
            std::vector<float>* ffnOutputs[]={&gate,&up};
            mvBatch(ffnWeights,ffnOutputs,2,n,cpuPool.get(),ffnQuant?&q8:nullptr);
            for(size_t j=0;j<gate.size();++j){const float z=gate[j];gate[j]=(z/(1.0f+std::exp(-z)))*up[j];}
            if(isKQuant(*w.ffnDown))q8.prepare(gate);
            mv(*w.ffnDown,gate,proj,cpuPool.get(),isKQuant(*w.ffnDown)?&q8:nullptr);add(x,proj);
        }
        if(!produceLogits){logits.clear();return true;}
        norm(x,*outputNorm,eps,n);
        if(isKQuant(*outputWeight))q8.prepare(n);
        mv(*outputWeight,n,logits,cpuPool.get(),isKQuant(*outputWeight)?&q8:nullptr);
        if(outputBias)for(uint32_t i=0;i<vocabN;++i)logits[i]+=outputBias->get(i);
        return true;
    }

    std::string performance() const {
        if(!perf.valid)return "No generation benchmark recorded.";
        const double prefill=perf.prefillSeconds>0?double(perf.promptTokens)/perf.prefillSeconds:0.0;
        const double decode=perf.decodeSeconds>0?double(perf.generatedTokens)/perf.decodeSeconds:0.0;
        std::ostringstream out;
        out<<std::fixed<<std::setprecision(1)
           <<"Prefill "<<prefill<<" tok/s ("<<perf.promptTokens<<" tokens) • "
           <<"Decode "<<decode<<" tok/s ("<<perf.generatedTokens<<" tokens) • CPU threads "<<cpuThreads;
        return out.str();
    }
    bool tokenizePrompt(const std::string&p,std::vector<uint32_t>&ids,std::string&e)const{return tokenize(p,ids,e);}
};
InferenceEngine::InferenceEngine():impl_(new Impl()){}
InferenceEngine::~InferenceEngine()=default;
bool InferenceEngine::loadModel(const std::string&p,int c,std::string&e){
    cancelled_.store(true);impl_.reset(new Impl());cancelled_.store(false);
    try{
#if defined(LAMER_HAS_GGUF_BACKEND)
        bool isGguf=p.size()>=5&&p.compare(p.size()-5,5,".gguf")==0;
        if(!isGguf){std::ifstream probe(p,std::ios::binary);char magic[4]{};isGguf=probe.read(magic,4)&&std::memcmp(magic,"GGUF",4)==0;}
        if(isGguf){impl_->gguf.reset(new GgufEngine());return impl_->gguf->loadModel(p,c,e);}
#endif
        return impl_->load(p,c,e);
    }catch(const std::bad_alloc&){e="Not enough memory to load this model.";return false;}
}
void InferenceEngine::unloadModel(){cancelled_.store(true);impl_.reset(new Impl());}
bool InferenceEngine::isModelLoaded()const{
#if defined(LAMER_HAS_GGUF_BACKEND)
    if(impl_&&impl_->gguf)return impl_->gguf->isModelLoaded();
#endif
    return impl_&&!impl_->weights.empty()&&!impl_->keys.empty();
}
std::string InferenceEngine::backendStatus()const{
#if defined(LAMER_HAS_GGUF_BACKEND)
    if(impl_&&impl_->gguf)return impl_->gguf->backendStatus();
    return "LAMER Native Engine • LAMER-LM + embedded GGUF runtime";
#else
    return "LAMER Native Inference Engine v0.1 (C++17 CPU; LAMER-LM v1)";
#endif
}
std::string InferenceEngine::lastPerformance()const{
#if defined(LAMER_HAS_GGUF_BACKEND)
    if(impl_&&impl_->gguf)return impl_->gguf->lastPerformance();
#endif
    return impl_?impl_->performance():"No generation benchmark recorded.";
}
void InferenceEngine::cancel(){cancelled_.store(true);}
bool InferenceEngine::generate(const std::vector<std::string>&roles,const std::vector<std::string>&contents,const TokenCallback&callback,std::string&e){
#if defined(LAMER_HAS_GGUF_BACKEND)
    if(impl_&&impl_->gguf)return impl_->gguf->generate(roles,contents,callback,cancelled_,e);
#endif
    if(!isModelLoaded()){e="No model loaded. Import a .gguf or .lmodel model package.";return false;}
    if(roles.empty()||roles.size()>25||roles.size()!=contents.size()){e="Invalid chat history.";return false;}
    for(const auto&r:roles)if(r!="system"&&r!="user"&&r!="assistant"){e="Unsupported message role.";return false;}
    std::vector<uint32_t>ids;if(!impl_->tokenizePrompt(promptFor(roles,contents),ids,e))return false;
    if(impl_->bos!=UINT32_MAX)ids.insert(ids.begin(),impl_->bos);
    if(ids.empty()||ids.size()+1>=size_t(impl_->context)){e="Prompt is too large for the selected context.";return false;}
    impl_->perf=Impl::PerfStats{};
    impl_->perf.promptTokens=uint32_t(ids.size());
    cancelled_.store(false);std::vector<float>logits;
    const auto prefillStart=std::chrono::steady_clock::now();
    for(uint32_t i=0;i<ids.size();++i)
        if(!impl_->step(ids[i],i,logits,cancelled_,e,i+1==ids.size()))return false;
    const auto prefillEnd=std::chrono::steady_clock::now();
    impl_->perf.prefillSeconds=std::chrono::duration<double>(prefillEnd-prefillStart).count();
    std::string pending;uint32_t limit=std::min(impl_->maxNew,uint32_t(impl_->context)-uint32_t(ids.size()));
    const auto decodeStart=std::chrono::steady_clock::now();
    for(uint32_t i=0;i<limit&&!cancelled_.load();++i){
        if(logits.empty()){e="No output logits.";return false;}uint32_t id=uint32_t(std::max_element(logits.begin(),logits.end())-logits.begin());
        if (id == impl_->eos) break;
        ++impl_->perf.generatedTokens;
        pending += impl_->vocab[id];
        size_t valid=0;while(valid<pending.size()){uint8_t c=uint8_t(pending[valid]);size_t n=(c&0xE0)==0xC0?2:((c&0xF0)==0xE0?3:((c&0xF8)==0xF0?4:1));if(valid+n>pending.size())break;for(size_t j=1;j<n;++j)if((uint8_t(pending[valid+j])&0xC0)!=0x80){e="Model emitted invalid UTF-8.";return false;}valid+=n;}
        if(valid){if(!callback(pending.substr(0,valid)))return true;pending.erase(0,valid);}
        if(i+1<limit&&!impl_->step(id,uint32_t(ids.size())+i,logits,cancelled_,e))return false;
    }
    const auto decodeEnd=std::chrono::steady_clock::now();
    impl_->perf.decodeSeconds=std::chrono::duration<double>(decodeEnd-decodeStart).count();
    impl_->perf.valid=true;
    if(!pending.empty()){e="Model ended inside a UTF-8 character.";return false;}if(cancelled_.load()){e="Generation cancelled.";return false;}return true;
}
}