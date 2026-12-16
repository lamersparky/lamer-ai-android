#include "lamer_engine.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <utility>
#include <limits>
#include <map>
#include <new>
#include <unordered_map>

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
struct Tensor {
    uint32_t type=0; std::vector<uint64_t> dims; std::vector<uint8_t> data;
    float get(uint64_t i) const {
        if(type==0){float v;std::memcpy(&v,data.data()+i*4,4);return v;}
        uint16_t h;std::memcpy(&h,data.data()+i*2,2);return half(h);
    }
};
struct Node { std::map<uint8_t,uint32_t> next; int32_t token=-1; };
bool shape(const Tensor &t,std::initializer_list<uint64_t> d){return t.dims==std::vector<uint64_t>(d);}
void norm(const std::vector<float>&x,const Tensor&w,float eps,std::vector<float>&y){
    double s=0;for(float v:x)s+=double(v)*v;float k=1/std::sqrt(float(s/x.size())+eps);y.resize(x.size());for(size_t i=0;i<x.size();++i)y[i]=x[i]*k*w.get(i);
}
void mv(const Tensor&w,const std::vector<float>&x,std::vector<float>&y){
    size_t rows=w.dims[0],cols=w.dims[1];y.assign(rows,0);
    for(size_t r=0;r<rows;++r){double s=0;uint64_t b=uint64_t(r)*cols;for(size_t c=0;c<cols;++c)s+=double(w.get(b+c))*x[c];y[r]=float(s);}
}
void add(std::vector<float>&a,const std::vector<float>&b){for(size_t i=0;i<a.size();++i)a[i]+=b[i];}
void rope(std::vector<float>&x,uint32_t heads,uint32_t d,uint32_t pos,float theta){
    for(uint32_t h=0;h<heads;++h)for(uint32_t i=0;i+1<d;i+=2){size_t p=size_t(h)*d+i;float a=float(pos)/std::pow(theta,float(i)/d),c=std::cos(a),s=std::sin(a),u=x[p],v=x[p+1];x[p]=u*c-v*s;x[p+1]=u*s+v*c;}
}
std::string promptFor(const std::vector<std::string>&r,const std::vector<std::string>&c){
    std::string p;for(size_t i=0;i<r.size();++i)p+="<|"+r[i]+"|>\n"+c[i]+"\n";return p+"<|assistant|>\n";
}
}
struct InferenceEngine::Impl {
    uint32_t vocabN=0,hidden=0,ffn=0,layers=0,heads=0,kvHeads=0,maxCtx=0,bos=UINT32_MAX,eos=UINT32_MAX,maxNew=256,headDim=0;
    int context=0; float eps=1e-5f,theta=10000.f;
    std::vector<std::string> vocab; std::vector<Node> trie;
    std::unordered_map<std::string,Tensor> weights;
    std::vector<float> keys,values;
    const Tensor* t(const std::string&n)const{auto i=weights.find(n);return i==weights.end()?nullptr:&i->second;}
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
            uint64_t n=0,unit=type==0?4:(type==1?2:0);
            if(!unit||elems>UINT64_MAX/unit||!u64(f,n)||n!=elems*unit||n>MAX_FILE-total||n>SIZE_MAX){e="Unsupported tensor data type or byte count.";return false;}
            total+=n;x.data.resize(size_t(n));if(!bytes(f,x.data.data(),x.data.size())){e="Truncated tensor payload.";return false;}
            if(!weights.emplace(name,std::move(x)).second){e="Duplicate tensor name.";return false;}
        }
        if(!buildTrie(e)||!validate(e))return false;
        uint64_t kv=uint64_t(layers)*uint64_t(ctx)*kvHeads*headDim;
        if(kv>MAX_KV/(2*sizeof(float))){e="KV cache exceeds 512 MiB. Choose a smaller context or model.";return false;}
        try{keys.assign(size_t(kv),0);values.assign(size_t(kv),0);}catch(const std::bad_alloc&){e="Not enough memory for this model's KV cache.";return false;}
        return true;
    }
    bool validate(std::string&e)const{
        if(vocab.size()!=vocabN||vocabN<2||hidden==0||hidden>MAX_HIDDEN||!ffn||ffn>MAX_FFN||!layers||layers>MAX_LAYERS||!heads||!kvHeads||heads%kvHeads||hidden%heads||headDim<2||headDim%2||maxCtx<2||maxCtx>MAX_CTX||(bos>=vocabN&&bos!=UINT32_MAX)||eos>=vocabN||!std::isfinite(eps)||eps<=0||!std::isfinite(theta)||theta<=1){e="Invalid model dimensions, context, or special-token IDs.";return false;}
        auto req=[&](const std::string&n,std::initializer_list<uint64_t>d){auto x=t(n);return x&&shape(*x,d);};
        if(!req("token_embd.weight",{vocabN,hidden})||!req("output.weight",{vocabN,hidden})||!req("output_norm.weight",{hidden})){e="Missing embedding, output, or final norm tensor.";return false;}
        for(uint32_t i=0;i<layers;++i){std::string p="layers."+std::to_string(i)+".";if(!req(p+"attn_norm.weight",{hidden})||!req(p+"attn_q.weight",{heads*headDim,hidden})||!req(p+"attn_k.weight",{kvHeads*headDim,hidden})||!req(p+"attn_v.weight",{kvHeads*headDim,hidden})||!req(p+"attn_output.weight",{hidden,heads*headDim})||!req(p+"ffn_norm.weight",{hidden})||!req(p+"ffn_gate.weight",{ffn,hidden})||!req(p+"ffn_up.weight",{ffn,hidden})||!req(p+"ffn_down.weight",{hidden,ffn})){e="Missing or incompatible dense decoder tensors in layer "+std::to_string(i)+".";return false;}}
        auto bias=t("output.bias");if(bias&&!shape(*bias,{vocabN})){e="Invalid output.bias shape.";return false;}return true;
    }
    bool step(uint32_t token,uint32_t pos,std::vector<float>&logits,std::atomic<bool>&cancel,std::string&e){
        if(pos>=uint32_t(context)){e="Context window exhausted.";return false;}
        std::vector<float>x(hidden);const Tensor&emb=*t("token_embd.weight");for(uint32_t i=0;i<hidden;++i)x[i]=emb.get(uint64_t(token)*hidden+i);
        uint32_t group=heads/kvHeads;float scale=1/std::sqrt(float(headDim));
        for(uint32_t l=0;l<layers;++l){
            if(cancel.load()){e="Generation cancelled.";return false;}std::string p="layers."+std::to_string(l)+".";
            std::vector<float>n,q,k,v;norm(x,*t(p+"attn_norm.weight"),eps,n);mv(*t(p+"attn_q.weight"),n,q);mv(*t(p+"attn_k.weight"),n,k);mv(*t(p+"attn_v.weight"),n,v);rope(q,heads,headDim,pos,theta);rope(k,kvHeads,headDim,pos,theta);
            uint64_t base=uint64_t(l)*context*kvHeads*headDim,at=base+uint64_t(pos)*kvHeads*headDim;
            std::copy(k.begin(),k.end(),keys.begin()+std::ptrdiff_t(at));std::copy(v.begin(),v.end(),values.begin()+std::ptrdiff_t(at));
            std::vector<float>att(size_t(heads)*headDim,0),scores(size_t(pos)+1);
            for(uint32_t h=0;h<heads;++h){uint32_t kh=h/group;size_t qb=size_t(h)*headDim,kb=size_t(kh)*headDim;float mx=-std::numeric_limits<float>::infinity();
                for(uint32_t past=0;past<=pos;++past){uint64_t cp=base+uint64_t(past)*kvHeads*headDim+kb;double dot=0;for(uint32_t d=0;d<headDim;++d)dot+=double(q[qb+d])*keys[cp+d];scores[past]=float(dot)*scale;mx=std::max(mx,scores[past]);}
                double den=0;for(float&z:scores){z=std::exp(z-mx);den+=z;}if(!std::isfinite(den)||den<=0){e="Attention softmax failed.";return false;}
                for(uint32_t past=0;past<=pos;++past){float prob=float(scores[past]/den);uint64_t cp=base+uint64_t(past)*kvHeads*headDim+kb;for(uint32_t d=0;d<headDim;++d)att[qb+d]+=prob*values[cp+d];}
            }
            std::vector<float>proj;mv(*t(p+"attn_output.weight"),att,proj);add(x,proj);norm(x,*t(p+"ffn_norm.weight"),eps,n);
            std::vector<float>gate,up;mv(*t(p+"ffn_gate.weight"),n,gate);mv(*t(p+"ffn_up.weight"),n,up);
            for(size_t j=0;j<gate.size();++j){float sig=1/(1+std::exp(-gate[j]));gate[j]=gate[j]*sig*up[j];}
            mv(*t(p+"ffn_down.weight"),gate,proj);add(x,proj);
        }
        std::vector<float>n;norm(x,*t("output_norm.weight"),eps,n);mv(*t("output.weight"),n,logits);
        if(auto b=t("output.bias"))for(uint32_t i=0;i<vocabN;++i)logits[i]+=b->get(i);
        return true;
    }
    bool tokenizePrompt(const std::string&p,std::vector<uint32_t>&ids,std::string&e)const{return tokenize(p,ids,e);}
};
InferenceEngine::InferenceEngine():impl_(new Impl()){}
InferenceEngine::~InferenceEngine()=default;
bool InferenceEngine::loadModel(const std::string&p,int c,std::string&e){
    cancelled_.store(true);impl_.reset(new Impl());cancelled_.store(false);
    try{return impl_->load(p,c,e);}catch(const std::bad_alloc&){e="Not enough memory to load this model.";return false;}
}
void InferenceEngine::unloadModel(){cancelled_.store(true);impl_.reset(new Impl());}
bool InferenceEngine::isModelLoaded()const{return impl_&&!impl_->weights.empty()&&!impl_->keys.empty();}
std::string InferenceEngine::backendStatus()const{return "LAMER Native Inference Engine v0.1 (C++17 CPU; LAMER-LM v1; no llama.cpp dependency)";}
void InferenceEngine::cancel(){cancelled_.store(true);}
bool InferenceEngine::generate(const std::vector<std::string>&roles,const std::vector<std::string>&contents,const TokenCallback&callback,std::string&e){
    if(!isModelLoaded()){e="No LAMER-LM model loaded. Import a .lmodel package.";return false;}
    if(roles.empty()||roles.size()>25||roles.size()!=contents.size()){e="Invalid chat history.";return false;}
    for(const auto&r:roles)if(r!="system"&&r!="user"&&r!="assistant"){e="Unsupported message role.";return false;}
    std::vector<uint32_t>ids;if(!impl_->tokenizePrompt(promptFor(roles,contents),ids,e))return false;
    if(impl_->bos!=UINT32_MAX)ids.insert(ids.begin(),impl_->bos);
    if(ids.empty()||ids.size()+1>=size_t(impl_->context)){e="Prompt is too large for the selected context.";return false;}
    cancelled_.store(false);std::vector<float>logits;
    for(uint32_t i=0;i<ids.size();++i)if(!impl_->step(ids[i],i,logits,cancelled_,e))return false;
    std::string pending;uint32_t limit=std::min(impl_->maxNew,uint32_t(impl_->context)-uint32_t(ids.size()));
    for(uint32_t i=0;i<limit&&!cancelled_.load();++i){
        if(logits.empty()){e="No output logits.";return false;}uint32_t id=uint32_t(std::max_element(logits.begin(),logits.end())-logits.begin());
        if (id == impl_->eos) break;
        pending += impl_->vocab[id];
        size_t valid=0;while(valid<pending.size()){uint8_t c=uint8_t(pending[valid]);size_t n=(c&0xE0)==0xC0?2:((c&0xF0)==0xE0?3:((c&0xF8)==0xF0?4:1));if(valid+n>pending.size())break;for(size_t j=1;j<n;++j)if((uint8_t(pending[valid+j])&0xC0)!=0x80){e="Model emitted invalid UTF-8.";return false;}valid+=n;}
        if(valid){if(!callback(pending.substr(0,valid)))return true;pending.erase(0,valid);}
        if(!impl_->step(id,uint32_t(ids.size())+i,logits,cancelled_,e))return false;
    }
    if(!pending.empty()){e="Model ended inside a UTF-8 character.";return false;}if(cancelled_.load()){e="Generation cancelled.";return false;}return true;
}
}