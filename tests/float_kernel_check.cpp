#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
extern "C" float lamer_dot_f32_avx2(const float*,const float*,size_t);
extern "C" float lamer_dot_f16_avx2(const uint8_t*,const float*,size_t);
extern "C" void lamer_axpy_f32_avx2(float*,const float*,float,size_t);
static void check(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
static uint16_t half(float value) {
    uint32_t bits=0;std::memcpy(&bits,&value,4);
    const uint32_t sign=(bits>>16)&0x8000U;
    int exponent=int((bits>>23)&0xffU)-127+15;
    uint32_t mantissa=bits&0x7fffffU;
    if(exponent<=0) {
        if(exponent<-10)return uint16_t(sign);
        mantissa=(mantissa|0x800000U)>>(1-exponent);
        return uint16_t(sign+((mantissa+0x1000U)>>13));
    }
    if(exponent>=31)return uint16_t(sign|0x7c00U);
    return uint16_t(sign|(uint32_t(exponent)<<10)|((mantissa+0x1000U)>>13));
}
static float scalarF32(const std::vector<float>& a,const std::vector<float>& b){
    float s=0;for(size_t i=0;i<a.size();++i)s=std::fma(a[i],b[i],s);return s;
}
static float scalarF16(const std::vector<uint8_t>& halfWeights,const std::vector<float>& input){
    float s=0;
    for(size_t i=0;i<input.size();++i){
        uint16_t h=0;std::memcpy(&h,halfWeights.data()+i*2,2);
        const uint32_t sign=uint32_t(h&0x8000U)<<16;
        const uint32_t exponent=(h>>10)&31U,mantissa=h&1023U;
        uint32_t bits=0;
        if(exponent==0){
            if(!mantissa)bits=sign;
            else{
                uint32_t m=mantissa;int shift=0;
                while(!(m&0x400U)){m<<=1;++shift;}
                m&=1023U;bits=sign|(uint32_t(127-15-shift+1)<<23)|(m<<13);
            }
        }else if(exponent==31)bits=sign|0x7f800000U|(mantissa<<13);
        else bits=sign|((exponent+112U)<<23)|(mantissa<<13);
        float value=0;std::memcpy(&value,&bits,4);s=std::fma(value,input[i],s);
    }
    return s;
}
int main(){try{
    constexpr size_t n=1536;
    std::vector<float> weights(n),input(n);
    std::vector<uint8_t> halfWeights(n*2);
    for(size_t i=0;i<n;++i) {
        weights[i]=std::sin(float(i)*0.017f)*0.7f;
        input[i]=std::cos(float(i)*0.013f)*0.9f;
        const uint16_t h=half(weights[i]);std::memcpy(halfWeights.data()+i*2,&h,2);
    }
    const float expected=scalarF32(weights,input);
    const float expectedHalf=scalarF16(halfWeights,input);
    const float f32=lamer_dot_f32_avx2(weights.data(),input.data(),n);
    check(std::fabs(f32-expected)<0.002f,"F32 AVX2 dot matches scalar reference");
    const float f16=lamer_dot_f16_avx2(halfWeights.data(),input.data(),n);
    check(std::fabs(f16-expectedHalf)<0.002f,"F16C AVX2 dot matches same-weight scalar reference");
    std::vector<float> destination(n),source(n);
    for(size_t i=0;i<n;++i){destination[i]=float(i%7)*0.1f;source[i]=std::sin(float(i)*0.023f);}
    std::vector<float> reference=destination;
    for(size_t i=0;i<n;++i)reference[i]=std::fma(0.375f,source[i],reference[i]);
    lamer_axpy_f32_avx2(destination.data(),source.data(),0.375f,n);
    for(size_t i=0;i<n;++i)check(std::fabs(destination[i]-reference[i])<1e-5f,"AVX2 attention AXPY matches scalar reference");
    std::cout<<"PASS x86 AVX2/FMA F32 and F16 matvec kernels with portable fallbacks\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"FAIL float kernels: "<<e.what()<<'\n';return 1;}}
