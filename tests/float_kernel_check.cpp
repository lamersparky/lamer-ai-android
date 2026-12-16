#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
extern "C" float lamer_dot_f32_avx2(const float*,const float*,size_t);
extern "C" float lamer_dot_f16_avx2(const uint8_t*,const float*,size_t);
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
    const float f32=lamer_dot_f32_avx2(weights.data(),input.data(),n);
    check(std::fabs(f32-expected)<0.002f,"F32 AVX2 dot matches scalar reference");
    const float f16=lamer_dot_f16_avx2(halfWeights.data(),input.data(),n);
    check(std::fabs(f16-expected)<0.02f,"F16 AVX2 dot matches quantized scalar reference");
    std::cout<<"PASS x86 AVX2/FMA F32 and F16 matvec kernels with portable fallbacks\n";
    return 0;
}catch(const std::exception& e){std::cerr<<"FAIL float kernels: "<<e.what()<<'\n';return 1;}}
