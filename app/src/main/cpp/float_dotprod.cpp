#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__)
#include <cpuid.h>
#endif
#if defined(__x86_64__)
__attribute__((target("default")))
static bool detectX86Features(bool wantF16c) {
    uint32_t eax=0,ebx=0,ecx=0,edx=0;
    if(!__get_cpuid(1,&eax,&ebx,&ecx,&edx))return false;
    const uint32_t required=(1U<<27)|(1U<<28)|(1U<<12);
    if((ecx&required)!=required)return false;
    const uint32_t leaf1Ecx=ecx;
    uint32_t xcr0=0,xcr1=0;
    __asm__ volatile(".byte 0x0f,0x01,0xd0":"=a"(xcr0),"=d"(xcr1):"c"(0));
    (void)xcr1;
    if((xcr0&0x6U)!=0x6U)return false;
    if(!__get_cpuid_count(7,0,&eax,&ebx,&ecx,&edx)||(ebx&(1U<<5))==0)return false;
    return !wantF16c || ((leaf1Ecx&(1U<<29))!=0);
}
extern "C" __attribute__((target("default"))) bool lamer_cpu_has_avx2_fma() {
    static const bool available=detectX86Features(false);
    return available;
}
extern "C" __attribute__((target("default"))) bool lamer_cpu_has_f16c() {
    static const bool available=detectX86Features(true);
    return available;
}
#else
extern "C" bool lamer_cpu_has_avx2_fma() { return false; }
extern "C" bool lamer_cpu_has_f16c() { return false; }
#endif

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

extern "C" float lamer_dot_f32_avx2(const float* weights,const float* input,size_t n) {
    if(!weights||!input)return 0.0f;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    __m256 a0=_mm256_setzero_ps(),a1=_mm256_setzero_ps();
    __m256 a2=_mm256_setzero_ps(),a3=_mm256_setzero_ps();
    size_t i=0;
    for(;i+32<=n;i+=32) {
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(weights+i),_mm256_loadu_ps(input+i),a0);
        a1=_mm256_fmadd_ps(_mm256_loadu_ps(weights+i+8),_mm256_loadu_ps(input+i+8),a1);
        a2=_mm256_fmadd_ps(_mm256_loadu_ps(weights+i+16),_mm256_loadu_ps(input+i+16),a2);
        a3=_mm256_fmadd_ps(_mm256_loadu_ps(weights+i+24),_mm256_loadu_ps(input+i+24),a3);
    }
    __m256 total=_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3));
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes,total);
    float sum=0.0f;for(float v:lanes)sum+=v;
    for(;i<n;++i)sum=std::fma(weights[i],input[i],sum);
    return sum;
#else
    float sum=0.0f;for(size_t i=0;i<n;++i)sum=std::fma(weights[i],input[i],sum);return sum;
#endif
}

extern "C" float lamer_dot_f16_avx2(const uint8_t* weights,const float* input,size_t n) {
    if(!weights||!input)return 0.0f;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    __m256 a0=_mm256_setzero_ps(),a1=_mm256_setzero_ps();
    __m256 a2=_mm256_setzero_ps(),a3=_mm256_setzero_ps();
    size_t i=0;
    for(;i+32<=n;i+=32) {
        const __m128i h0=_mm_loadu_si128(reinterpret_cast<const __m128i*>(weights+i*2));
        const __m128i h1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(weights+(i+8)*2));
        const __m128i h2=_mm_loadu_si128(reinterpret_cast<const __m128i*>(weights+(i+16)*2));
        const __m128i h3=_mm_loadu_si128(reinterpret_cast<const __m128i*>(weights+(i+24)*2));
        a0=_mm256_fmadd_ps(_mm256_cvtph_ps(h0),_mm256_loadu_ps(input+i),a0);
        a1=_mm256_fmadd_ps(_mm256_cvtph_ps(h1),_mm256_loadu_ps(input+i+8),a1);
        a2=_mm256_fmadd_ps(_mm256_cvtph_ps(h2),_mm256_loadu_ps(input+i+16),a2);
        a3=_mm256_fmadd_ps(_mm256_cvtph_ps(h3),_mm256_loadu_ps(input+i+24),a3);
    }
    __m256 total=_mm256_add_ps(_mm256_add_ps(a0,a1),_mm256_add_ps(a2,a3));
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes,total);
    float sum=0.0f;for(float v:lanes)sum+=v;
    for(;i<n;++i) {
        uint16_t h=0;std::memcpy(&h,weights+i*2,2);
        const uint32_t sign=uint32_t(h&0x8000U)<<16;
        const uint32_t exponent=(h>>10)&31U,mantissa=h&1023U;
        uint32_t bits=0;
        if(exponent==0) {
            if(!mantissa)bits=sign;
            else {
                uint32_t m=mantissa;int shift=0;
                while(!(m&0x400U)){m<<=1;++shift;}
                m&=1023U;bits=sign|(uint32_t(127-15-shift+1)<<23)|(m<<13);
            }
        } else if(exponent==31)bits=sign|0x7f800000U|(mantissa<<13);
        else bits=sign|((exponent+112U)<<23)|(mantissa<<13);
        float value=0.0f;std::memcpy(&value,&bits,4);sum=std::fma(value,input[i],sum);
    }
    return sum;
#else
    float sum=0.0f;
    for(size_t i=0;i<n;++i) {
        uint16_t h=0;std::memcpy(&h,weights+i*2,2);
        const uint32_t sign=uint32_t(h&0x8000U)<<16;
        const uint32_t exponent=(h>>10)&31U,mantissa=h&1023U;
        uint32_t bits=0;
        if(exponent==0) {
            if(!mantissa)bits=sign;
            else {
                uint32_t m=mantissa;int shift=0;
                while(!(m&0x400U)){m<<=1;++shift;}
                m&=1023U;bits=sign|(uint32_t(127-15-shift+1)<<23)|(m<<13);
            }
        } else if(exponent==31)bits=sign|0x7f800000U|(mantissa<<13);
        else bits=sign|((exponent+112U)<<23)|(mantissa<<13);
        float value=0.0f;std::memcpy(&value,&bits,4);sum=std::fma(value,input[i],sum);
    }
    return sum;
#endif
}

extern "C" void lamer_axpy_f32_avx2(float* destination,const float* source,float scale,size_t n) {
    if(!destination||!source)return;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
    const __m256 factor=_mm256_set1_ps(scale);
    size_t i=0;
    for(;i+32<=n;i+=32) {
        __m256 d0=_mm256_loadu_ps(destination+i);
        __m256 d1=_mm256_loadu_ps(destination+i+8);
        __m256 d2=_mm256_loadu_ps(destination+i+16);
        __m256 d3=_mm256_loadu_ps(destination+i+24);
        d0=_mm256_fmadd_ps(factor,_mm256_loadu_ps(source+i),d0);
        d1=_mm256_fmadd_ps(factor,_mm256_loadu_ps(source+i+8),d1);
        d2=_mm256_fmadd_ps(factor,_mm256_loadu_ps(source+i+16),d2);
        d3=_mm256_fmadd_ps(factor,_mm256_loadu_ps(source+i+24),d3);
        _mm256_storeu_ps(destination+i,d0);
        _mm256_storeu_ps(destination+i+8,d1);
        _mm256_storeu_ps(destination+i+16,d2);
        _mm256_storeu_ps(destination+i+24,d3);
    }
    for(;i<n;++i)destination[i]=std::fma(scale,source[i],destination[i]);
#else
    for(size_t i=0;i<n;++i)destination[i]=std::fma(scale,source[i],destination[i]);
#endif
}
