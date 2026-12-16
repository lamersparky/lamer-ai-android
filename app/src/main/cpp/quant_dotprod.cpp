#include <cstddef>
#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#elif defined(__x86_64__) && defined(__AVX2__)
#include <immintrin.h>
#endif

extern "C" int32_t lamer_dotprod_i8(const int8_t* a,const int8_t* b,size_t count) {
    if(!a||!b)return 0;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t accum=vdupq_n_s32(0);
    size_t i=0;
    for(;i+16<=count;i+=16)
        accum=vdotq_s32(accum,vld1q_s8(a+i),vld1q_s8(b+i));
    int32_t sum=vaddvq_s32(accum);
    for(;i<count;++i)sum+=int32_t(a[i])*int32_t(b[i]);
    return sum;
#elif defined(__x86_64__) && defined(__AVX2__)
    const __m256i ones=_mm256_set1_epi16(1);
    __m256i accum=_mm256_setzero_si256();
    size_t i=0;
    for(;i+16<=count;i+=16) {
        const __m128i a8=_mm_loadu_si128(reinterpret_cast<const __m128i*>(a+i));
        const __m128i b8=_mm_loadu_si128(reinterpret_cast<const __m128i*>(b+i));
        const __m256i a16=_mm256_cvtepi8_epi16(a8);
        const __m256i b16=_mm256_cvtepi8_epi16(b8);
        const __m256i products=_mm256_mullo_epi16(a16,b16);
        accum=_mm256_add_epi32(accum,_mm256_madd_epi16(products,ones));
    }
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes),accum);
    int32_t sum=0;for(int32_t lane:lanes)sum+=lane;
    for(;i<count;++i)sum+=int32_t(a[i])*int32_t(b[i]);
    return sum;
#else
    int32_t sum=0;
    for(size_t i=0;i<count;++i)sum+=int32_t(a[i])*int32_t(b[i]);
    return sum;
#endif
}
