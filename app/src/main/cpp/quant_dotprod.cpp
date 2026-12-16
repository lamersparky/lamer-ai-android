#include <cstddef>
#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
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
#else
    int32_t sum=0;
    for(size_t i=0;i<count;++i)sum+=int32_t(a[i])*int32_t(b[i]);
    return sum;
#endif
}
