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
    __m256i accum=_mm256_setzero_si256();
    size_t i=0;
    for(;i+16<=count;i+=16) {
        const __m128i a8=_mm_loadu_si128(reinterpret_cast<const __m128i*>(a+i));
        const __m128i b8=_mm_loadu_si128(reinterpret_cast<const __m128i*>(b+i));
        const __m256i a16=_mm256_cvtepi8_epi16(a8);
        const __m256i b16=_mm256_cvtepi8_epi16(b8);
        accum=_mm256_add_epi32(accum,_mm256_madd_epi16(a16,b16));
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


extern "C" int32_t lamer_dot_q4_group(const uint8_t* packed,const int8_t* activations,bool highNibble) {
    if(!packed||!activations)return 0;
#if defined(__x86_64__) && defined(__AVX2__)
    const __m256i mask=_mm256_set1_epi8(0x0f);
    const __m256i raw=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed));
    const __m256i quantized=highNibble
        ? _mm256_and_si256(_mm256_srli_epi16(raw,4),_mm256_set1_epi16(0x0f0f))
        : _mm256_and_si256(raw,mask);
    const __m256i act=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(activations));
    const __m256i pairs=_mm256_maddubs_epi16(quantized,act);
    const __m256i sums=_mm256_madd_epi16(pairs,_mm256_set1_epi16(1));
    alignas(32) int32_t lanes[8];_mm256_store_si256(reinterpret_cast<__m256i*>(lanes),sums);
    int32_t result=0;for(int32_t v:lanes)result+=v;return result;
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask=vdupq_n_u8(15);
    int32x4_t accum=vdupq_n_s32(0);
    for(unsigned offset=0;offset<32;offset+=16) {
        const uint8x16_t raw=vld1q_u8(packed+offset);
        const uint8x16_t q=highNibble?vandq_u8(vshrq_n_u8(raw,4),mask):vandq_u8(raw,mask);
        accum=vdotq_s32(accum,vreinterpretq_s8_u8(q),vld1q_s8(activations+offset));
    }
    return vaddvq_s32(accum);
#else
    int32_t result=0;
    for(unsigned i=0;i<32;++i) {
        const unsigned q=highNibble?(packed[i]>>4):(packed[i]&15U);
        result+=int32_t(q)*int32_t(activations[i]);
    }
    return result;
#endif
}

#if defined(__x86_64__)
static __m128i shiftRight16(__m128i value,unsigned shift) {
    switch(shift) {
        case 0:return value;
        case 2:return _mm_srli_epi16(value,2);
        case 4:return _mm_srli_epi16(value,4);
        case 6:return _mm_srli_epi16(value,6);
        default:return _mm_setzero_si128();
    }
}
#endif
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
static uint8x16_t shiftRightBytes(uint8x16_t value,unsigned shift) {
    switch(shift) {
        case 0:return value;
        case 2:return vshrq_n_u8(value,2);
        case 4:return vshrq_n_u8(value,4);
        case 6:return vshrq_n_u8(value,6);
        default:return vdupq_n_u8(0);
    }
}
#endif
extern "C" int32_t lamer_dot_q6_subgroup(const uint8_t* low,const uint8_t* high,
                                          unsigned lowShift,unsigned highShift,
                                          const int8_t* activations) {
    if(!low||!high||!activations)return 0;
#if defined(__x86_64__) && defined(__AVX2__)
    const __m128i lowBytes=_mm_loadu_si128(reinterpret_cast<const __m128i*>(low));
    const __m128i highBytes=_mm_loadu_si128(reinterpret_cast<const __m128i*>(high));
    const __m128i lowValues=_mm_and_si128(shiftRight16(lowBytes,lowShift),_mm_set1_epi16(0x0f0f));
    const __m128i highValues=_mm_and_si128(shiftRight16(highBytes,highShift),_mm_set1_epi16(0x0303));
    const __m128i quantized=_mm_or_si128(lowValues,_mm_slli_epi16(highValues,4));
    const __m128i act=_mm_loadu_si128(reinterpret_cast<const __m128i*>(activations));
    const __m128i pairs=_mm_maddubs_epi16(quantized,act);
    const __m128i sums=_mm_madd_epi16(pairs,_mm_set1_epi16(1));
    alignas(16) int32_t lanes[4];_mm_store_si128(reinterpret_cast<__m128i*>(lanes),sums);
    return lanes[0]+lanes[1]+lanes[2]+lanes[3];
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t lowValues=vandq_u8(shiftRightBytes(vld1q_u8(low),lowShift),vdupq_n_u8(15));
    const uint8x16_t highValues=vandq_u8(shiftRightBytes(vld1q_u8(high),highShift),vdupq_n_u8(3));
    const uint8x16_t quantized=vorrq_u8(lowValues,vshlq_n_u8(highValues,4));
    int32x4_t accum=vdotq_s32(vdupq_n_s32(0),vreinterpretq_s8_u8(quantized),vld1q_s8(activations));
    return vaddvq_s32(accum);
#else
    int32_t result=0;
    for(unsigned i=0;i<16;++i) {
        const unsigned q=((low[i]>>lowShift)&15U)|(((high[i]>>highShift)&3U)<<4);
        result+=int32_t(q)*int32_t(activations[i]);
    }
    return result;
#endif
}


extern "C" void lamer_dot_q4_block(const uint8_t* packed,const int8_t* activations,int32_t* output) {
    if(!packed||!activations||!output)return;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    // Each packed byte contains two adjacent 4-bit groups. Decode both from
    // one load and feed SDOT in parallel, halving packed-weight load traffic.
    const uint8x16_t nibbleMask=vdupq_n_u8(15);
    for(unsigned pair=0;pair<4;++pair) {
        const uint8_t* source=packed+pair*32U;
        const int8_t* evenActivations=activations+pair*64U;
        const int8_t* oddActivations=evenActivations+32U;
        int32x4_t even=vdupq_n_s32(0),odd=vdupq_n_s32(0);
        for(unsigned offset=0;offset<32;offset+=16) {
            const uint8x16_t raw=vld1q_u8(source+offset);
            const uint8x16_t low=vandq_u8(raw,nibbleMask);
            const uint8x16_t high=vshrq_n_u8(raw,4);
            even=vdotq_s32(even,vreinterpretq_s8_u8(low),vld1q_s8(evenActivations+offset));
            odd=vdotq_s32(odd,vreinterpretq_s8_u8(high),vld1q_s8(oddActivations+offset));
        }
        output[pair*2U]=vaddvq_s32(even);
        output[pair*2U+1U]=vaddvq_s32(odd);
    }
#else
    for(unsigned group=0;group<8;++group)
        output[group]=lamer_dot_q4_group(packed+(group/2U)*32U,
                                         activations+group*32U,(group&1U)!=0);
#endif
}

extern "C" void lamer_dot_q4_block4(const uint8_t* const* packedRows,
                                      const int8_t* activations,size_t rowCount,int32_t* output) {
    if(!packedRows||!activations||!output||rowCount==0||rowCount>4)return;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask=vdupq_n_u8(15);
    if(rowCount==4) {
        // Fixed four-row path: named accumulators keep the hot state in
        // vector registers and let the compiler unroll the row dimension.
        for(unsigned pair=0;pair<4;++pair) {
            int32x4_t e0=vdupq_n_s32(0),e1=vdupq_n_s32(0);
            int32x4_t e2=vdupq_n_s32(0),e3=vdupq_n_s32(0);
            int32x4_t o0=vdupq_n_s32(0),o1=vdupq_n_s32(0);
            int32x4_t o2=vdupq_n_s32(0),o3=vdupq_n_s32(0);
            const int8_t* evenInput=activations+pair*64U;
            const int8_t* oddInput=evenInput+32U;
            for(unsigned offset=0;offset<32;offset+=16) {
                const int8x16_t aEven=vld1q_s8(evenInput+offset);
                const int8x16_t aOdd=vld1q_s8(oddInput+offset);
                const uint8x16_t r0=vld1q_u8(packedRows[0]+pair*32U+offset);
                const uint8x16_t r1=vld1q_u8(packedRows[1]+pair*32U+offset);
                const uint8x16_t r2=vld1q_u8(packedRows[2]+pair*32U+offset);
                const uint8x16_t r3=vld1q_u8(packedRows[3]+pair*32U+offset);
                e0=vdotq_s32(e0,vreinterpretq_s8_u8(vandq_u8(r0,mask)),aEven);
                e1=vdotq_s32(e1,vreinterpretq_s8_u8(vandq_u8(r1,mask)),aEven);
                e2=vdotq_s32(e2,vreinterpretq_s8_u8(vandq_u8(r2,mask)),aEven);
                e3=vdotq_s32(e3,vreinterpretq_s8_u8(vandq_u8(r3,mask)),aEven);
                o0=vdotq_s32(o0,vreinterpretq_s8_u8(vshrq_n_u8(r0,4)),aOdd);
                o1=vdotq_s32(o1,vreinterpretq_s8_u8(vshrq_n_u8(r1,4)),aOdd);
                o2=vdotq_s32(o2,vreinterpretq_s8_u8(vshrq_n_u8(r2,4)),aOdd);
                o3=vdotq_s32(o3,vreinterpretq_s8_u8(vshrq_n_u8(r3,4)),aOdd);
            }
            output[pair*2U]=vaddvq_s32(e0);
            output[8U+pair*2U]=vaddvq_s32(e1);
            output[16U+pair*2U]=vaddvq_s32(e2);
            output[24U+pair*2U]=vaddvq_s32(e3);
            output[pair*2U+1U]=vaddvq_s32(o0);
            output[8U+pair*2U+1U]=vaddvq_s32(o1);
            output[16U+pair*2U+1U]=vaddvq_s32(o2);
            output[24U+pair*2U+1U]=vaddvq_s32(o3);
        }
        return;
    }
    // Tail groups are uncommon. Keep this path compact and only touch the
    // active rows rather than doing work for padded rows.
    for(unsigned pair=0;pair<4;++pair) {
        int32x4_t even[3]={vdupq_n_s32(0),vdupq_n_s32(0),vdupq_n_s32(0)};
        int32x4_t odd[3]={vdupq_n_s32(0),vdupq_n_s32(0),vdupq_n_s32(0)};
        const int8_t* evenInput=activations+pair*64U;
        const int8_t* oddInput=evenInput+32U;
        for(unsigned offset=0;offset<32;offset+=16) {
            const int8x16_t aEven=vld1q_s8(evenInput+offset);
            const int8x16_t aOdd=vld1q_s8(oddInput+offset);
            for(size_t row=0;row<rowCount;++row) {
                const uint8x16_t raw=vld1q_u8(packedRows[row]+pair*32U+offset);
                const uint8x16_t low=vandq_u8(raw,mask);
                const uint8x16_t high=vshrq_n_u8(raw,4);
                even[row]=vdotq_s32(even[row],vreinterpretq_s8_u8(low),aEven);
                odd[row]=vdotq_s32(odd[row],vreinterpretq_s8_u8(high),aOdd);
            }
        }
        for(size_t row=0;row<rowCount;++row) {
            output[row*8U+pair*2U]=vaddvq_s32(even[row]);
            output[row*8U+pair*2U+1U]=vaddvq_s32(odd[row]);
        }
    }
#else
    for(size_t row=0;row<rowCount;++row)
        lamer_dot_q4_block(packedRows[row],activations,output+row*8U);
#endif
}
extern "C" void lamer_dot_q6_block(const uint8_t* block,const int8_t* activations,
                                    const int16_t* sums,int32_t* output) {
    if(!block||!activations||!sums||!output)return;
    for(unsigned halfBlock=0;halfBlock<2;++halfBlock) {
        const uint8_t* ql=block+halfBlock*64U;
        const uint8_t* qh=block+128U+halfBlock*32U;
        for(unsigned segment=0;segment<4;++segment) {
            const uint8_t* low=ql+((segment&1U)?32U:0U);
            const unsigned lowShift=segment>=2U?4U:0U;
            const unsigned highShift=segment*2U;
            const unsigned group=halfBlock*4U+segment;
            for(unsigned subgroup=0;subgroup<2;++subgroup) {
                const unsigned slot=group*2U+subgroup;
                const int8_t* a=activations+group*32U+subgroup*16U;
                const int32_t unsignedDot=lamer_dot_q6_subgroup(
                    low+subgroup*16U,qh+subgroup*16U,lowShift,highShift,a);
                output[slot]=unsignedDot-32*int32_t(sums[slot]);
            }
        }
    }
}
