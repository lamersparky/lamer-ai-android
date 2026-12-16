#include "quant_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#if defined(__aarch64__) && (defined(__ANDROID__) || defined(__linux__))
#include <sys/auxv.h>
#endif
#if defined(__x86_64__)
#include <cpuid.h>
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace lamer::quant {
extern "C" int32_t lamer_dotprod_i8(const int8_t*,const int8_t*,size_t);
extern "C" int32_t lamer_dot_q4_group(const uint8_t*,const int8_t*,bool);
extern "C" int32_t lamer_dot_q6_subgroup(const uint8_t*,const uint8_t*,unsigned,unsigned,const int8_t*);
extern "C" void lamer_dot_q4_block(const uint8_t*,const int8_t*,int32_t*);
extern "C" void lamer_dot_q4_block4(const uint8_t* const*,const int8_t*,size_t,int32_t*);
extern "C" void lamer_dot_q6_block(const uint8_t*,const int8_t*,const int16_t*,int32_t*);
namespace {
float halfToFloat(const uint8_t* p) {
 uint16_t h=0;std::memcpy(&h,p,sizeof(h));
 const uint32_t sign=uint32_t(h&0x8000U)<<16;
 uint32_t exp=(h>>10)&31U,mant=h&1023U,bits=0;
 if(exp==0) {
  if(!mant)bits=sign;
  else {int shift=0;while(!(mant&0x400U)){mant<<=1;++shift;}mant&=1023U;bits=sign|(uint32_t(127-15-shift+1)<<23)|(mant<<13);}
 } else if(exp==31)bits=sign|0x7f800000U|(mant<<13);
 else bits=sign|((exp+112U)<<23)|(mant<<13);
 float out;std::memcpy(&out,&bits,sizeof(out));return out;
}
void scaleMin(const uint8_t* s,unsigned j,unsigned& d,unsigned& m) {
 if(j<4){d=s[j]&63U;m=s[j+4]&63U;}
 else {d=(s[j+4]&15U)|((s[j-4]>>6)<<4);m=(s[j+4]>>4)|((s[j]>>6)<<4);}
}
void validate(const uint8_t* p,size_t n) {
 if(!p||!n||n%Q4K_BLOCK_VALUES)throw std::invalid_argument("Q4_K requires a non-empty multiple of 256 values");
}
}
size_t q4kByteCount(size_t n) {
 if(!n||n%Q4K_BLOCK_VALUES)throw std::invalid_argument("Q4_K tensor length must be divisible by 256");
 const size_t blocks=n/Q4K_BLOCK_VALUES;
 if(blocks>SIZE_MAX/Q4K_BLOCK_BYTES)throw std::invalid_argument("Q4_K tensor byte count overflows size_t");
 return blocks*Q4K_BLOCK_BYTES;
}
float q4kValue(const uint8_t* blocks,size_t index) {
 if(!blocks)throw std::invalid_argument("Q4_K block pointer is null");
 const size_t blockIndex=index/Q4K_BLOCK_VALUES,within=index%Q4K_BLOCK_VALUES;
 const uint8_t* b=blocks+blockIndex*Q4K_BLOCK_BYTES;
 const float d=halfToFloat(b),dmin=halfToFloat(b+2);
 const unsigned group=unsigned(within/32),local=unsigned(within%32);
 unsigned sc=0,mn=0;scaleMin(b+4,group,sc,mn);
 const uint8_t packed=b[16+(group/2)*32+local];
 const unsigned q=(group&1U)?(packed>>4):(packed&15U);
 return (d*float(sc))*float(q)-dmin*float(mn);
}
float q4kDot(const uint8_t* blocks,const float* x,size_t n) {
 validate(blocks,n);if(!x)throw std::invalid_argument("Q4_K vector pointer is null");
 float sum=0.0f;
 for(size_t blockIndex=0;blockIndex<n/Q4K_BLOCK_VALUES;++blockIndex) {
  const uint8_t* b=blocks+blockIndex*Q4K_BLOCK_BYTES;
  const float d=halfToFloat(b),dmin=halfToFloat(b+2);
  const uint8_t* scales=b+4;const uint8_t* quants=b+16;
  const size_t xBase=blockIndex*Q4K_BLOCK_VALUES;
  for(unsigned group=0;group<8;++group) {
   unsigned sc=0,mn=0;scaleMin(scales,group,sc,mn);
   const uint8_t* packed=quants+(group/2)*32;
   const float ds=d*float(sc),dm=dmin*float(mn);
   const float* values=x+xBase+size_t(group)*32;
#if defined(__aarch64__) && defined(__ARM_NEON)
   float32x4_t acc0=vdupq_n_f32(0),acc1=vdupq_n_f32(0);
   float32x4_t acc2=vdupq_n_f32(0),acc3=vdupq_n_f32(0);
   for(unsigned j=0;j<32;j+=16) {
    const uint8x16_t raw=vld1q_u8(packed+j);
    const uint8x16_t nibble=(group&1U)
      ? vshrq_n_u8(raw,4)
      : vandq_u8(raw,vdupq_n_u8(15));
    const uint16x8_t low=vmovl_u8(vget_low_u8(nibble));
    const uint16x8_t high=vmovl_u8(vget_high_u8(nibble));
    const float32x4_t q0=vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(low))),ds),vdupq_n_f32(dm));
    const float32x4_t q1=vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(low))),ds),vdupq_n_f32(dm));
    const float32x4_t q2=vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(high))),ds),vdupq_n_f32(dm));
    const float32x4_t q3=vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(high))),ds),vdupq_n_f32(dm));
    const float* v=values+j;
    acc0=vfmaq_f32(acc0,q0,vld1q_f32(v));
    acc1=vfmaq_f32(acc1,q1,vld1q_f32(v+4));
    acc2=vfmaq_f32(acc2,q2,vld1q_f32(v+8));
    acc3=vfmaq_f32(acc3,q3,vld1q_f32(v+12));
   }
   sum+=vaddvq_f32(vaddq_f32(vaddq_f32(acc0,acc1),vaddq_f32(acc2,acc3)));
#else
   if((group&1U)==0) {
    for(unsigned j=0;j<32;++j)sum=std::fma(ds*float(packed[j]&15U)-dm,values[j],sum);
   } else {
    for(unsigned j=0;j<32;++j)sum=std::fma(ds*float(packed[j]>>4)-dm,values[j],sum);
   }
#endif
  }
 }
 return sum;
}
size_t q6kByteCount(size_t n) {
 if(!n||n%Q4K_BLOCK_VALUES)throw std::invalid_argument("Q6_K tensor length must be divisible by 256");
 const size_t blocks=n/Q4K_BLOCK_VALUES;
 if(blocks>SIZE_MAX/Q6K_BLOCK_BYTES)throw std::invalid_argument("Q6_K tensor byte count overflows size_t");
 return blocks*Q6K_BLOCK_BYTES;
}
float q6kValue(const uint8_t* blocks,size_t index) {
 if(!blocks)throw std::invalid_argument("Q6_K block pointer is null");
 const size_t blockIndex=index/Q4K_BLOCK_VALUES,within=index%Q4K_BLOCK_VALUES;
 const uint8_t* b=blocks+blockIndex*Q6K_BLOCK_BYTES;
 const unsigned halfBlock=unsigned(within/128U);
 const unsigned segment=unsigned((within%128U)/32U);
 const unsigned lane=unsigned(within%32U);
 const uint8_t* ql=b+halfBlock*64U;
 const uint8_t* qh=b+128U+halfBlock*32U;
 const int8_t* scales=reinterpret_cast<const int8_t*>(b+192U)+halfBlock*8U;
 const uint8_t packed=ql[(segment&1U)?lane+32U:lane];
 const unsigned low=(packed>>(segment>=2U?4U:0U))&15U;
 const unsigned high=(qh[lane]>>(segment*2U))&3U;
 const int q=int(low|(high<<4))-32;
 const int scale=scales[segment*2U+lane/16U];
 const float d=halfToFloat(b+208U);
 return d*float(scale)*float(q);
}
float q6kDot(const uint8_t* blocks,const float* x,size_t n) {
 if(!blocks||!x||!n||n%Q4K_BLOCK_VALUES)
  throw std::invalid_argument("Q6_K requires a vector and a non-empty multiple of 256 values");
 float sum=0.0f;
 for(size_t blockIndex=0;blockIndex<n/Q4K_BLOCK_VALUES;++blockIndex) {
  const uint8_t* b=blocks+blockIndex*Q6K_BLOCK_BYTES;
  const float d=halfToFloat(b+208U);
#if defined(__aarch64__) && defined(__ARM_NEON)
  float32x4_t acc0=vdupq_n_f32(0),acc1=vdupq_n_f32(0);
  float32x4_t acc2=vdupq_n_f32(0),acc3=vdupq_n_f32(0);
  for(unsigned halfBlock=0;halfBlock<2;++halfBlock) {
   const uint8_t* ql=b+halfBlock*64U;
   const uint8_t* qh=b+128U+halfBlock*32U;
   const int8_t* scales=reinterpret_cast<const int8_t*>(b+192U)+halfBlock*8U;
   for(unsigned segment=0;segment<4;++segment) {
    const unsigned nibbleShift=segment>=2U?4U:0U;
    const unsigned highShift=segment*2U;
    for(unsigned sub=0;sub<2;++sub) {
     const size_t inOffset=blockIndex*Q4K_BLOCK_VALUES+halfBlock*128U+segment*32U+sub*16U;
     const uint8_t* lowBytes=ql+((segment&1U)?32U:0U)+sub*16U;
     const uint8_t* highBytes=qh+sub*16U;
     const uint8x16_t raw=vld1q_u8(lowBytes);
     const uint8x16_t low=nibbleShift?vshrq_n_u8(raw,4):vandq_u8(raw,vdupq_n_u8(15));
     const uint8x16_t shiftedHigh=vshlq_u8(vld1q_u8(highBytes),vdupq_n_s8(-static_cast<int8_t>(highShift)));
     const uint8x16_t highBits=vandq_u8(shiftedHigh,vdupq_n_u8(3));
     const uint8x16_t sixBits=vorrq_u8(low,vshlq_n_u8(highBits,4));
     const uint16x8_t lo16=vmovl_u8(vget_low_u8(sixBits));
     const uint16x8_t hi16=vmovl_u8(vget_high_u8(sixBits));
     const float32x4_t q0=vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))),vdupq_n_f32(32)),d*float(scales[segment*2U+sub]));
     const float32x4_t q1=vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16))),vdupq_n_f32(32)),d*float(scales[segment*2U+sub]));
     const float32x4_t q2=vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))),vdupq_n_f32(32)),d*float(scales[segment*2U+sub]));
     const float32x4_t q3=vmulq_n_f32(vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16))),vdupq_n_f32(32)),d*float(scales[segment*2U+sub]));
     const float* v=x+inOffset;
     acc0=vfmaq_f32(acc0,q0,vld1q_f32(v));
     acc1=vfmaq_f32(acc1,q1,vld1q_f32(v+4));
     acc2=vfmaq_f32(acc2,q2,vld1q_f32(v+8));
     acc3=vfmaq_f32(acc3,q3,vld1q_f32(v+12));
    }
   }
  }
  sum+=vaddvq_f32(vaddq_f32(vaddq_f32(acc0,acc1),vaddq_f32(acc2,acc3)));
#else
  for(unsigned halfBlock=0;halfBlock<2;++halfBlock) {
   const uint8_t* ql=b+halfBlock*64U;
   const uint8_t* qh=b+128U+halfBlock*32U;
   const int8_t* scales=reinterpret_cast<const int8_t*>(b+192U)+halfBlock*8U;
   for(unsigned segment=0;segment<4;++segment) {
    const uint8_t* packed=ql+((segment&1U)?32U:0U);
    const unsigned shift=segment>=2U?4U:0U;
    const unsigned highShift=segment*2U;
    for(unsigned lane=0;lane<32;++lane) {
     const unsigned low=(packed[lane]>>shift)&15U;
     const unsigned high=(qh[lane]>>highShift)&3U;
     const int q=int(low|(high<<4))-32;
     const int scale=scales[segment*2U+lane/16U];
     const float weight=d*float(scale)*float(q);
     const size_t xi=blockIndex*Q4K_BLOCK_VALUES+halfBlock*128U+segment*32U+lane;
     sum=std::fma(weight,x[xi],sum);
    }
   }
  }
#endif
 }
 return sum;
}

namespace {
#if defined(__aarch64__) && (defined(__ANDROID__) || defined(__linux__))
bool hasArmDotProd() {
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1UL << 20)
#endif
 static const bool available=(getauxval(AT_HWCAP)&HWCAP_ASIMDDP)!=0;
 return available;
}
#endif
#if defined(__x86_64__)
bool hasX86Avx2() {
 static const bool available=[] {
  uint32_t eax=0,ebx=0,ecx=0,edx=0;
  if(!__get_cpuid(1,&eax,&ebx,&ecx,&edx))return false;
  const uint32_t required=(1U<<27)|(1U<<28); // OSXSAVE + AVX
  if((ecx&required)!=required)return false;
  uint32_t xcr0=0,xcr1=0;
  __asm__ volatile(".byte 0x0f,0x01,0xd0":"=a"(xcr0),"=d"(xcr1):"c"(0));
  (void)xcr1;
  if((xcr0&0x6U)!=0x6U)return false; // OS has enabled XMM and YMM state.
  if(!__get_cpuid_count(7,0,&eax,&ebx,&ecx,&edx))return false;
  return (ebx&(1U<<5))!=0; // AVX2.
 }();
 return available;
}
#endif
int32_t dotI8(const int8_t* a,const int8_t* b,size_t n) {
#if defined(__aarch64__) && (defined(__ANDROID__) || defined(__linux__))
 if(hasArmDotProd())return lamer_dotprod_i8(a,b,n);
#endif
#if defined(__x86_64__)
 if(hasX86Avx2())return lamer_dotprod_i8(a,b,n);
#endif
#if defined(__ARM_FEATURE_DOTPROD)
 int32x4_t accum=vdupq_n_s32(0);
 size_t i=0;
 for(;i+16<=n;i+=16)accum=vdotq_s32(accum,vld1q_s8(a+i),vld1q_s8(b+i));
 int32_t sum=vaddvq_s32(accum);
 for(;i<n;++i)sum+=int32_t(a[i])*int32_t(b[i]);
 return sum;
#elif defined(__aarch64__) && defined(__ARM_NEON)
 int32x4_t accum=vdupq_n_s32(0);
 size_t i=0;
 for(;i+8<=n;i+=8)accum=vaddq_s32(accum,vpaddlq_s16(vmull_s8(vld1_s8(a+i),vld1_s8(b+i))));
 int32_t sum=vaddvq_s32(accum);
 for(;i<n;++i)sum+=int32_t(a[i])*int32_t(b[i]);
 return sum;
#else
 int32_t sum=0;for(size_t i=0;i<n;++i)sum+=int32_t(a[i])*int32_t(b[i]);return sum;
#endif
}
bool hasPackedQuantKernels() {
#if defined(__aarch64__) && (defined(__ANDROID__) || defined(__linux__))
 return hasArmDotProd();
#elif defined(__x86_64__)
 return hasX86Avx2();
#else
 return false;
#endif
}
void checkQ8Inputs(const uint8_t* weights,const int8_t* q8,const float* scales,const int16_t* sums,size_t n) {
 if(!weights||!q8||!scales||!sums||!n||n%Q4K_BLOCK_VALUES)
  throw std::invalid_argument("K-quant Q8_K dot requires valid pointers and a multiple of 256 values");
}
}
void quantizeQ8K(const float* input,size_t n,std::vector<int8_t>& q8,
                 std::vector<float>& scales,std::vector<int16_t>& sums) {
 if(!input||!n||n%Q4K_BLOCK_VALUES)
  throw std::invalid_argument("Q8_K input must be a non-empty multiple of 256 values");
 const size_t blocks=n/Q4K_BLOCK_VALUES;
 q8.resize(n);scales.resize(blocks);sums.assign(blocks*16U,0);
 for(size_t b=0;b<blocks;++b) {
  const float* source=input+b*Q4K_BLOCK_VALUES;
#if defined(__aarch64__) && defined(__ARM_NEON)
  // Q8_K is exactly sixteen 16-value correction groups. Scan four vectors
  // at a time, checking finiteness and reducing max-abs without scalar lanes.
  float32x4_t max0=vdupq_n_f32(0),max1=vdupq_n_f32(0);
  float32x4_t max2=vdupq_n_f32(0),max3=vdupq_n_f32(0);
  uint32x4_t invalid=vdupq_n_u32(0);
  const float32x4_t largest=vdupq_n_f32(std::numeric_limits<float>::max());
  for(size_t i=0;i<Q4K_BLOCK_VALUES;i+=16) {
   const float32x4_t v0=vld1q_f32(source+i);
   const float32x4_t v1=vld1q_f32(source+i+4);
   const float32x4_t v2=vld1q_f32(source+i+8);
   const float32x4_t v3=vld1q_f32(source+i+12);
   const float32x4_t a0=vabsq_f32(v0),a1=vabsq_f32(v1);
   const float32x4_t a2=vabsq_f32(v2),a3=vabsq_f32(v3);
   max0=vmaxq_f32(max0,a0);max1=vmaxq_f32(max1,a1);
   max2=vmaxq_f32(max2,a2);max3=vmaxq_f32(max3,a3);
   invalid=vorrq_u32(invalid,vmvnq_u32(vcleq_f32(a0,largest)));
   invalid=vorrq_u32(invalid,vmvnq_u32(vcleq_f32(a1,largest)));
   invalid=vorrq_u32(invalid,vmvnq_u32(vcleq_f32(a2,largest)));
   invalid=vorrq_u32(invalid,vmvnq_u32(vcleq_f32(a3,largest)));
  }
  if(vmaxvq_u32(invalid)!=0)
   throw std::invalid_argument("Q8_K input contains a non-finite value");
  const float maxAbs=vmaxvq_f32(vmaxq_f32(vmaxq_f32(max0,max1),vmaxq_f32(max2,max3)));
  const float d=maxAbs>0?maxAbs/127.0f:0.0f;
  scales[b]=d;
  int8_t* destination=q8.data()+b*Q4K_BLOCK_VALUES;
  if(d==0.0f) {
   std::memset(destination,0,Q4K_BLOCK_VALUES);
   continue;
  }
  const float inverse=1.0f/d;
  const int32x4_t lower=vdupq_n_s32(-127),upper=vdupq_n_s32(127);
  for(size_t group=0;group<16;++group) {
   const size_t i=group*16U;
   const int32x4_t q0=vminq_s32(upper,vmaxq_s32(lower,vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(source+i),inverse))));
   const int32x4_t q1=vminq_s32(upper,vmaxq_s32(lower,vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(source+i+4),inverse))));
   const int32x4_t q2=vminq_s32(upper,vmaxq_s32(lower,vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(source+i+8),inverse))));
   const int32x4_t q3=vminq_s32(upper,vmaxq_s32(lower,vcvtaq_s32_f32(vmulq_n_f32(vld1q_f32(source+i+12),inverse))));
   const int16x8_t lo=vcombine_s16(vqmovn_s32(q0),vqmovn_s32(q1));
   const int16x8_t hi=vcombine_s16(vqmovn_s32(q2),vqmovn_s32(q3));
   const int8x16_t packed=vcombine_s8(vqmovn_s16(lo),vqmovn_s16(hi));
   vst1q_s8(destination+i,packed);
   sums[b*16U+group]=vaddlvq_s8(packed);
  }
#else
  float maxAbs=0;
  for(size_t i=0;i<Q4K_BLOCK_VALUES;++i) {
   const float value=source[i];
   if(!std::isfinite(value))throw std::invalid_argument("Q8_K input contains a non-finite value");
   maxAbs=std::max(maxAbs,std::fabs(value));
  }
  const float d=maxAbs>0?maxAbs/127.0f:0.0f;scales[b]=d;
  for(size_t i=0;i<Q4K_BLOCK_VALUES;++i) {
   const float value=source[i];
   const int q=d>0?std::max(-127,std::min(127,int(std::round(value/d)))):0;
   q8[b*Q4K_BLOCK_VALUES+i]=int8_t(q);
   sums[b*16U+i/16U]=int16_t(int(sums[b*16U+i/16U])+q);
  }
#endif
 }
}
float q4kDotQ8K(const uint8_t* weights,const int8_t* q8,const float* blockScales,const int16_t* groupSums,size_t n) {
 checkQ8Inputs(weights,q8,blockScales,groupSums,n);
 float result=0;
 const bool packedFast=hasPackedQuantKernels();
 for(size_t block=0;block<n/Q4K_BLOCK_VALUES;++block) {
  const uint8_t* b=weights+block*Q4K_BLOCK_BYTES;
  const float d=halfToFloat(b),dmin=halfToFloat(b+2),d8=blockScales[block];
  const uint8_t* packed=b+16;const int8_t* activations=q8+block*Q4K_BLOCK_VALUES;
  int32_t dots[8]{};
  if(packedFast)lamer_dot_q4_block(packed,activations,dots);
  for(unsigned group=0;group<8;++group) {
   unsigned sc=0,mn=0;scaleMin(b+4,group,sc,mn);
   if(!packedFast) {
    int8_t qValues[32];
    const uint8_t* row=packed+(group/2U)*32U;
    for(unsigned j=0;j<32;++j)qValues[j]=int8_t((group&1U)?(row[j]>>4):(row[j]&15U));
    dots[group]=dotI8(qValues,activations+group*32U,32);
   }
   const int32_t sumQ=int32_t(groupSums[block*16U+group*2U])+int32_t(groupSums[block*16U+group*2U+1U]);
   result=std::fma(d*d8*float(sc),float(dots[group]),result);
   result=std::fma(-dmin*d8*float(mn),float(sumQ),result);
  }
 }
 return result;
}
void q4kDotQ8K4(const uint8_t* const* rowWeights,size_t rowCount,
                 const int8_t* q8,const float* blockScales,
                 const int16_t* groupSums,size_t n,float* output) {
 if(!rowWeights||!output||rowCount==0||rowCount>4||
    !q8||!blockScales||!groupSums||!n||n%Q4K_BLOCK_VALUES)
  throw std::invalid_argument("Q4_K four-row dot requires one to four valid rows and Q8_K activations");
 for(size_t row=0;row<rowCount;++row)
  if(!rowWeights[row])throw std::invalid_argument("Q4_K matrix row pointer is null");
 if(!hasPackedQuantKernels()) {
  for(size_t row=0;row<rowCount;++row)
   output[row]=q4kDotQ8K(rowWeights[row],q8,blockScales,groupSums,n);
  return;
 }
 const size_t blocks=n/Q4K_BLOCK_VALUES;
 float results[4]{};
 for(size_t block=0;block<blocks;++block) {
  const uint8_t* blockRows[4]{};
  const uint8_t* packedRows[4]{};
  int32_t dots[32]{};
  const int8_t* activations=q8+block*Q4K_BLOCK_VALUES;
  const float d8=blockScales[block];
  int32_t activationSums[8];
  for(unsigned group=0;group<8;++group)
   activationSums[group]=int32_t(groupSums[block*16U+group*2U])+
                         int32_t(groupSums[block*16U+group*2U+1U]);
  for(size_t row=0;row<rowCount;++row) {
   blockRows[row]=rowWeights[row]+block*Q4K_BLOCK_BYTES;
   packedRows[row]=blockRows[row]+16U;
  }
  lamer_dot_q4_block4(packedRows,activations,rowCount,dots);
  for(size_t row=0;row<rowCount;++row) {
   const uint8_t* b=blockRows[row];
   const float scaledD=halfToFloat(b)*d8,scaledMin=halfToFloat(b+2U)*d8;
   unsigned scales[8]{},minimums[8]{};
   for(unsigned group=0;group<8;++group)
    scaleMin(b+4U,group,scales[group],minimums[group]);
   for(unsigned group=0;group<8;++group) {
    results[row]=std::fma(scaledD*float(scales[group]),
                          float(dots[row*8U+group]),results[row]);
    results[row]=std::fma(-scaledMin*float(minimums[group]),
                          float(activationSums[group]),results[row]);
   }
  }
 }
 for(size_t row=0;row<rowCount;++row)output[row]=results[row];
}

float q6kDotQ8K(const uint8_t* weights,const int8_t* q8,const float* blockScales,const int16_t* groupSums,size_t n) {
 checkQ8Inputs(weights,q8,blockScales,groupSums,n);
 float result=0;
 const bool packedFast=hasPackedQuantKernels();
 for(size_t block=0;block<n/Q4K_BLOCK_VALUES;++block) {
  const uint8_t* b=weights+block*Q6K_BLOCK_BYTES;
  const float d=halfToFloat(b+208U),d8=blockScales[block];
  const int8_t* scales=reinterpret_cast<const int8_t*>(b+192U);
  int32_t dots[16]{};
  const int8_t* activations=q8+block*Q4K_BLOCK_VALUES;
  if(packedFast)lamer_dot_q6_block(b,activations,groupSums+block*16U,dots);
  for(unsigned halfBlock=0;halfBlock<2;++halfBlock) {
   const uint8_t* ql=b+halfBlock*64U;
   const uint8_t* qh=b+128U+halfBlock*32U;
   for(unsigned segment=0;segment<4;++segment) {
    const uint8_t* low=ql+((segment&1U)?32U:0U);
    const unsigned lowShift=segment>=2U?4U:0U,highShift=segment*2U;
    const unsigned group=halfBlock*4U+segment;
    const size_t offset=group*32U;
    for(unsigned subgroup=0;subgroup<2;++subgroup) {
     const unsigned slot=group*2U+subgroup;
     if(!packedFast) {
      int8_t qValues[16];
      for(unsigned lane=0;lane<16;++lane) {
       const unsigned index=subgroup*16U+lane;
       const unsigned lo=(low[index]>>lowShift)&15U;
       const unsigned hi=(qh[index]>>highShift)&3U;
       qValues[lane]=int8_t(int(lo|(hi<<4))-32);
      }
      dots[slot]=dotI8(qValues,activations+offset+subgroup*16U,16);
     }
     const int scale=scales[slot];
     result=std::fma(d*d8*float(scale),float(dots[slot]),result);
    }
   }
  }
 }
 return result;
}

}
