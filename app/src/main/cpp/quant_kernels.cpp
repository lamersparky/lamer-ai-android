#include "quant_kernels.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace lamer::quant {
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
 return (n/Q4K_BLOCK_VALUES)*Q4K_BLOCK_BYTES;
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
 return (n/Q4K_BLOCK_VALUES)*Q6K_BLOCK_BYTES;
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

}
