#include "quant_kernels.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>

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
   if((group&1U)==0) {
    for(unsigned j=0;j<32;++j)sum=std::fma(ds*float(packed[j]&15U)-dm,values[j],sum);
   } else {
    for(unsigned j=0;j<32;++j)sum=std::fma(ds*float(packed[j]>>4)-dm,values[j],sum);
   }
  }
 }
 return sum;
}
}
