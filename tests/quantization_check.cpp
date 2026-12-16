#include "../app/src/main/cpp/quant_kernels.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace lamer::quant;
static void check(bool v,const char* m){if(!v)throw std::runtime_error(m);}
static void putHalf(uint8_t* p,uint16_t v){std::memcpy(p,&v,2);}
int main(){try{
 std::vector<uint8_t> block(Q4K_BLOCK_BYTES,0);
 putHalf(block.data(),0x3c00); // d = 1
 putHalf(block.data()+2,0x0000); // dmin = 0
 // Six-bit group scales = 1, group minima = 0.
 for(unsigned i=0;i<4;++i)block[4+i]=1;
 for(unsigned i=4;i<8;++i)block[4+i]=0;
 for(unsigned i=8;i<12;++i)block[4+i]=1;
 for(unsigned i=0;i<128;++i)block[16+i]=0x21; // low nibble 1, high nibble 2
 check(q4kByteCount(256)==144,"Q4_K block byte count");
 check(std::fabs(q4kValue(block.data(),0)-1.0f)<1e-6f,"Q4_K low nibble");
 check(std::fabs(q4kValue(block.data(),32)-2.0f)<1e-6f,"Q4_K high nibble");
 check(std::fabs(q4kValue(block.data(),255)-2.0f)<1e-6f,"Q4_K final group");
 std::vector<float> x(256,1.0f);
 check(std::fabs(q4kDot(block.data(),x.data(),x.size())-384.0f)<1e-4f,"Q4_K dot product");
 bool rejected=false;try{(void)q4kByteCount(255);}catch(const std::invalid_argument&){rejected=true;}
 check(rejected,"Q4_K rejects incomplete block");

 std::vector<uint8_t> q6(Q6K_BLOCK_BYTES,0);
 for(unsigned i=0;i<128;++i)q6[i]=0x11; // low nibbles for q1/q3 and q2/q4
 for(unsigned i=128;i<192;++i)q6[i]=0x55; // upper two bits = 1 for all four groups
 for(unsigned i=192;i<208;++i)q6[i]=1; // signed subgroup scales
 putHalf(q6.data()+208,0x3c00); // super-block d = 1
 check(q6kByteCount(256)==210,"Q6_K block byte count");
 for(size_t index:{size_t(0),size_t(31),size_t(32),size_t(63),size_t(64),size_t(95),size_t(96),size_t(127),size_t(128),size_t(255)})
  check(std::fabs(q6kValue(q6.data(),index)-1.0f)<1e-6f,"Q6_K packed six-bit value");
 check(std::fabs(q6kDot(q6.data(),x.data(),x.size())-256.0f)<1e-4f,"Q6_K dot product");
 bool q6Rejected=false;try{(void)q6kByteCount(255);}catch(const std::invalid_argument&){q6Rejected=true;}
 check(q6Rejected,"Q6_K rejects incomplete block");
 std::cout<<"PASS Q4_K/Q6_K layouts, bit unpacking, scales, dequantized lookup, dot products\n";return 0;
 }catch(const std::exception& e){std::cerr<<"FAIL Q4_K checks: "<<e.what()<<'\n';return 1;}}
