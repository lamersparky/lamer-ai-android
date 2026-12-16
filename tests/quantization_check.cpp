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
 std::cout<<"PASS Q4_K layout, packed nibbles, group scales, dequantized lookup, dot product\n";return 0;
 }catch(const std::exception& e){std::cerr<<"FAIL Q4_K checks: "<<e.what()<<'\n';return 1;}}
