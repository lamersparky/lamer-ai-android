#include "../app/src/main/cpp/quant_kernels.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <utility>
#include <stdexcept>
#include <vector>
using namespace lamer::quant;
extern "C" int32_t lamer_dotprod_i8(const int8_t*,const int8_t*,size_t);
static void check(bool v,const char* m){if(!v)throw std::runtime_error(m);}
static void putHalf(uint8_t* p,uint16_t v){std::memcpy(p,&v,2);}
int main(){try{
 std::vector<uint8_t> block(Q4K_BLOCK_BYTES,0);
 std::vector<int8_t> dotA(39),dotB(39);int32_t dotExpected=0;
 for(size_t i=1;i<38;++i){dotA[i]=int8_t(int(i%13)-6);dotB[i]=int8_t(int(i%9)-4);dotExpected+=int32_t(dotA[i])*int32_t(dotB[i]);}
 check(lamer_dotprod_i8(dotA.data()+1,dotB.data()+1,37)==dotExpected,"ARM SDOT/x86 AVX2/scalar dot dispatch, unaligned and tail");
 std::vector<int8_t> extremeA(32,-128),extremeB(32,-128);
 check(lamer_dotprod_i8(extremeA.data(),extremeB.data(),extremeA.size())==32*128*128,
       "integer dot handles full signed int8 range without intermediate saturation");

 putHalf(block.data(),0x3c00); // d = 1
 putHalf(block.data()+2,0x3c00); // dmin = 1
 // Exercise both low six-bit scales and packed high scale/minimum bits.
 block[4]=0x81;for(unsigned i=1;i<4;++i)block[4+i]=1;
 block[8]=0x40;for(unsigned i=5;i<8;++i)block[4+i]=0;
 for(unsigned i=8;i<12;++i)block[4+i]=1;
 for(unsigned i=0;i<128;++i)block[16+i]=0x21; // low nibble 1, high nibble 2
 check(q4kByteCount(256)==144,"Q4_K block byte count");
 check(std::fabs(q4kValue(block.data(),0)-1.0f)<1e-6f,"Q4_K low nibble");
 check(std::fabs(q4kValue(block.data(),32)-2.0f)<1e-6f,"Q4_K high nibble");
 check(std::fabs(q4kValue(block.data(),128)-17.0f)<1e-6f,"Q4_K high scale and minimum bits");
 check(std::fabs(q4kValue(block.data(),255)-2.0f)<1e-6f,"Q4_K final group");
 std::vector<float> x(256,1.0f);
 check(std::fabs(q4kDot(block.data(),x.data(),x.size())-896.0f)<1e-4f,"Q4_K dot product");
 bool rejected=false;try{(void)q4kByteCount(255);}catch(const std::invalid_argument&){rejected=true;}
 check(rejected,"Q4_K rejects incomplete block");
 const size_t hugeValues=SIZE_MAX-255U;
 check(q4kByteCount(hugeValues)==(hugeValues/256U)*Q4K_BLOCK_BYTES,
       "Q4_K large byte count remains representable");

 std::vector<uint8_t> q6(Q6K_BLOCK_BYTES,0);
 for(unsigned i=0;i<128;++i)q6[i]=0x11; // low nibbles for q1/q3 and q2/q4
 for(unsigned i=128;i<192;++i)q6[i]=0xaa; // upper two bits = 2: q = 33 - 32 = 1
 for(unsigned i=192;i<208;++i)q6[i]=uint8_t(i-191); // distinct signed scale per 16-value subgroup
 putHalf(q6.data()+208,0x3c00); // super-block d = 1
 check(q6kByteCount(256)==210,"Q6_K block byte count");
 const std::vector<std::pair<size_t,float>> q6Expected={
  {0,1},{31,2},{32,3},{63,4},{64,5},{95,6},{96,7},{127,8},{128,9},{255,16}
 };
 for(const auto& item:q6Expected)
  check(std::fabs(q6kValue(q6.data(),item.first)-item.second)<1e-6f,"Q6_K packed values and 16-value scales");
 check(std::fabs(q6kDot(q6.data(),x.data(),x.size())-2176.0f)<1e-4f,"Q6_K dot product with subgroup scales");
 bool q6Rejected=false;try{(void)q6kByteCount(255);}catch(const std::invalid_argument&){q6Rejected=true;}
 check(q6Rejected,"Q6_K rejects incomplete block");
 check(q6kByteCount(hugeValues)==(hugeValues/256U)*Q6K_BLOCK_BYTES,
       "Q6_K large byte count remains representable");

 // Quantize a mixed-sign activation vector once and compare integer-dot paths
 // with the scalar dequantize-then-dot references.
 std::vector<float> activations(256);
 for(size_t i=0;i<activations.size();++i)
  activations[i]=std::sin(float(i)*0.071f)*1.7f+std::cos(float(i)*0.019f)*0.3f;
 std::vector<int8_t> q8;std::vector<float> q8Scales;std::vector<int16_t> q8Sums;
 quantizeQ8K(activations.data(),activations.size(),q8,q8Scales,q8Sums);
 check(q8Sums.size()==16,"Q8_K precomputes 16-value activation sums");
 for(size_t group=0;group<16;++group) {
  int32_t expectedSum=0;
  for(size_t i=0;i<16;++i)expectedSum+=q8[group*16U+i];
  check(q8Sums[group]==expectedSum,"Q8_K 16-value activation sum accuracy");
 }
 const float q4Reference=q4kDot(block.data(),activations.data(),activations.size());
 const float q4Integer=q4kDotQ8K(block.data(),q8.data(),q8Scales.data(),q8Sums.data(),activations.size());
 check(std::fabs(q4Integer-q4Reference)<0.025f*std::fabs(q4Reference)+0.01f,"Q4_K Q8_K integer dot accuracy");
 const float q6Reference=q6kDot(q6.data(),activations.data(),activations.size());
 const float q6Integer=q6kDotQ8K(q6.data(),q8.data(),q8Scales.data(),q8Sums.data(),activations.size());
 check(std::fabs(q6Integer-q6Reference)<0.025f*std::fabs(q6Reference)+0.01f,"Q6_K Q8_K integer dot accuracy");

 // Six 256-value blocks exercise the common 1536-column hidden-state shape.
 std::vector<uint8_t> q4Multi(6*Q4K_BLOCK_BYTES),q6Multi(6*Q6K_BLOCK_BYTES);
 for(size_t blockIndex=0;blockIndex<6;++blockIndex) {
  std::memcpy(q4Multi.data()+blockIndex*Q4K_BLOCK_BYTES,block.data(),Q4K_BLOCK_BYTES);
  std::memcpy(q6Multi.data()+blockIndex*Q6K_BLOCK_BYTES,q6.data(),Q6K_BLOCK_BYTES);
 }
 std::vector<float> multiInput(1536);
 for(size_t i=0;i<multiInput.size();++i)
  multiInput[i]=std::sin(float(i)*0.037f)*1.3f-std::cos(float(i)*0.013f)*0.6f;
 std::vector<int8_t> multiQ8;std::vector<float> multiScales;std::vector<int16_t> multiSums;
 quantizeQ8K(multiInput.data(),multiInput.size(),multiQ8,multiScales,multiSums);
 check(q4kByteCount(multiInput.size())==6*Q4K_BLOCK_BYTES,"Q4_K six-block row size");
 check(q6kByteCount(multiInput.size())==6*Q6K_BLOCK_BYTES,"Q6_K six-block row size");
 const float q4MultiRef=q4kDot(q4Multi.data(),multiInput.data(),multiInput.size());
 const float q4MultiQ8=q4kDotQ8K(q4Multi.data(),multiQ8.data(),multiScales.data(),multiSums.data(),multiInput.size());
 const uint8_t* q4Rows[4]={q4Multi.data(),q4Multi.data(),q4Multi.data(),q4Multi.data()};
 float q4RowsOut[4]{};
 q4kDotQ8K4(q4Rows,4,multiQ8.data(),multiScales.data(),multiSums.data(),multiInput.size(),q4RowsOut);
 for(float value:q4RowsOut)
  check(std::fabs(value-q4MultiQ8)<1e-5f,"Q4_K four-row shared-activation projection matches single-row path");
 float q4TailOut[3]{};
 q4kDotQ8K4(q4Rows,3,multiQ8.data(),multiScales.data(),multiSums.data(),multiInput.size(),q4TailOut);
 for(float value:q4TailOut)
  check(std::fabs(value-q4MultiQ8)<1e-5f,"Q4_K partial row group matches single-row path");

 check(std::fabs(q4MultiQ8-q4MultiRef)<0.025f*std::fabs(q4MultiRef)+0.02f,"Q4_K six-block Q8 indexing");
 const float q6MultiRef=q6kDot(q6Multi.data(),multiInput.data(),multiInput.size());
 const float q6MultiQ8=q6kDotQ8K(q6Multi.data(),multiQ8.data(),multiScales.data(),multiSums.data(),multiInput.size());
 check(std::fabs(q6MultiQ8-q6MultiRef)<0.025f*std::fabs(q6MultiRef)+0.02f,"Q6_K six-block Q8 indexing");
 bool nonFiniteRejected=false;activations[4]=std::numeric_limits<float>::quiet_NaN();
 try{quantizeQ8K(activations.data(),activations.size(),q8,q8Scales,q8Sums);}catch(const std::invalid_argument&){nonFiniteRejected=true;}
 check(nonFiniteRejected,"Q8_K rejects non-finite activations");
 // Verify ties-away-from-zero rounding, exact block scale, and all sums.
 std::vector<float> roundingInput(256,0.0f);
 roundingInput[0]=127.0f;roundingInput[1]=0.5f;roundingInput[2]=-0.5f;
 roundingInput[3]=1.5f;roundingInput[4]=-1.5f;
 roundingInput[5]=126.49f;roundingInput[6]=-126.49f;
 quantizeQ8K(roundingInput.data(),roundingInput.size(),q8,q8Scales,q8Sums);
 check(q8Scales[0]==1.0f,"Q8_K exact block scale");
 for(size_t i=0;i<roundingInput.size();++i) {
  const int expected=int(std::round(roundingInput[i]));
  check(q8[i]==expected,"Q8_K exact scalar-compatible rounding");
 }
 for(size_t group=0;group<16;++group) {
  int32_t expected=0;
  for(size_t i=0;i<16;++i)expected+=q8[group*16U+i];
  check(q8Sums[group]==expected,"Q8_K exact correction sums after vector quantization");
 }
 std::cout<<"PASS Q4_K/Q6_K subgroup scales, six-block Q8_K integer dots, dispatch and accuracy\n";return 0;
 }catch(const std::exception& e){std::cerr<<"FAIL Q4_K checks: "<<e.what()<<'\n';return 1;}}
