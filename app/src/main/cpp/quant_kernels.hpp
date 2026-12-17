#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace lamer::quant {
// GGML-compatible Q4_K super-blocks: 256 values in 144 bytes.
// Each 32-value group has a 6-bit scale and 6-bit minimum.
constexpr size_t Q4K_BLOCK_VALUES=256;
constexpr size_t Q4K_BLOCK_BYTES=144;
constexpr size_t Q6K_BLOCK_BYTES=210;
size_t q4kByteCount(size_t valueCount);
float q4kValue(const uint8_t* blocks,size_t index);
float q4kDot(const uint8_t* blocks,const float* vector,size_t valueCount);
size_t q6kByteCount(size_t valueCount);
float q6kValue(const uint8_t* blocks,size_t index);
float q6kDot(const uint8_t* blocks,const float* vector,size_t valueCount);
void quantizeQ8K(const float* input,size_t valueCount,
                  std::vector<int8_t>& quantized,
                  std::vector<float>& blockScales,
                  std::vector<int16_t>& groupSums);
float q4kDotQ8K(const uint8_t* weights,const int8_t* quantized,
                const float* blockScales,const int16_t* groupSums,size_t valueCount);
// Computes up to four adjacent Q4_K matrix rows with one shared Q8_K activation.
void q4kDotQ8K4(const uint8_t* const* rowWeights,size_t rowCount,
                 const int8_t* quantized,const float* blockScales,
                 const int16_t* groupSums,size_t valueCount,float* output);
float q6kDotQ8K(const uint8_t* weights,const int8_t* quantized,
                const float* blockScales,const int16_t* groupSums,size_t valueCount);
}
