#include "../app/src/main/cpp/quant_kernels.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace lamer::quant;

namespace {
constexpr size_t kColumns=1536;
constexpr size_t kRows=1024;
constexpr unsigned kRepeats=24;

void putHalf(uint8_t* p,uint16_t value) {
    std::memcpy(p,&value,sizeof(value));
}

uint32_t nextRandom(uint32_t& state) {
    state^=state<<13U;
    state^=state>>17U;
    state^=state<<5U;
    return state;
}

void buildQ4(std::vector<uint8_t>& weights) {
    const size_t rowBytes=q4kByteCount(kColumns);
    weights.resize(kRows*rowBytes);
    uint32_t random=0x12345678U;
    for(size_t row=0;row<kRows;++row) {
        uint8_t* destination=weights.data()+row*rowBytes;
        for(size_t block=0;block<kColumns/Q4K_BLOCK_VALUES;++block) {
            uint8_t* b=destination+block*Q4K_BLOCK_BYTES;
            putHalf(b,0x3c00U);
            putHalf(b+2,0x0000U);
            std::memset(b+4,0,12);
            for(unsigned i=0;i<4;++i)b[4+i]=1;
            for(unsigned i=8;i<12;++i)b[4+i]=1;
            for(unsigned i=0;i<128;++i)b[16+i]=uint8_t(nextRandom(random));
        }
    }
}

void buildQ6(std::vector<uint8_t>& weights) {
    const size_t rowBytes=q6kByteCount(kColumns);
    weights.resize(kRows*rowBytes);
    uint32_t random=0x87654321U;
    for(size_t row=0;row<kRows;++row) {
        uint8_t* destination=weights.data()+row*rowBytes;
        for(size_t block=0;block<kColumns/Q4K_BLOCK_VALUES;++block) {
            uint8_t* b=destination+block*Q6K_BLOCK_BYTES;
            for(unsigned i=0;i<128;++i)b[i]=uint8_t(nextRandom(random));
            for(unsigned i=128;i<192;++i)b[i]=uint8_t(nextRandom(random));
            std::memset(b+192,1,16);
            putHalf(b+208,0x3c00U);
        }
    }
}

template<class Dot>
void runMatrix(const char* name,const std::vector<uint8_t>& weights,
               size_t rowBytes,const std::vector<int8_t>& q8,
               const std::vector<float>& scales,const std::vector<int16_t>& sums,
               Dot dot) {
    volatile float sink=0.0f;
    for(size_t row=0;row<32;++row)
        sink=sink+dot(weights.data()+row*rowBytes,q8.data(),scales.data(),sums.data(),kColumns);

    const auto begin=std::chrono::steady_clock::now();
    float checksum=0.0f;
    for(unsigned repeat=0;repeat<kRepeats;++repeat) {
        float partial=0.0f;
        for(size_t row=0;row<kRows;++row)
            partial+=dot(weights.data()+row*rowBytes,q8.data(),scales.data(),sums.data(),kColumns);
        checksum+=partial;
    }
    const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    const double rowsPerSecond=double(kRows)*kRepeats/seconds;
    const double gigaOps=rowsPerSecond*double(kColumns)*2.0/1.0e9;
    std::cout<<name<<": "<<std::fixed<<std::setprecision(1)
             <<rowsPerSecond<<" rows/s, "<<gigaOps<<" effective GOP/s, "
             <<std::setprecision(6)<<seconds<<" s, checksum "<<checksum+sink<<"\n";
}
}

int main() {
    try {
        std::vector<float> input(kColumns);
        for(size_t i=0;i<kColumns;++i)
            input[i]=std::sin(float(i)*0.037f)*1.3f-std::cos(float(i)*0.013f)*0.6f;

        std::vector<int8_t> q8;
        std::vector<float> scales;
        std::vector<int16_t> sums;
        const auto quantStart=std::chrono::steady_clock::now();
        constexpr unsigned kQuantRepeats=10000;
        for(unsigned i=0;i<kQuantRepeats;++i)
            quantizeQ8K(input.data(),input.size(),q8,scales,sums);
        const double quantSeconds=std::chrono::duration<double>(
            std::chrono::steady_clock::now()-quantStart).count();
        std::cout<<"Q8_K quantize: "<<std::fixed<<std::setprecision(1)
                 <<(double(kQuantRepeats)/quantSeconds)<<" vectors/s, "
                 <<(quantSeconds*1.0e6/double(kQuantRepeats))<<" us/vector\n";

        std::vector<uint8_t> q4,q6;
        buildQ4(q4);
        buildQ6(q6);
        const size_t q4RowBytes=q4kByteCount(kColumns);
        volatile float q4Sink=0.0f;
        const auto runQ4=[&](bool fourRows) {
            const auto begin=std::chrono::steady_clock::now();
            float checksum=0.0f;
            for(unsigned repeat=0;repeat<kRepeats;++repeat) {
                float partial=0.0f;
                if(fourRows) {
                    for(size_t row=0;row<kRows;row+=4) {
                        const uint8_t* rows[4]={
                            q4.data()+(row+0U)*q4RowBytes,
                            q4.data()+(row+1U)*q4RowBytes,
                            q4.data()+(row+2U)*q4RowBytes,
                            q4.data()+(row+3U)*q4RowBytes
                        };
                        float output[4]{};
                        q4kDotQ8K4(rows,4,q8.data(),scales.data(),sums.data(),kColumns,output);
                        partial+=(output[0]+output[1])+(output[2]+output[3]);
                    }
                } else {
                    for(size_t row=0;row<kRows;++row)
                        partial+=q4kDotQ8K(q4.data()+row*q4RowBytes,q8.data(),
                                           scales.data(),sums.data(),kColumns);
                }
                checksum+=partial;
            }
            const double seconds=std::chrono::duration<double>(
                std::chrono::steady_clock::now()-begin).count();
            const double rowsPerSecond=double(kRows)*kRepeats/seconds;
            const double gigaOps=rowsPerSecond*double(kColumns)*2.0/1.0e9;
            std::cout<<(fourRows?"Q4_K four-row matrix":"Q4_K single-row reference")
                     <<": "<<std::fixed<<std::setprecision(1)<<rowsPerSecond
                     <<" rows/s, "<<gigaOps<<" effective GOP/s, "
                     <<std::setprecision(6)<<seconds<<" s, checksum "<<checksum<<"\\n";
            q4Sink=q4Sink+checksum;
            return seconds;
        };
        const double q4SingleSeconds=runQ4(false);
        const double q4BatchSeconds=runQ4(true);
        std::cout<<"Q4_K four-row speedup: "<<std::fixed<<std::setprecision(2)
                 <<(q4SingleSeconds/q4BatchSeconds)<<"x (microbenchmark only)\\n";
        (void)q4Sink;

        runMatrix("Q6_K matvec",q6,q6kByteCount(kColumns),q8,scales,sums,
                  [](const uint8_t* w,const int8_t* x,const float* d,const int16_t* s,size_t n) {
                      return q6kDotQ8K(w,x,d,s,n);
                  });
        return 0;
    } catch(const std::exception& error) {
        std::cerr<<"Benchmark failed: "<<error.what()<<"\n";
        return 1;
    }
}
