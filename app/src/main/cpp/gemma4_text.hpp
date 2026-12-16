#pragma once
#include <cstdint>
#include <vector>

namespace lamer::gemma4 {
enum class AttentionKind { Sliding, Global };
struct LayerProfile {
 uint32_t index;
 AttentionKind attention;
 uint32_t headDim, rotaryDim, ffnDim, kvProducer;
 bool sharesKv;
};
struct E2BProfile {
 static constexpr uint32_t Vocab=262144, Hidden=1536, Layers=35, QueryHeads=8, KvHeads=1;
 static constexpr uint32_t LocalHeadDim=256, GlobalHeadDim=512, LocalRotaryDim=256, GlobalRotaryDim=128;
 static constexpr uint32_t LocalWindow=512, MaxContext=131072, PerLayerDim=256, SharedLayers=20;
 static constexpr uint32_t FirstSharedLayer=Layers-SharedLayers, BaseFfnDim=6144, SharedFfnDim=12288;
 static constexpr float NormEpsilon=1.0e-6f, LocalRopeTheta=10000.0f, GlobalRopeTheta=1000000.0f, FinalLogitSoftcap=30.0f;
 static LayerProfile layer(uint32_t index);
 static uint32_t attentionBegin(uint32_t layerIndex,uint32_t position);
 static bool validate(std::vector<uint32_t>* localLayers=nullptr);
};

void rmsNorm(const std::vector<float>&,const std::vector<float>&,float,std::vector<float>&);
void qkNorm(std::vector<float>&,uint32_t,uint32_t,const std::vector<float>&,float);
void applyRope(std::vector<float>&,uint32_t,uint32_t,uint32_t,uint32_t,float);
float geluTanh(float);
void geGlu(const std::vector<float>&,const std::vector<float>&,std::vector<float>&);
void addResidual(std::vector<float>&,const std::vector<float>&);
void applySkipScale(std::vector<float>&,float);
void applyFinalLogitSoftcap(std::vector<float>&,float);

// Prepare packed [sequence, layer, PLE-dimension] inputs from already-gathered
// token PLE rows and the model's input embeddings. An empty tokenIdentityRows
// selects the context-only path used when token IDs are unavailable.
void preparePerLayerInputs(
 const std::vector<float>& tokenIdentityRows,
 const std::vector<float>& inputEmbeddings,
 const std::vector<float>& modelProjectionWeights,
 const std::vector<float>& projectionNormWeights,
 uint32_t sequenceLength,uint32_t hiddenSize,uint32_t layers,uint32_t pleDim,
 std::vector<float>& output);

// Apply one decoder layer's PLE branch after its attention and FFN residuals.
// gateWeights is [PLE, hidden], projectionWeights is [hidden, PLE].
void applyPerLayerResidual(
 std::vector<float>& hidden,
 const std::vector<float>& perLayerInput,
 const std::vector<float>& gateWeights,
 const std::vector<float>& projectionWeights,
 const std::vector<float>& postNormWeights,
 float normEpsilon,float skipScale);
}
