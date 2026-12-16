#include "../app/src/main/cpp/gemma4_text.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace lamer::gemma4;
static void check(bool x,const char* m){if(!x)throw std::runtime_error(m);}
static bool near(float a,float b,float e=1e-4f){return std::fabs(a-b)<e;}
static void rejects(void(*fn)(),const char* m){bool did=false;try{fn();}catch(const std::invalid_argument&){did=true;}check(did,m);}
int main(){try{
 std::vector<uint32_t> local;check(E2BProfile::validate(&local),"profile validation");
 check(local.size()==28,"sliding layer count");check(E2BProfile::layer(4).attention==AttentionKind::Global,"layer 4 global");
 check(E2BProfile::layer(34).attention==AttentionKind::Global,"last layer global");
 check(E2BProfile::layer(15).kvProducer==13,"shared local KV producer");
 check(E2BProfile::layer(15).ffnDim==12288,"shared-layer double-width MLP");
 check(E2BProfile::layer(14).ffnDim==6144,"base MLP width");
 check(E2BProfile::layer(34).rotaryDim==128,"global partial RoPE");
 check(E2BProfile::attentionBegin(0,700)==189,"512-token local window");
 check(E2BProfile::attentionBegin(4,700)==0,"global attention window");
 const float rms=std::sqrt(12.5f+1.0e-6f);std::vector<float> y;rmsNorm({3,4},{1,1},1e-6f,y);check(near(y[0],3.0f/rms)&&near(y[1],4.0f/rms),"RMSNorm");
 std::vector<float> q={3,4};qkNorm(q,1,2,{1,1},1e-6f);check(near(q[0],3.0f/rms)&&near(q[1],4.0f/rms),"QK norm");
 std::vector<float> r={1,0,7,9};applyRope(r,1,4,2,1,10000);check(near(r[0],std::cos(1.f))&&near(r[1],std::sin(1.f))&&r[2]==7&&r[3]==9,"partial RoPE");
 std::vector<float> g;geGlu({0,1},{2,3},g);check(near(g[0],0)&&g[1]>2.5f,"GeGLU");
 std::vector<float> residual={1,2};addResidual(residual,{3,4});applySkipScale(residual,.5f);check(near(residual[0],2)&&near(residual[1],3),"residual and skip scale");
 std::vector<float> logits={30,60};applyFinalLogitSoftcap(logits,30);check(near(logits[0],30*std::tanh(1.f))&&logits[1]<30,"final logit softcap");

 // PLE model-side projection: [sequence, layers, PLE], with the two branches combined.
 const float root2=std::sqrt(2.0f);
 std::vector<float> pleInputs;
 preparePerLayerInputs({1,0,0,1},{1,0},
  {root2,0, 0,0, 0,0, root2,0},{1,1},1,2,2,2,pleInputs);
 check(pleInputs.size()==4&&near(pleInputs[0],2)&&near(pleInputs[1],0)&&
  near(pleInputs[2],0)&&near(pleInputs[3],2),"PLE token/context preparation");

 // PLE layer-side gate -> GELU -> elementwise product -> projection -> norm -> residual -> scale.
 std::vector<float> hidden={1,2};
 applyPerLayerResidual(hidden,{2,0},{1,0,0,1},{1,0,0,1},{1,1},1.0e-6f,.5f);
 check(near(hidden[0],.5f*(1+root2))&&near(hidden[1],1),"PLE decoder residual");

 // Context-only input remains valid for multimodal embeddings without input token IDs.
 std::vector<float> contextOnly;
 preparePerLayerInputs({}, {1,0}, {root2,0,0,0,0,0,root2,0}, {1,1},1,2,2,2,contextOnly);
 check(near(contextOnly[0],root2)&&near(contextOnly[1],0)&&
  near(contextOnly[2],0)&&near(contextOnly[3],root2),"PLE context-only preparation");
 std::cout<<"PASS Gemma 4 E2B profile, hybrid attention, KV sharing, p-RoPE, QK norm, GeGLU, PLE, residuals, final softcap\n";
 return 0;
 }catch(const std::exception& e){std::cerr<<"FAIL Gemma 4 architecture checks: "<<e.what()<<'\n';return 1;}}
