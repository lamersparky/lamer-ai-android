#include "gemma4_text.hpp"
#include <cmath>
#include <stdexcept>
namespace lamer::gemma4 {
LayerProfile E2BProfile::layer(uint32_t i) {
 if(i>=Layers) throw std::out_of_range("Gemma 4 E2B layer index out of range");
 const bool global=((i+1)%5)==0;
 const uint32_t producer=i<FirstSharedLayer?i:(global?14U:13U);
 return {i,global?AttentionKind::Global:AttentionKind::Sliding,
  global?GlobalHeadDim:LocalHeadDim,global?GlobalRotaryDim:LocalRotaryDim,
  i<FirstSharedLayer?BaseFfnDim:SharedFfnDim,producer,i>=FirstSharedLayer};
}
uint32_t E2BProfile::attentionBegin(uint32_t i,uint32_t pos) {
 return layer(i).attention==AttentionKind::Global?0:(pos+1>LocalWindow?pos+1-LocalWindow:0);
}
bool E2BProfile::validate(std::vector<uint32_t>* local) {
 uint32_t g=0,l=0;
 for(uint32_t i=0;i<Layers;++i){auto p=layer(i);if(p.attention==AttentionKind::Global)++g;else ++l;
  if(p.rotaryDim>p.headDim||(p.rotaryDim%2)||(p.sharesKv && p.kvProducer>=FirstSharedLayer))return false;
  if(p.sharesKv&&layer(p.kvProducer).attention!=p.attention)return false;
  if(p.ffnDim!=(p.sharesKv?SharedFfnDim:BaseFfnDim))return false;
 }
 if(g!=7||l!=28||layer(34).attention!=AttentionKind::Global)return false;
 if(local){local->clear();for(uint32_t i=0;i<Layers;++i)if(layer(i).attention==AttentionKind::Sliding)local->push_back(i);}
 return true;
}
void rmsNorm(const std::vector<float>& x,const std::vector<float>& w,float eps,std::vector<float>& y){
 if(x.empty()||x.size()!=w.size()||!(eps>0))throw std::invalid_argument("Invalid Gemma RMSNorm dimensions");
 double sum=0;for(float v:x)sum+=double(v)*v;float inv=1/std::sqrt(float(sum/x.size())+eps);
 y.resize(x.size());for(size_t i=0;i<x.size();++i)y[i]=x[i]*inv*w[i];
}
void qkNorm(std::vector<float>& x,uint32_t heads,uint32_t dim,const std::vector<float>& w,float eps){
 if(!heads||!dim||w.size()!=dim||x.size()!=size_t(heads)*dim)throw std::invalid_argument("Invalid Gemma Q/K norm dimensions");
 for(uint32_t h=0;h<heads;++h){size_t b=size_t(h)*dim;double sum=0;for(uint32_t d=0;d<dim;++d)sum+=double(x[b+d])*x[b+d];
  float inv=1/std::sqrt(float(sum/dim)+eps);for(uint32_t d=0;d<dim;++d)x[b+d]*=inv*w[d];}
}
void applyRope(std::vector<float>& x,uint32_t heads,uint32_t dim,uint32_t rotary,uint32_t pos,float theta){
 if(!heads||!dim||rotary>dim||(rotary%2)||x.size()!=size_t(heads)*dim||!(theta>1))throw std::invalid_argument("Invalid Gemma RoPE parameters");
 for(uint32_t h=0;h<heads;++h)for(uint32_t d=0;d<rotary;d+=2){size_t p=size_t(h)*dim+d;
  float a=float(pos)/std::pow(theta,float(d)/dim),c=std::cos(a),s=std::sin(a),u=x[p],v=x[p+1];x[p]=u*c-v*s;x[p+1]=u*s+v*c;}
}
float geluTanh(float x){constexpr float k=.7978845608028654f;return .5f*x*(1+std::tanh(k*(x+.044715f*x*x*x)));}
void geGlu(const std::vector<float>& gate,const std::vector<float>& up,std::vector<float>& out){
 if(gate.empty()||gate.size()!=up.size())throw std::invalid_argument("Invalid Gemma GeGLU dimensions");
 out.resize(gate.size());for(size_t i=0;i<gate.size();++i)out[i]=geluTanh(gate[i])*up[i];
}
void addResidual(std::vector<float>& a,const std::vector<float>& b){if(a.size()!=b.size())throw std::invalid_argument("Invalid residual dimensions");for(size_t i=0;i<a.size();++i)a[i]+=b[i];}
void applySkipScale(std::vector<float>& x,float s){for(float& v:x)v*=s;}
void applyFinalLogitSoftcap(std::vector<float>& x,float cap){if(!(cap>0))throw std::invalid_argument("Invalid logit softcap");for(float& v:x)v=std::tanh(v/cap)*cap;}
}
