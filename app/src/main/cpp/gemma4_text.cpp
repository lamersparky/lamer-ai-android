#include "gemma4_text.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace lamer::gemma4 {
namespace {
size_t checkedProduct(uint32_t a,uint32_t b) {
 if(a && size_t(b)>std::numeric_limits<size_t>::max()/size_t(a))
  throw std::invalid_argument("Gemma tensor size overflow");
 return size_t(a)*size_t(b);
}
void validateNorm(const std::vector<float>& x,const std::vector<float>& w,float eps) {
 if(x.empty()||x.size()!=w.size()||!(eps>0.0f)||!std::isfinite(eps))
  throw std::invalid_argument("Invalid Gemma RMSNorm dimensions");
}
}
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
 validateNorm(x,w,eps);
 double sum=0;for(float v:x)sum+=double(v)*v;float inv=1/std::sqrt(float(sum/x.size())+eps);
 y.resize(x.size());for(size_t i=0;i<x.size();++i)y[i]=x[i]*inv*w[i];
}
void qkNorm(std::vector<float>& x,uint32_t heads,uint32_t dim,const std::vector<float>& w,float eps){
 if(!heads||!dim||w.size()!=dim||x.size()!=checkedProduct(heads,dim))throw std::invalid_argument("Invalid Gemma Q/K norm dimensions");
 for(uint32_t h=0;h<heads;++h){size_t b=size_t(h)*dim;double sum=0;for(uint32_t d=0;d<dim;++d)sum+=double(x[b+d])*x[b+d];
  float inv=1/std::sqrt(float(sum/dim)+eps);for(uint32_t d=0;d<dim;++d)x[b+d]*=inv*w[d];}
}
void applyRope(std::vector<float>& x,uint32_t heads,uint32_t dim,uint32_t rotary,uint32_t pos,float theta){
 if(!heads||!dim||rotary>dim||(rotary%2)||x.size()!=checkedProduct(heads,dim)||!(theta>1)||!std::isfinite(theta))throw std::invalid_argument("Invalid Gemma RoPE parameters");
 for(uint32_t h=0;h<heads;++h)for(uint32_t d=0;d<rotary;d+=2){size_t p=size_t(h)*dim+d;
  float a=float(pos)/std::pow(theta,float(d)/dim),c=std::cos(a),s=std::sin(a),u=x[p],v=x[p+1];x[p]=u*c-v*s;x[p+1]=u*s+v*c;}
}
float geluTanh(float x){constexpr float k=.7978845608028654f;return .5f*x*(1+std::tanh(k*(x+.044715f*x*x*x)));}
void geGlu(const std::vector<float>& gate,const std::vector<float>& up,std::vector<float>& out){
 if(gate.empty()||gate.size()!=up.size())throw std::invalid_argument("Invalid Gemma GeGLU dimensions");
 out.resize(gate.size());for(size_t i=0;i<gate.size();++i)out[i]=geluTanh(gate[i])*up[i];
}
void addResidual(std::vector<float>& a,const std::vector<float>& b){if(a.size()!=b.size())throw std::invalid_argument("Invalid residual dimensions");for(size_t i=0;i<a.size();++i)a[i]+=b[i];}
void applySkipScale(std::vector<float>& x,float s){if(!std::isfinite(s))throw std::invalid_argument("Invalid Gemma skip scale");for(float& v:x)v*=s;}
void applyFinalLogitSoftcap(std::vector<float>& x,float cap){if(!(cap>0)||!std::isfinite(cap))throw std::invalid_argument("Invalid logit softcap");for(float& v:x)v=std::tanh(v/cap)*cap;}

void preparePerLayerInputs(
 const std::vector<float>& tokenRows,const std::vector<float>& input,
 const std::vector<float>& modelProjection,const std::vector<float>& projectionNorm,
 uint32_t seq,uint32_t hidden,uint32_t layers,uint32_t ple,std::vector<float>& out) {
 if(!seq||!hidden||!layers||!ple||projectionNorm.size()!=ple)
  throw std::invalid_argument("Invalid Gemma PLE dimensions");
 const size_t packed=checkedProduct(layers,ple);
 if(tokenRows.size()!=0&&tokenRows.size()!=checkedProduct(seq,uint32_t(packed)))
  throw std::invalid_argument("Invalid Gemma token PLE row shape");
 if(input.size()!=checkedProduct(seq,hidden)||
    modelProjection.size()!=checkedProduct(uint32_t(packed),hidden))
  throw std::invalid_argument("Invalid Gemma PLE projection shape");

 out.assign(checkedProduct(seq,uint32_t(packed)),0.0f);
 const float tokenScale=std::sqrt(float(ple));
 const float modelScale=1.0f/std::sqrt(float(hidden));
 const float combineScale=0.7071067811865475f;
 std::vector<float> projected(ple),normalized;
 for(uint32_t t=0;t<seq;++t) {
  for(size_t row=0;row<packed;++row) {
   double sum=0;
   const size_t wbase=row*hidden,ibase=size_t(t)*hidden;
   for(uint32_t k=0;k<hidden;++k)sum+=double(modelProjection[wbase+k])*input[ibase+k];
   projected[row%ple]=float(sum)*modelScale;
   if((row%ple)==ple-1) {
    rmsNorm(projected,projectionNorm,E2BProfile::NormEpsilon,normalized);
    const size_t layerBase=size_t(t)*packed+(row/ple)*ple;
    for(uint32_t d=0;d<ple;++d) {
     const float identity=tokenRows.empty()?0.0f:tokenRows[layerBase+d]*tokenScale;
     out[layerBase+d]=tokenRows.empty()?normalized[d]:(identity+normalized[d])*combineScale;
    }
   }
  }
 }
}

void applyPerLayerResidual(
 std::vector<float>& hidden,const std::vector<float>& ple,
 const std::vector<float>& gateWeights,const std::vector<float>& projectionWeights,
 const std::vector<float>& postNorm,float eps,float skipScale) {
 const size_t h=hidden.size(),p=ple.size();
 if(!h||!p||gateWeights.size()!=p*h||projectionWeights.size()!=h*p||postNorm.size()!=h)
  throw std::invalid_argument("Invalid Gemma per-layer residual tensor shapes");
 std::vector<float> gated(p),projected(h),normalized;
 for(size_t o=0;o<p;++o) {
  double sum=0;for(size_t i=0;i<h;++i)sum+=double(gateWeights[o*h+i])*hidden[i];
  gated[o]=geluTanh(float(sum))*ple[o];
 }
 for(size_t o=0;o<h;++o) {
  double sum=0;for(size_t i=0;i<p;++i)sum+=double(projectionWeights[o*p+i])*gated[i];
  projected[o]=float(sum);
 }
 rmsNorm(projected,postNorm,eps,normalized);
 addResidual(hidden,normalized);
 applySkipScale(hidden,skipScale);
}
}
