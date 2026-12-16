#include "../app/src/main/cpp/lamer_engine.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static void w32(std::ofstream&o,uint32_t v){for(int i=0;i<4;++i)o.put(char(v>>(8*i)));}
static void w64(std::ofstream&o,uint64_t v){for(int i=0;i<8;++i)o.put(char(v>>(8*i)));}
static void wf(std::ofstream&o,float f){uint32_t v;std::memcpy(&v,&f,4);w32(o,v);}
static void ws(std::ofstream&o,const std::string&s){w32(o,uint32_t(s.size()));o.write(s.data(),std::streamsize(s.size()));}
struct Tensor {
 std::string name;std::vector<uint64_t> dims;uint32_t type=0;
 std::vector<float> f32;std::vector<uint8_t> bytes;
};
static uint64_t elements(const std::vector<uint64_t>& d){uint64_t n=1;for(uint64_t v:d)n*=v;return n;}
int main(){
 const std::string path="lamer-q4k-smoke.lmodel";
 try{
  std::vector<std::string> vocab;for(int i=0;i<256;++i)vocab.emplace_back(1,char(i));
  vocab.push_back("OK");vocab.push_back("<|eos|>");vocab.push_back("<|system|>");vocab.push_back("<|user|>");vocab.push_back("<|assistant|>");
  const uint32_t V=uint32_t(vocab.size()),H=256,F=256;
  std::vector<Tensor> tensors;
  auto addF32=[&](const std::string& name,std::vector<uint64_t> dims){
   Tensor t;t.name=name;t.dims=std::move(dims);t.f32.resize(size_t(elements(t.dims)),0.0f);tensors.push_back(std::move(t));
  };
  auto addF16=[&](const std::string& name,std::vector<uint64_t> dims){
   Tensor t;t.name=name;t.dims=std::move(dims);t.type=1;
   t.bytes.resize(size_t(elements(t.dims))*2U,0);
   for(size_t i=0;i<t.bytes.size();i+=2){t.bytes[i]=0x00;t.bytes[i+1]=0x3c;} // half 1.0
   tensors.push_back(std::move(t));
  };
  auto addQ4K=[&](const std::string& name,std::vector<uint64_t> dims){
   Tensor t;t.name=name;t.dims=std::move(dims);t.type=2;
   const size_t count=size_t(elements(t.dims)/256U);
   t.bytes.resize(count*144U,0);
   for(size_t b=0;b<count;++b){
    uint8_t* block=t.bytes.data()+b*144U;
    block[0]=0x00;block[1]=0x3c; // d = 1.0
    block[2]=0x00;block[3]=0x00; // dmin = 0.0
    for(unsigned i=0;i<4;++i)block[4+i]=1;
    for(unsigned i=8;i<12;++i)block[4+i]=1;
    for(unsigned i=16;i<144;++i)block[i]=0x11; // q = 1 in both nibbles
   }
   tensors.push_back(std::move(t));
  };
  auto addQ6K=[&](const std::string& name,std::vector<uint64_t> dims){
   Tensor t;t.name=name;t.dims=std::move(dims);t.type=3;
   const size_t count=size_t(elements(t.dims)/256U);
   t.bytes.resize(count*210U,0);
   for(size_t b=0;b<count;++b){
    uint8_t* block=t.bytes.data()+b*210U;
    for(unsigned i=0;i<128;++i)block[i]=0x11;
    for(unsigned i=128;i<192;++i)block[i]=0xaa;
    for(unsigned i=192;i<208;++i)block[i]=1;
    block[208]=0x00;block[209]=0x3c;
   }
   tensors.push_back(std::move(t));
  };
  addF32("token_embd.weight",{V,H});addF32("output.weight",{V,H});addF32("output_norm.weight",{H});
  addF32("layers.0.attn_norm.weight",{H});
  addQ4K("layers.0.attn_q.weight",{H,H});
  addQ6K("layers.0.attn_k.weight",{H,H});addF16("layers.0.attn_v.weight",{H,H});
  addF32("layers.0.attn_output.weight",{H,H});addF32("layers.0.ffn_norm.weight",{H});
  addF32("layers.0.ffn_gate.weight",{F,H});addF32("layers.0.ffn_up.weight",{F,H});addF32("layers.0.ffn_down.weight",{H,F});
  addF32("output.bias",{V});tensors.back().f32[256]=10.0f;
  for(auto& t:tensors){
   if(t.name=="token_embd.weight"||t.name=="output_norm.weight"||
      t.name=="layers.0.attn_norm.weight"||t.name=="layers.0.ffn_norm.weight")
    std::fill(t.f32.begin(),t.f32.end(),1.0f);
  }
  std::ofstream o(path,std::ios::binary);o.write("LAMERLM1",8);
  w32(o,1);w32(o,V);w32(o,H);w32(o,F);w32(o,1);w32(o,1);w32(o,1);w32(o,2048);
  w32(o,UINT32_MAX);w32(o,257);w32(o,1);wf(o,1e-5f);wf(o,10000.0f);w32(o,uint32_t(tensors.size()));w32(o,0);
  for(const auto& token:vocab)ws(o,token);
  for(const auto& t:tensors){
   ws(o,t.name);w32(o,t.type);w32(o,uint32_t(t.dims.size()));for(uint64_t d:t.dims)w64(o,d);
   if(t.type==1||t.type==2||t.type==3){w64(o,t.bytes.size());o.write(reinterpret_cast<const char*>(t.bytes.data()),std::streamsize(t.bytes.size()));}
   else {w64(o,t.f32.size()*4U);for(float value:t.f32)wf(o,value);}
  }
  o.close();
  lamer::InferenceEngine engine;std::string error;
  if(!engine.loadModel(path,2048,error)){std::cerr<<"FAIL Q4_K model load: "<<error<<"\n";std::remove(path.c_str());return 1;}
  std::string output;
  const bool ok=engine.generate({"system","user"},{"Test","Quantized path" },
   [&](const std::string& piece){output+=piece;return true;},error);
  engine.unloadModel();std::remove(path.c_str());
  if(!ok||output!="OK"){std::cerr<<"FAIL Q4_K model generation: "<<(error.empty()?output:error)<<"\n";return 1;}
  std::cout<<"PASS LAMER-LM parser, mapped F16/Q4_K/Q6_K tensors, mixed-precision matvec and generation\n";
  return 0;
 }catch(const std::exception& e){std::remove(path.c_str());std::cerr<<"FAIL Q4_K engine smoke: "<<e.what()<<"\n";return 1;}
}
