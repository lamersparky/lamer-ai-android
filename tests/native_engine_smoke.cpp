#include "../app/src/main/cpp/lamer_engine.hpp"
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
struct T{std::string n;std::vector<uint64_t>d;std::vector<float>v;};
int main(){
 const std::string path="lmer-smoke.lmodel";
 try{
  std::vector<std::string> vocab;for(int i=0;i<256;++i)vocab.emplace_back(1,char(i));
  vocab.push_back("OK");vocab.push_back("<|eos|>");vocab.push_back("<|system|>");vocab.push_back("<|user|>");vocab.push_back("<|assistant|>");
  const uint32_t V=uint32_t(vocab.size());std::vector<T> ts;
  auto add=[&](std::string n,std::vector<uint64_t>d){uint64_t count=1;for(auto x:d)count*=x;ts.push_back({std::move(n),std::move(d),std::vector<float>(size_t(count),0)});};
  add("token_embd.weight",{V,2});add("output.weight",{V,2});add("output_norm.weight",{2});
  add("layers.0.attn_norm.weight",{2});add("layers.0.attn_q.weight",{2,2});add("layers.0.attn_k.weight",{2,2});
  add("layers.0.attn_v.weight",{2,2});add("layers.0.attn_output.weight",{2,2});add("layers.0.ffn_norm.weight",{2});
  add("layers.0.ffn_gate.weight",{2,2});add("layers.0.ffn_up.weight",{2,2});add("layers.0.ffn_down.weight",{2,2});
  add("output.bias",{V});ts.back().v[256]=10.f;
  std::ofstream o(path,std::ios::binary);o.write("LAMERLM1",8);
  w32(o,1);w32(o,V);w32(o,2);w32(o,2);w32(o,1);w32(o,1);w32(o,1);w32(o,4096);
  w32(o,UINT32_MAX);w32(o,257);w32(o,1);wf(o,1e-5f);wf(o,10000.f);w32(o,uint32_t(ts.size()));w32(o,0);
  for(const auto&s:vocab)ws(o,s);
  for(const auto&t:ts){ws(o,t.n);w32(o,0);w32(o,uint32_t(t.d.size()));for(auto d:t.d)w64(o,d);w64(o,t.v.size()*4);for(float x:t.v)wf(o,x);}
  o.close();
  lamer::InferenceEngine engine;std::string error;
  if(!engine.loadModel(path,2048,error)){std::cerr<<"FAIL load: "<<error<<"\n";std::remove(path.c_str());return 1;}
  std::string output;bool ok=engine.generate({"system","user"},{"Test","Hello"},[&](const std::string&s){output+=s;return true;},error);
  const std::string performance=engine.lastPerformance();
  engine.unloadModel();std::remove(path.c_str());
  if(!ok||output!="OK"){std::cerr<<"FAIL generate: "<<(error.empty()?output:error)<<"\n";return 1;}
  if(performance.find("Prefill")==std::string::npos||performance.find("Decode")==std::string::npos||performance.find("CPU threads")==std::string::npos){std::cerr<<"FAIL performance report: "<<performance<<"\n";return 1;}
  if(engine.isModelLoaded()){std::cerr<<"FAIL unload state\n";return 1;}
  std::cout<<"PASS LAMER-LM parser, tokenizer, transformer forward pass, greedy sampler, JNI callback contract, unload\n";return 0;
 }catch(const std::exception&e){std::remove(path.c_str());std::cerr<<"FAIL exception: "<<e.what()<<"\n";return 1;}
}
