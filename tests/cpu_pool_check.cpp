#include "../app/src/main/cpp/cpu_pool.hpp"
#include <atomic>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
static void check(bool v,const char* m){if(!v)throw std::runtime_error(m);}
int main(){try{
 lamer::CpuPool pool(3);
 std::vector<unsigned> hits(10000,0);
 for(unsigned pass=0;pass<8;++pass){
  pool.parallelFor(hits.size(),[&](size_t i){++hits[i];});
 }
 for(unsigned v:hits)check(v==8,"parallelFor must visit each row exactly once per pass");
 std::vector<uint64_t> values(4096);
 pool.parallelFor(values.size(),[&](size_t i){values[i]=uint64_t(i)*uint64_t(i+3);});
 uint64_t sum=std::accumulate(values.begin(),values.end(),uint64_t(0));
 uint64_t expected=0;for(uint64_t i=0;i<values.size();++i)expected+=i*(i+3);
 check(sum==expected,"parallelFor result reduction");
 std::cout<<"PASS persistent CPU pool range partitioning and repeated dispatch\n";return 0;
 }catch(const std::exception& e){std::cerr<<"FAIL CPU pool checks: "<<e.what()<<'\n';return 1;}}
