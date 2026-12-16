cmake_minimum_required(VERSION 3.22.1)
project(lamerai_android LANGUAGES C CXX)
find_package(Threads REQUIRED)
add_library(lamerai-native SHARED native_engine.cpp lamer_engine.cpp gemma4_text.cpp quant_kernels.cpp)
target_compile_features(lamerai-native PRIVATE cxx_std_17)
target_compile_options(lamerai-native PRIVATE -O3 -ffp-contract=fast -Wall -Wextra -Wpedantic -Werror -fvisibility=hidden)
target_link_libraries(lamerai-native PRIVATE Threads::Threads)
# The Android inference engine is implemented in this repository as a self-contained native target.