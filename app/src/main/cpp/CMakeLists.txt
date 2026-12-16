cmake_minimum_required(VERSION 3.22.1)
project(lamerai_android LANGUAGES C CXX)
add_library(lamerai-native SHARED native_engine.cpp lamer_engine.cpp)
target_compile_features(lamerai-native PRIVATE cxx_std_17)
target_compile_options(lamerai-native PRIVATE -Wall -Wextra -Wpedantic -Werror -fvisibility=hidden)
# The Android inference engine is implemented in this repository. No llama.cpp, GGML,
# external model server, or third-party inference runtime is linked.