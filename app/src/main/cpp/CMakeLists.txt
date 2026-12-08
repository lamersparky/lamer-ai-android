cmake_minimum_required(VERSION 3.22.1)
project(lamerai_android LANGUAGES C CXX)

add_library(lamerai-native SHARED native_engine.cpp)
target_compile_features(lamerai-native PRIVATE cxx_std_17)
target_compile_options(lamerai-native PRIVATE -Wall -Wextra -Wpedantic -fvisibility=hidden)

# llama.cpp is kept as a separate upstream dependency, not copied into this repository.
# Run scripts/fetch-llama.sh, then configure with -DLAMER_FETCHED_LLAMA=ON.
set(LAMER_LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/llama.cpp" CACHE PATH "llama.cpp source tree")
option(LAMER_FETCHED_LLAMA "Build against the separately fetched llama.cpp checkout" ON)
if(LAMER_FETCHED_LLAMA AND EXISTS "${LAMER_LLAMA_DIR}/CMakeLists.txt")
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
    add_subdirectory("${LAMER_LLAMA_DIR}" llama.cpp EXCLUDE_FROM_ALL)
    target_compile_definitions(lamerai-native PRIVATE LAMER_HAS_LLAMA_CPP=1)
    target_link_libraries(lamerai-native PRIVATE llama)
else()
    message(STATUS "LAMER-AI: llama.cpp not fetched; native inference reports unavailable")
endif()
