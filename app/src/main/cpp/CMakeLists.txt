cmake_minimum_required(VERSION 3.22.1)
project(lamerai_android LANGUAGES C CXX)

find_package(Threads REQUIRED)

if(ANDROID)
  # Bundle the GGUF runtime into LAMER-AI. No external llama executable or
  # service is installed on the Android device.
  include(FetchContent)
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
  set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "" FORCE)
  set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
  set(LLAMA_SUBPROCESS OFF CACHE BOOL "" FORCE)
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
  set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
  set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)

  FetchContent_Declare(
    llama_cpp
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG e14727229fb6b5abacc03f2e4d77e02a3f30b861
    GIT_SHALLOW FALSE
    GIT_PROGRESS TRUE
  )
  FetchContent_MakeAvailable(llama_cpp)
endif()

if(ANDROID AND ANDROID_ABI STREQUAL "arm64-v8a")
  set_source_files_properties(quant_dotprod.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod")
elseif(ANDROID AND ANDROID_ABI STREQUAL "x86_64")
  set_source_files_properties(quant_dotprod.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
  set_source_files_properties(float_dotprod.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties(quant_dotprod.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
  set_source_files_properties(float_dotprod.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  # Keep the main library at baseline ARMv8-A; isolate DOTPROD in this file.
  # quant_kernels.cpp checks HWCAP before calling any function from this object.
  set_source_files_properties(quant_dotprod.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod")
endif()

set(LAMER_NATIVE_SOURCES
  native_engine.cpp
  lamer_engine.cpp
  gemma4_text.cpp
  quant_kernels.cpp
  quant_dotprod.cpp
  float_dotprod.cpp
)
if(ANDROID)
  list(APPEND LAMER_NATIVE_SOURCES gguf_engine.cpp)
endif()

add_library(lamerai-native SHARED ${LAMER_NATIVE_SOURCES})
target_compile_features(lamerai-native PRIVATE cxx_std_17)
target_compile_options(lamerai-native PRIVATE -O3 -ffp-contract=fast -Wall -Wextra -Wpedantic -Werror -fvisibility=hidden)
target_link_libraries(lamerai-native PRIVATE Threads::Threads)

if(ANDROID)
  target_link_libraries(lamerai-native PRIVATE llama)
  target_compile_definitions(lamerai-native PRIVATE LAMER_HAS_GGUF_BACKEND=1)
endif()
