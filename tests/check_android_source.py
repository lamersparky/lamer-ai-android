#!/usr/bin/env python3
"""Static source-contract checks for the Kotlin/JNI LAMER-AI Android app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def read(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")

gradle = read("app/build.gradle.kts")
manifest = read("app/src/main/AndroidManifest.xml")
activity = read("app/src/main/java/com/lamersparky/lamerai/MainActivity.kt")
engine_kt = read("app/src/main/java/com/lamersparky/lamerai/core/NativeEngine.kt")
engine_cpp = read("app/src/main/cpp/native_engine.cpp")
engine_core = read("app/src/main/cpp/lamer_engine.cpp")
gguf_engine = read("app/src/main/cpp/gguf_engine.cpp")
float_kernels = read("app/src/main/cpp/float_dotprod.cpp")
cmake = read("app/src/main/cpp/CMakeLists.txt")
gemma4 = read("app/src/main/cpp/gemma4_text.cpp")
gemma4_header = read("app/src/main/cpp/gemma4_text.hpp")
models = read("app/src/main/java/com/lamersparky/lamerai/models/ModelRepository.kt")
store = read("app/src/main/java/com/lamersparky/lamerai/data/ChatStore.kt")
attachments = read("app/src/main/java/com/lamersparky/lamerai/core/AttachmentReader.kt")

checks = {
    "Android application uses the LAMER-AI package": (
        'applicationId = "com.lamersparky.lamerai"' in gradle
        and 'namespace = "com.lamersparky.lamerai"' in gradle
    ),
    "Android 7.0/API 24 remains the minimum": "minSdk = 24" in gradle,
    "ARM64 is included in native ABI targets": '"arm64-v8a"' in gradle,
    "Debug manifest is exported and disables backups": (
        'android:exported="true"' in manifest
        and 'android:allowBackup="false"' in manifest
    ),
    "Application uses the in-tree C++ JNI inference engine": (
        'System.loadLibrary("lamerai-native")' in engine_kt
        and "Java_com_lamersparky_lamerai_core_NativeEngine_nativeGenerate" in engine_cpp
        and "LAMER Native Engine" in engine_core
    ),
    "Android APK embeds a pinned llama.cpp GGUF runtime": (
        "FetchContent_Declare(" in cmake
        and "GIT_TAG e14727229fb6b5abacc03f2e4d77e02a3f30b861" in cmake
        and "target_link_libraries(lamerai-native PRIVATE llama)" in cmake
        and "gguf_engine.cpp" in cmake
        and "llama_model_load_from_file" in gguf_engine
        and "llama_tokenize" in gguf_engine
        and "llama_process" in gguf_engine
        and "llama_model_chat_template" in gguf_engine
    ),
    "Native engine dispatches GGUF while retaining LAMER-LM v1": (
        "LAMERLM1" in engine_core and "LAMER-LM v1" in engine_core
        and "GgufEngine" in engine_core
        and 'p.compare(p.size()-5,5,".gguf")==0' in engine_core
        and 'std::memcmp(magic,"GGUF",4)==0' in engine_core
        and 'MODEL_EXTENSIONS = setOf("gguf", "lmodel")' in models
    ),
    "GGUF and LAMER models import into private storage": (
        'File(context.filesDir, "models")' in models
        and 'ACTION_OPEN_DOCUMENT' in activity
        and 'IMPORT .GGUF / .LMODEL' in activity
        and 'Intent.EXTRA_ALLOW_MULTIPLE, true' in activity
    ),
    "Mobile context presets stay within the runtime limit": (
        "setOf(2048, 4096, 8192, 16384, 32768)" in models
        and "intArrayOf(2048,4096,8192,16384,32768)" in activity.replace(" ", "")
    ),
    "Chat transcript persists in SQLite": (
        "SQLiteOpenHelper" in store and "CREATE TABLE messages" in store
    ),
    "Text attachments enforce bounded strict UTF-8 input": (
        "MAX_BYTES = 64 * 1024" in attachments
        and "MAX_CHARS = 16_000" in attachments
        and "CodingErrorAction.REPORT" in attachments
    ),
    "Original desktop reference is preserved": (ROOT / "upstream/desktop-0.13/README.md").is_file(),
    "Android CI builds and uploads a debug APK": (
        "gradle :app:assembleDebug" in read(".github/workflows/android-build.yml")
        and "actions/upload-artifact@v4" in read(".github/workflows/android-build.yml")
    ),
    "Model format specification is present": (ROOT / "docs/LMER_MODEL_FORMAT.md").is_file(),
    "Gemma 4 E2B architecture foundation is included": (
        "gemma4_text.cpp" in cmake and "E2BProfile" in gemma4_header
        and "applyRope" in gemma4 and "qkNorm" in gemma4 and "geGlu" in gemma4
    ),
    "Native inference hot path uses cached layer tensors, precomputed RoPE, and ARM64 NEON": (
        "bindTensors()" in engine_core and "makeRopeAngles" in engine_core
        and "vfmaq_f32" in engine_core and "dotF32Weights" in engine_core
    ),
    "RMSNorm uses the optimized vector dot reduction": (
        "const float squareSum=dotF32Weights(" in engine_core
        and "std::sqrt(squareSum/float(x.size())+eps)" in engine_core
    ),
    "Native model weights are read-only memory mapped": (
        "openReadOnly" in engine_core and "MAP_PRIVATE" in engine_core
        and "const uint8_t *mapped" in engine_core
    ),
    "ARM64 F16 weights use vector conversion and matvec": (
        "dotF16Weights" in engine_core and "half4ToFloat" in engine_core
    ),
    "ARM64 attention value accumulation is vectorized": (
        "vfmaq_f32(accum" in engine_core and "values.data()+cp" in engine_core
    ),
    "Generation reports prefill and decode throughput": (
        "nativeLastPerformance" in read("app/src/main/cpp/native_engine.cpp")
        and "nativeLastPerformance" in read("app/src/main/java/com/lamersparky/lamerai/core/NativeEngine.kt")
        and "Prefill " in engine_core and "Decode " in engine_core
    ),
    "CPU matrix-vector work can use persistent row workers": (
        "parallelFor(offsets[count],calculate)" in engine_core
        and "CpuPool" in engine_core
        and (ROOT / "app/src/main/cpp/cpu_pool.hpp").is_file()
    ),
    "x86-64 AVX2 has safe runtime feature dispatch": (
        "__get_cpuid_count(7,0" in read("app/src/main/cpp/quant_kernels.cpp")
        and "lamer_dotprod_i8" in read("app/src/main/cpp/quant_dotprod.cpp")
        and '"-mavx2"' in cmake
    ),
    "x86 CPU feature probes are baseline-ISA safe": (
        'target("default"))) bool lamer_cpu_has_avx2_fma()' in read("app/src/main/cpp/float_dotprod.cpp")
        and 'target("default"))) bool lamer_cpu_has_f16c()' in read("app/src/main/cpp/float_dotprod.cpp")
    ),
    "ARM64 SDOT has safe runtime feature dispatch": (
        "HWCAP_ASIMDDP" in read("app/src/main/cpp/quant_kernels.cpp")
        and "lamer_dotprod_i8" in read("app/src/main/cpp/quant_dotprod.cpp")
        and "-march=armv8.2-a+dotprod" in cmake
    ),
    "x86 F32/F16 matvec has AVX2/FMA/F16C kernels with runtime gating": (
        "lamer_dot_f32_avx2" in engine_core and "lamer_dot_f16_avx2" in engine_core
        and "lamer_cpu_has_avx2_fma" in engine_core
        and "lamer_cpu_has_f16c" in engine_core
        and "detectX86Features" in read("app/src/main/cpp/float_dotprod.cpp")
        and "float_dotprod.cpp" in cmake
        and "tests/float_kernel_check.cpp" in read("tests/run-native-checks.sh")
    ),
    "x86 attention dot and value accumulation use AVX2/FMA": (
        "dotFloat(q.data()" in engine_core
        and "return lamer_dot_f32_avx2(reinterpret_cast<const float*>(a),b,n);" in engine_core
        and "lamer_cpu_has_avx2_fma()" in engine_core
        and "addScaled(att.data()+qb" in engine_core
        and "lamer_axpy_f32_avx2" in read("app/src/main/cpp/float_dotprod.cpp")
        and "AVX2 attention AXPY" in read("tests/float_kernel_check.cpp")
    ),
    "Q4_K and Q6_K matrix paths reuse Q8_K activation scratch and integer dots": (
        "struct Q8Scratch" in engine_core
        and "quantizeQ8K(input.data(),input.size()" in engine_core
        and "q8.prepare(n)" in engine_core
        and "q4kDotQ8K" in engine_core and "q6kDotQ8K" in engine_core
        and "dotI8" in read("app/src/main/cpp/quant_kernels.cpp")
    ),
    "Q4_K and Q6_K unpack directly in AVX2 or ARM SDOT block kernels": (
        "lamer_dot_q4_block" in read("app/src/main/cpp/quant_kernels.cpp")
        and "lamer_dot_q6_block" in read("app/src/main/cpp/quant_kernels.cpp")
        and "lamer_dot_q4_block(packed,activations,dots)" in read("app/src/main/cpp/quant_kernels.cpp")
        and "lamer_dot_q6_block(b,activations,groupSums+block*16U,dots)" in read("app/src/main/cpp/quant_kernels.cpp")
        and "_mm256_maddubs_epi16" in read("app/src/main/cpp/quant_dotprod.cpp")
        and "vdotq_s32" in read("app/src/main/cpp/quant_dotprod.cpp")
        and "tests/quantization_check.cpp" in read("tests/run-native-checks.sh")
    ),
    "Q8_K precomputes 16-value sums for Q4/Q6 corrections": (
        "sums.assign(blocks*16U,0)" in read("app/src/main/cpp/quant_kernels.cpp")
        and "groupSums[block*16U+group*2U" in read("app/src/main/cpp/quant_kernels.cpp")
        and "sums[slot]" in read("app/src/main/cpp/quant_dotprod.cpp")
        and "groupSums+block*16U" in read("app/src/main/cpp/quant_kernels.cpp")
        and "check(q8Sums.size()==16" in read("tests/quantization_check.cpp")
        and "Q8_K 16-value activation sum accuracy" in read("tests/quantization_check.cpp")
    ),
    "Decoder reuses scratch vectors across token steps": (
        "struct Workspace" in engine_core and "workspace.x" in engine_core
        and "workspace.scores" in engine_core and "workspace.q8" in engine_core
    ),
    "Q4_K batches four output rows around one shared Q8_K activation vector": (
        "q4kDotQ8K4" in read("app/src/main/cpp/quant_kernels.hpp")
        and "lamer_dot_q4_block4" in read("app/src/main/cpp/quant_dotprod.cpp")
        and "parallelFor(taskOffsets[count],calculateTask)" in engine_core
        and "vdotq_s32" in read("app/src/main/cpp/quant_dotprod.cpp")
    ),
    "QKV and FFN projection groups share worker-pool dispatches": (
        "void mvBatch(" in engine_core and "mvBatch(qkvWeights,qkvOutputs,3" in engine_core
        and "mvBatch(ffnWeights,ffnOutputs,2" in engine_core
    ),
    "Prompt prefill skips discarded vocabulary logits": (
        "bool produceLogits=true" in engine_core
        and "if(!produceLogits){logits.clear();return true;}" in engine_core
        and "i+1==ids.size()" in engine_core
    ),
    "Q4_K low-bit tensor kernels are built and tested": (
        "quant_kernels.cpp" in cmake and "q4kDot" in engine_core and "q6kDot" in engine_core
        and "tests/quantization_check.cpp" in read("tests/run-native-checks.sh")
        and "tests/q4k_engine_smoke.cpp" in read("tests/run-native-checks.sh")
    ),
    "Quantized matrix microbenchmark is part of CI": (
        "tests/run-quantized-matvec-bench.sh" in read(".github/workflows/android-build.yml")
        and "q4kDotQ8K4" in read("tests/quantized_matvec_bench.cpp")
        and "Q4_K four-row speedup" in read("tests/quantized_matvec_bench.cpp")
    ),
    "Gemma 4 architecture checks are part of CI": "tests/run-gemma4-checks.sh" in read(".github/workflows/android-build.yml"),
}

for label, passed in checks.items():
    print(f'{"PASS" if passed else "FAIL"} {label}')
if not all(checks.values()):
    raise SystemExit(1)
print("All Android source-contract checks passed.")
