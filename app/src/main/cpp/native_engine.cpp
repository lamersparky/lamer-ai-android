#include <jni.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef LAMER_HAS_LLAMA_CPP
#include "llama.h"
#endif

namespace {
std::mutex g_mutex;
std::atomic<bool> g_loaded{false};
std::atomic<bool> g_cancel{false};
#ifdef LAMER_HAS_LLAMA_CPP
llama_model *g_model = nullptr;
llama_context *g_context = nullptr;
bool g_backend_initialized = false;
#endif

#ifdef LAMER_HAS_LLAMA_CPP
std::string jstring_to_utf8(JNIEnv *env, jstring value) {
    if (value == nullptr) return {};
    const jsize length = env->GetStringLength(value);
    const jchar *chars = env->GetStringChars(value, nullptr);
    if (chars == nullptr) return {};
    std::string out;
    out.reserve(static_cast<size_t>(length) * 3);
    for (jsize i = 0; i < length; ++i) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < length && chars[i + 1] >= 0xDC00 && chars[i + 1] <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (chars[++i] - 0xDC00);
        }
        if (cp <= 0x7F) out.push_back(static_cast<char>(cp));
        else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }
    env->ReleaseStringChars(value, chars);
    return out;
}
#endif

jstring utf8_to_jstring(JNIEnv *env, const std::string &value) {
    std::vector<jchar> utf16;
    utf16.reserve(value.size());
    for (size_t i = 0; i < value.size();) {
        const auto c0 = static_cast<uint8_t>(value[i++]);
        uint32_t cp = 0xFFFD;
        if (c0 < 0x80) cp = c0;
        else if ((c0 & 0xE0) == 0xC0 && i < value.size()) {
            cp = ((c0 & 0x1F) << 6) | (static_cast<uint8_t>(value[i++]) & 0x3F);
        } else if ((c0 & 0xF0) == 0xE0 && i + 1 < value.size()) {
            cp = ((c0 & 0x0F) << 12) | ((static_cast<uint8_t>(value[i++]) & 0x3F) << 6);
            cp |= static_cast<uint8_t>(value[i++]) & 0x3F;
        } else if ((c0 & 0xF8) == 0xF0 && i + 2 < value.size()) {
            cp = ((c0 & 0x07) << 18) | ((static_cast<uint8_t>(value[i++]) & 0x3F) << 12);
            cp |= (static_cast<uint8_t>(value[i++]) & 0x3F) << 6;
            cp |= static_cast<uint8_t>(value[i++]) & 0x3F;
        }
        if (cp <= 0xFFFF) utf16.push_back(static_cast<jchar>(cp));
        else {
            cp -= 0x10000;
            utf16.push_back(static_cast<jchar>(0xD800 + (cp >> 10)));
            utf16.push_back(static_cast<jchar>(0xDC00 + (cp & 0x3FF)));
        }
    }
    return env->NewString(utf16.data(), static_cast<jsize>(utf16.size()));
}

jstring make_string(JNIEnv *env, const std::string &value) { return utf8_to_jstring(env, value); }

#ifdef LAMER_HAS_LLAMA_CPP
bool abort_decode(void *) { return g_cancel.load(); }

void release_model_locked() {
    g_cancel.store(true);
    if (g_context != nullptr) { llama_free(g_context); g_context = nullptr; }
    if (g_model != nullptr) { llama_model_free(g_model); g_model = nullptr; }
    g_loaded.store(false);
}

bool emit_piece(JNIEnv *env, jobject listener, jmethodID callback, const std::string &piece) {
    jstring token = utf8_to_jstring(env, piece);
    if (token == nullptr) return false;
    env->CallVoidMethod(listener, callback, token);
    env->DeleteLocalRef(token);
    return !env->ExceptionCheck();
}
#endif
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_lamersparky_lamerai_core_NativeEngine_nativeBackendStatus(JNIEnv *env, jobject) {
#ifdef LAMER_HAS_LLAMA_CPP
    return make_string(env, std::string("llama.cpp ") + llama_version() + " linked (CPU backend)");
#else
    return make_string(env, "Inference engine not installed. Fetch llama.cpp to enable local GGUF inference.");
#endif
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_lamersparky_lamerai_core_NativeEngine_nativeIsModelLoaded(JNIEnv *, jobject) {
    return g_loaded.load() ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_lamersparky_lamerai_core_NativeEngine_nativeLoadModel(JNIEnv *env, jobject,
                                                               jstring model_path, jint context_tokens) {
#ifndef LAMER_HAS_LLAMA_CPP
    (void)model_path; (void)context_tokens;
    return make_string(env, "llama.cpp is not present. Run scripts/fetch-llama.sh and rebuild.");
#else
    std::lock_guard<std::mutex> lock(g_mutex);
    const std::string path = jstring_to_utf8(env, model_path);
    if (path.empty()) return make_string(env, "Model path is empty.");
    if (context_tokens < 2048 || context_tokens > 140282) return make_string(env, "Context size is outside the supported range.");

    release_model_locked();
    if (!g_backend_initialized) { llama_backend_init(); g_backend_initialized = true; }

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0; // Portable CPU baseline for Android 7+.
    g_model = llama_model_load_from_file(path.c_str(), model_params);
    if (g_model == nullptr) return make_string(env, "llama.cpp could not load this GGUF model. Check the file and device memory.");

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = static_cast<uint32_t>(context_tokens);
    context_params.n_batch = std::min<uint32_t>(context_params.n_batch == 0 ? 512 : context_params.n_batch, 512);
    context_params.n_ubatch = std::min<uint32_t>(context_params.n_ubatch == 0 ? 128 : context_params.n_ubatch, 128);
    const unsigned int cores = std::max(1u, std::thread::hardware_concurrency());
    const int threads = static_cast<int>(std::min(4u, cores));
    context_params.n_threads = threads;
    context_params.n_threads_batch = threads;
    context_params.abort_callback = abort_decode;
    g_context = llama_init_from_model(g_model, context_params);
    if (g_context == nullptr) {
        release_model_locked();
        return make_string(env, "Model weights loaded, but the requested context could not be allocated. Try a smaller context preset.");
    }
    g_loaded.store(true);
    return make_string(env, "OK");
#endif
}

extern "C" JNIEXPORT void JNICALL
Java_com_lamersparky_lamerai_core_NativeEngine_nativeUnloadModel(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
#ifdef LAMER_HAS_LLAMA_CPP
    release_model_locked();
#else
    g_loaded.store(false);
#endif
}

extern "C" JNIEXPORT void JNICALL
Java_com_lamersparky_lamerai_core_NativeEngine_nativeCancel(JNIEnv *, jobject) {
    g_cancel.store(true);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_lamersparky_lamerai_core_NativeEngine_nativeGenerate(JNIEnv *env, jobject,
                                                              jobjectArray roles_array,
                                                              jobjectArray contents_array,
                                                              jobject listener) {
#ifndef LAMER_HAS_LLAMA_CPP
    (void)roles_array; (void)contents_array; (void)listener;
    return make_string(env, "Inference engine unavailable. Fetch and link llama.cpp first.");
#else
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_loaded || g_model == nullptr || g_context == nullptr) return make_string(env, "No model is loaded.");
    if (listener == nullptr || roles_array == nullptr || contents_array == nullptr) return make_string(env, "Chat input or token listener is missing.");
    const jsize message_count = env->GetArrayLength(roles_array);
    if (message_count <= 0 || message_count > 25 || env->GetArrayLength(contents_array) != message_count)
        return make_string(env, "Chat history is invalid or too long.");
    std::vector<std::string> roles(static_cast<size_t>(message_count));
    std::vector<std::string> contents(static_cast<size_t>(message_count));
    for (jsize i = 0; i < message_count; ++i) {
        auto role = static_cast<jstring>(env->GetObjectArrayElement(roles_array, i));
        auto content = static_cast<jstring>(env->GetObjectArrayElement(contents_array, i));
        roles[static_cast<size_t>(i)] = jstring_to_utf8(env, role);
        contents[static_cast<size_t>(i)] = jstring_to_utf8(env, content);
        if (role != nullptr) env->DeleteLocalRef(role);
        if (content != nullptr) env->DeleteLocalRef(content);
        if (roles[static_cast<size_t>(i)] != "system" && roles[static_cast<size_t>(i)] != "user" && roles[static_cast<size_t>(i)] != "assistant")
            return make_string(env, "Chat contains an unsupported message role.");
    }

    jclass listener_class = env->GetObjectClass(listener);
    if (listener_class == nullptr) return make_string(env, "Could not access token listener.");
    jmethodID on_token = env->GetMethodID(listener_class, "onToken", "(Ljava/lang/String;)V");
    env->DeleteLocalRef(listener_class);
    if (on_token == nullptr) return make_string(env, "Token listener callback is unavailable.");

    g_cancel.store(false);
    llama_memory_clear(llama_get_memory(g_context), true);
    const char *chat_template = llama_model_chat_template(g_model, nullptr);
    std::vector<llama_chat_message> messages;
    messages.reserve(static_cast<size_t>(message_count));
    size_t total_characters = 0;
    for (jsize i = 0; i < message_count; ++i) {
        messages.push_back({roles[static_cast<size_t>(i)].c_str(), contents[static_cast<size_t>(i)].c_str()});
        total_characters += contents[static_cast<size_t>(i)].size();
    }
    std::string formatted;
    if (chat_template != nullptr) {
        std::vector<char> buffer(std::max<size_t>(4096, total_characters * 4 + 1024));
        int32_t needed = llama_chat_apply_template(chat_template, messages.data(), messages.size(), true, buffer.data(), static_cast<int32_t>(buffer.size()));
        if (needed < 0 || static_cast<size_t>(needed) >= buffer.size()) {
            buffer.resize(static_cast<size_t>(std::max<int32_t>(needed, 0)) + 1);
            needed = llama_chat_apply_template(chat_template, messages.data(), messages.size(), true, buffer.data(), static_cast<int32_t>(buffer.size()));
        }
        if (needed >= 0) formatted.assign(buffer.data(), static_cast<size_t>(needed));
    }
    if (formatted.empty()) {
        for (size_t i = 0; i < messages.size(); ++i) formatted += roles[i] + ": " + contents[i] + "\n";
        formatted += "Assistant:";
    }

    const llama_vocab *vocab = llama_model_get_vocab(g_model);
    std::vector<llama_token> tokens(std::max<size_t>(256, formatted.size() + 16));
    int32_t token_count = llama_tokenize(vocab, formatted.c_str(), static_cast<int32_t>(formatted.size()),
                                         tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    if (token_count < 0) {
        tokens.resize(static_cast<size_t>(-token_count));
        token_count = llama_tokenize(vocab, formatted.c_str(), static_cast<int32_t>(formatted.size()),
                                     tokens.data(), static_cast<int32_t>(tokens.size()), true, true);
    }
    if (token_count <= 0) return make_string(env, "Prompt tokenization failed.");
    tokens.resize(static_cast<size_t>(token_count));
    if (tokens.size() + 1024 >= llama_n_ctx(g_context)) return make_string(env, "Prompt is too large for the selected context window.");

    const uint32_t batch_limit = std::max<uint32_t>(1, llama_n_batch(g_context));
    for (int32_t offset = 0; offset < token_count; offset += static_cast<int32_t>(batch_limit)) {
        llama_batch_ext *batch = llama_batch_ext_init(g_context);
        if (batch == nullptr) return make_string(env, "Could not allocate a prompt batch.");
        const int32_t end = std::min<int32_t>(token_count, offset + static_cast<int32_t>(batch_limit));
        bool batch_ok = true;
        for (int32_t index = offset; index < end; ++index) {
            const int32_t item = llama_batch_ext_add_token(batch, 0, tokens[static_cast<size_t>(index)]);
            const llama_pos position = index;
            if (item < 0 || !llama_batch_ext_set_pos(batch, item, &position) ||
                (index == token_count - 1 && !llama_batch_ext_set_output_logits(batch, item, true))) {
                batch_ok = false; break;
            }
        }
        const int32_t decode_result = batch_ok ? llama_process(g_context, LLAMA_PROCESS_TYPE_DECODE, batch) : -1;
        llama_batch_ext_free(batch);
        if (decode_result != 0) return make_string(env, "The model could not evaluate the prompt.");
    }

    llama_sampler *sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (sampler == nullptr) return make_string(env, "Could not initialize the token sampler.");
    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.90f, 1));
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(0.70f));
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    std::string result;
    char piece_buffer[512];
    constexpr int32_t max_generated_tokens = 1024;
    for (int32_t i = 0; i < max_generated_tokens && !g_cancel.load(); ++i) {
        const llama_token token = llama_sampler_sample(sampler, g_context, -1);
        if (llama_vocab_is_eog(vocab, token)) break;
        int32_t piece_size = llama_token_to_piece(vocab, token, piece_buffer, sizeof(piece_buffer), 0, false);
        std::string piece;
        if (piece_size < 0) {
            std::vector<char> large_piece(static_cast<size_t>(-piece_size));
            piece_size = llama_token_to_piece(vocab, token, large_piece.data(), static_cast<int32_t>(large_piece.size()), 0, false);
            if (piece_size > 0) piece.assign(large_piece.data(), static_cast<size_t>(piece_size));
        } else if (piece_size > 0) {
            piece.assign(piece_buffer, static_cast<size_t>(piece_size));
        }
        if (!piece.empty()) {
            result += piece;
            if (!emit_piece(env, listener, on_token, piece)) break;
        }
        llama_batch_ext *next_batch = llama_batch_ext_init(g_context);
        if (next_batch == nullptr) break;
        const int32_t item = llama_batch_ext_add_token(next_batch, 0, token);
        const llama_pos position = token_count + i;
        const bool batch_ok = item >= 0 && llama_batch_ext_set_pos(next_batch, item, &position) &&
                              llama_batch_ext_set_output_logits(next_batch, item, true);
        const int32_t decode_result = batch_ok ? llama_process(g_context, LLAMA_PROCESS_TYPE_DECODE, next_batch) : -1;
        llama_batch_ext_free(next_batch);
        if (decode_result != 0) break;
    }
    llama_sampler_free(sampler);
    if (env->ExceptionCheck()) return nullptr;
    return make_string(env, result.empty() ? "The model returned no text." : "OK");
#endif
}
