#include "gguf_engine.hpp"

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

namespace lamer {
namespace {

std::once_flag g_backendInit;

bool abortIfCancelled(void *data) {
    const auto *cancelled = static_cast<const std::atomic<bool> *>(data);
    return cancelled && cancelled->load(std::memory_order_relaxed);
}

std::string formatConversation(const llama_model *model,
                               const std::vector<std::string> &roles,
                               const std::vector<std::string> &contents,
                               bool &usedTemplate) {
    usedTemplate = false;
    std::vector<llama_chat_message> messages;
    messages.reserve(roles.size());
    size_t sourceBytes = 0;
    for (size_t i = 0; i < roles.size(); ++i) {
        messages.push_back({roles[i].c_str(), contents[i].c_str()});
        if (contents[i].size() > SIZE_MAX - sourceBytes) {
            throw std::runtime_error("Conversation is too large.");
        }
        sourceBytes += contents[i].size();
    }

    const char *chatTemplate = llama_model_chat_template(model, nullptr);
    if (chatTemplate) {
        const size_t desired = sourceBytes > (size_t(INT32_MAX) - 4096U) / 4U
                                   ? size_t(INT32_MAX)
                                   : sourceBytes * 4U + 4096U;
        std::vector<char> buffer(std::max<size_t>(desired, 4096U));
        int32_t written = llama_chat_apply_template(
            chatTemplate, messages.data(), messages.size(), true,
            buffer.data(), int32_t(std::min<size_t>(buffer.size(), INT32_MAX)));
        if (written < 0) {
            const size_t required = size_t(-int64_t(written));
            if (required < size_t(INT32_MAX)) {
                buffer.resize(required + 1U);
                written = llama_chat_apply_template(
                    chatTemplate, messages.data(), messages.size(), true,
                    buffer.data(), int32_t(buffer.size()));
            }
        }
        if (written >= 0 && size_t(written) <= buffer.size()) {
            usedTemplate = true;
            return std::string(buffer.data(), size_t(written));
        }
    }

    std::string prompt;
    prompt.reserve(sourceBytes + roles.size() * 24U + 32U);
    for (size_t i = 0; i < roles.size(); ++i) {
        prompt += roles[i];
        prompt += ":\n";
        prompt += contents[i];
        prompt += "\n";
    }
    prompt += "assistant:\n";
    return prompt;
}

bool tokenizePrompt(const llama_vocab *vocab, const std::string &prompt,
                    bool addSpecial, std::vector<llama_token> &tokens,
                    std::string &error) {
    if (prompt.size() > size_t(INT32_MAX)) {
        error = "Conversation exceeds the tokenizer's input limit.";
        return false;
    }
    const auto length = int32_t(prompt.size());
    int32_t required = llama_tokenize(vocab, prompt.data(), length, nullptr, 0,
                                      addSpecial, true);
    if (required < 0) required = -required;
    if (required <= 0) {
        error = "The GGUF tokenizer produced no prompt tokens.";
        return false;
    }
    tokens.resize(size_t(required));
    int32_t actual = llama_tokenize(vocab, prompt.data(), length, tokens.data(),
                                    int32_t(tokens.size()), addSpecial, true);
    if (actual < 0) {
        const int32_t larger = -actual;
        if (larger <= 0 || larger > INT32_MAX / 2) {
            error = "The GGUF tokenizer returned an invalid token count.";
            return false;
        }
        tokens.resize(size_t(larger));
        actual = llama_tokenize(vocab, prompt.data(), length, tokens.data(),
                                int32_t(tokens.size()), addSpecial, true);
    }
    if (actual <= 0 || size_t(actual) > tokens.size()) {
        error = "Could not tokenize the formatted conversation.";
        return false;
    }
    tokens.resize(size_t(actual));
    return true;
}

bool emitUtf8Prefix(std::string &pending, const GgufEngine::TokenCallback &callback,
                    std::string &error) {
    size_t valid = 0;
    while (valid < pending.size()) {
        const uint8_t lead = uint8_t(pending[valid]);
        size_t width = 0;
        if (lead <= 0x7f) width = 1;
        else if (lead >= 0xc2 && lead <= 0xdf) width = 2;
        else if (lead >= 0xe0 && lead <= 0xef) width = 3;
        else if (lead >= 0xf0 && lead <= 0xf4) width = 4;
        else {
            error = "GGUF tokenizer emitted invalid UTF-8.";
            return false;
        }
        if (valid + width > pending.size()) break;
        for (size_t j = 1; j < width; ++j) {
            if ((uint8_t(pending[valid + j]) & 0xc0U) != 0x80U) {
                error = "GGUF tokenizer emitted invalid UTF-8.";
                return false;
            }
        }
        valid += width;
    }
    if (valid != 0) {
        if (!callback(pending.substr(0, valid))) return false;
        pending.erase(0, valid);
    }
    return true;
}

} // namespace

struct GgufEngine::Impl {
    llama_model *model = nullptr;
    llama_context *context = nullptr;
    llama_sampler *sampler = nullptr;
    llama_batch_ext *batch = nullptr;
    const llama_vocab *vocab = nullptr;
    std::string description;
    std::string performance = "No GGUF generation benchmark recorded.";
    uint32_t contextTokens = 0;
    uint32_t batchTokens = 0;
    int threads = 1;
    double prefillSeconds = 0.0;
    double decodeSeconds = 0.0;
    uint32_t promptCount = 0;
    uint32_t generatedCount = 0;

    ~Impl() {
        if (batch) llama_batch_ext_free(batch);
        if (sampler) llama_sampler_free(sampler);
        if (context) llama_free(context);
        if (model) llama_model_free(model);
    }
};

GgufEngine::GgufEngine() = default;
GgufEngine::~GgufEngine() = default;

void GgufEngine::unloadModel() {
    impl_.reset();
}

bool GgufEngine::loadModel(const std::string &path, int contextTokens, std::string &error) {
    unloadModel();
    if (contextTokens < 2 || contextTokens > 32768) {
        error = "Context must be between 2 and 32,768 tokens.";
        return false;
    }

    std::call_once(g_backendInit, [] { llama_backend_init(); });
    std::unique_ptr<Impl> next(new Impl());

    llama_model_params modelParams = llama_model_default_params();
    modelParams.n_gpu_layers = 0;
    modelParams.check_tensors = true;
    next->model = llama_model_load_from_file(path.c_str(), modelParams);
    if (!next->model) {
        error = "The embedded GGUF runtime could not load this model. Check that the file is a complete, supported GGUF checkpoint and that the device has enough memory.";
        return false;
    }

    next->vocab = llama_model_get_vocab(next->model);
    if (!next->vocab) {
        error = "The GGUF model does not contain a usable tokenizer.";
        return false;
    }

    const unsigned hardwareThreads = std::max(1U, std::thread::hardware_concurrency());
    next->threads = int(std::min(4U, hardwareThreads));
    next->contextTokens = uint32_t(contextTokens);
    llama_context_params contextParams = llama_context_default_params();
    contextParams.n_ctx = next->contextTokens;
    contextParams.n_batch = std::min<uint32_t>(next->contextTokens, 512U);
    contextParams.n_ubatch = std::min<uint32_t>(contextParams.n_batch, 256U);
    contextParams.n_threads = next->threads;
    contextParams.n_threads_batch = next->threads;
    contextParams.no_perf = false;
    next->batchTokens = contextParams.n_batch;

    next->context = llama_init_from_model(next->model, contextParams);
    if (!next->context) {
        error = "The GGUF model loaded, but the selected context could not be allocated. Choose a smaller context or free device memory.";
        return false;
    }

    next->sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (!next->sampler) {
        error = "Could not initialize the GGUF token sampler.";
        return false;
    }
    llama_sampler *greedy = llama_sampler_init_greedy();
    if (!greedy) {
        error = "Could not initialize greedy token selection.";
        return false;
    }
    llama_sampler_chain_add(next->sampler, greedy);

    next->batch = llama_batch_ext_init(next->context);
    if (!next->batch) {
        error = "Could not allocate the GGUF token batch.";
        return false;
    }

    char description[256]{};
    if (llama_model_desc(next->model, description, sizeof(description)) > 0) {
        next->description = description;
    } else {
        next->description = "GGUF model";
    }
    impl_ = std::move(next);
    error.clear();
    return true;
}

bool GgufEngine::isModelLoaded() const {
    return impl_ && impl_->model && impl_->context && impl_->batch && impl_->sampler;
}

std::string GgufEngine::backendStatus() const {
    if (!isModelLoaded()) return "LAMER-AI • Embedded GGUF runtime ready";
    return "GGUF • " + impl_->description + " • CPU";
}

std::string GgufEngine::lastPerformance() const {
    return impl_ ? impl_->performance : "No GGUF generation benchmark recorded.";
}

bool GgufEngine::generate(const std::vector<std::string> &roles,
                          const std::vector<std::string> &contents,
                          const TokenCallback &callback,
                          std::atomic<bool> &cancelled,
                          std::string &error) {
    cancelled.store(false, std::memory_order_relaxed);
    if (!isModelLoaded()) {
        error = "No GGUF model is loaded.";
        return false;
    }
    if (roles.empty() || roles.size() > 25 || roles.size() != contents.size()) {
        error = "Invalid chat history.";
        return false;
    }
    for (const auto &role : roles) {
        if (role != "system" && role != "user" && role != "assistant") {
            error = "Unsupported message role.";
            return false;
        }
    }

    try {
        bool usedTemplate = false;
        const std::string prompt = formatConversation(impl_->model, roles, contents, usedTemplate);
        std::vector<llama_token> tokens;
        if (!tokenizePrompt(impl_->vocab, prompt, !usedTemplate, tokens, error)) return false;
        if (tokens.size() >= impl_->contextTokens) {
            error = "Prompt is larger than the selected context window.";
            return false;
        }

        impl_->promptCount = uint32_t(tokens.size());
        impl_->generatedCount = 0;
        impl_->prefillSeconds = 0.0;
        impl_->decodeSeconds = 0.0;
        llama_sampler_reset(impl_->sampler);
        llama_memory_clear(llama_get_memory(impl_->context), true);
        llama_set_abort_callback(impl_->context, abortIfCancelled, &cancelled);

        const auto prefillStart = std::chrono::steady_clock::now();
        size_t offset = 0;
        while (offset < tokens.size()) {
            if (cancelled.load(std::memory_order_relaxed)) {
                error = "Generation cancelled.";
                return false;
            }
            const size_t count = std::min<size_t>(impl_->batchTokens, tokens.size() - offset);
            llama_batch_ext_clear(impl_->batch);
            for (size_t i = 0; i < count; ++i) {
                const int32_t index = llama_batch_ext_add_token(impl_->batch, 0, tokens[offset + i]);
                if (index < 0) {
                    error = "The GGUF runtime could not add a prompt token to its batch.";
                    return false;
                }
                const llama_pos position = llama_pos(offset + i);
                if (!llama_batch_ext_set_pos(impl_->batch, index, &position) ||
                    !llama_batch_ext_set_output_logits(impl_->batch, index, offset + i + 1 == tokens.size())) {
                    error = "The GGUF runtime rejected prompt token positions.";
                    return false;
                }
            }
            const int32_t result = llama_process(impl_->context, LLAMA_PROCESS_TYPE_DECODE, impl_->batch);
            if (result != 0) {
                error = result == 1
                    ? "The GGUF context has no free KV-cache slots. Reduce context or prompt size."
                    : result == 2 ? "GGUF prompt processing was cancelled."
                    : "GGUF prompt processing failed (code " + std::to_string(result) + ").";
                return false;
            }
            offset += count;
        }
        const auto prefillEnd = std::chrono::steady_clock::now();
        impl_->prefillSeconds = std::chrono::duration<double>(prefillEnd - prefillStart).count();

        const uint32_t generationLimit = std::min<uint32_t>(
            256U, impl_->contextTokens - uint32_t(tokens.size()));
        uint32_t position = uint32_t(tokens.size());
        std::string pending;
        std::vector<char> pieceBuffer(16384);
        const auto decodeStart = std::chrono::steady_clock::now();

        for (uint32_t step = 0; step < generationLimit; ++step) {
            if (cancelled.load(std::memory_order_relaxed)) {
                error = "Generation cancelled.";
                return false;
            }
            const llama_token token = llama_sampler_sample(impl_->sampler, impl_->context, -1);
            if (llama_vocab_is_eog(impl_->vocab, token)) break;

            const int32_t pieceSize = llama_token_to_piece(
                impl_->vocab, token, pieceBuffer.data(), int32_t(pieceBuffer.size()), 0, false);
            if (pieceSize < 0 || size_t(pieceSize) > pieceBuffer.size()) {
                error = "Could not decode a GGUF token into text.";
                return false;
            }
            if (pieceSize > 0) {
                pending.append(pieceBuffer.data(), size_t(pieceSize));
                if (!emitUtf8Prefix(pending, callback, error)) {
                    if (!error.empty()) return false;
                    pending.clear();
                    break;
                }
            }
            ++impl_->generatedCount;
            if (step + 1 >= generationLimit || position >= impl_->contextTokens) break;

            llama_batch_ext_clear(impl_->batch);
            const int32_t index = llama_batch_ext_add_token(impl_->batch, 0, token);
            if (index < 0) {
                error = "The GGUF runtime could not add a generated token to its batch.";
                return false;
            }
            const llama_pos tokenPosition = llama_pos(position);
            if (!llama_batch_ext_set_pos(impl_->batch, index, &tokenPosition) ||
                !llama_batch_ext_set_output_logits(impl_->batch, index, true)) {
                error = "The GGUF runtime rejected a generated token position.";
                return false;
            }
            const int32_t result = llama_process(impl_->context, LLAMA_PROCESS_TYPE_DECODE, impl_->batch);
            if (result != 0) {
                error = result == 2 ? "Generation cancelled."
                    : "GGUF token processing failed (code " + std::to_string(result) + ").";
                return false;
            }
            ++position;
        }

        const auto decodeEnd = std::chrono::steady_clock::now();
        impl_->decodeSeconds = std::chrono::duration<double>(decodeEnd - decodeStart).count();
        if (!pending.empty()) {
            error = "GGUF generation ended inside a UTF-8 character.";
            return false;
        }
        if (cancelled.load(std::memory_order_relaxed)) {
            error = "Generation cancelled.";
            return false;
        }

        const double prefillRate = impl_->prefillSeconds > 0.0
            ? double(impl_->promptCount) / impl_->prefillSeconds : 0.0;
        const double decodeRate = impl_->decodeSeconds > 0.0
            ? double(impl_->generatedCount) / impl_->decodeSeconds : 0.0;
        std::ostringstream stats;
        stats << "GGUF • Prefill " << std::fixed << std::setprecision(1) << prefillRate
              << " tok/s • Decode " << decodeRate << " tok/s • " << impl_->threads << " threads";
        impl_->performance = stats.str();
        error.clear();
        return true;
    } catch (const std::bad_alloc &) {
        error = "Not enough memory to prepare GGUF inference.";
        return false;
    } catch (const std::exception &exception) {
        error = std::string("GGUF inference error: ") + exception.what();
        return false;
    } catch (...) {
        error = "Unknown GGUF inference error.";
        return false;
    }
}

} // namespace lamer
