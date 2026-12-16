#pragma once
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace lamer {
class InferenceEngine {
public:
    using TokenCallback = std::function<bool(const std::string &)>;
    InferenceEngine();
    ~InferenceEngine();
    InferenceEngine(const InferenceEngine &) = delete;
    InferenceEngine &operator=(const InferenceEngine &) = delete;
    bool loadModel(const std::string &, int, std::string &);
    void unloadModel();
    bool isModelLoaded() const;
    std::string backendStatus() const;
    std::string lastPerformance() const;
    void cancel();
    bool generate(const std::vector<std::string> &, const std::vector<std::string> &,
                  const TokenCallback &, std::string &);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::atomic<bool> cancelled_{false};
};
}