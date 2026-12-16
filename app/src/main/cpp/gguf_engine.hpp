#pragma once
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace lamer {

class GgufEngine {
public:
    using TokenCallback = std::function<bool(const std::string &)>;

    GgufEngine();
    ~GgufEngine();
    GgufEngine(const GgufEngine &) = delete;
    GgufEngine &operator=(const GgufEngine &) = delete;

    bool loadModel(const std::string &path, int contextTokens, std::string &error);
    void unloadModel();
    bool isModelLoaded() const;
    std::string backendStatus() const;
    std::string lastPerformance() const;
    bool generate(const std::vector<std::string> &roles,
                  const std::vector<std::string> &contents,
                  const TokenCallback &callback,
                  std::atomic<bool> &cancelled,
                  std::string &error);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace lamer
