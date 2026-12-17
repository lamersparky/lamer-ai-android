#pragma once
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace lamer {
class CpuPool {
public:
    explicit CpuPool(unsigned workers) {
        try {
            for (unsigned i=0;i<workers;++i) {
                workers_.emplace_back([this,i] { workerLoop(i); });
            }
        } catch (...) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                stopping_=true;
            }
            wake_.notify_all();
            for (auto &worker:workers_) if (worker.joinable()) worker.join();
            throw;
        }
    }
    ~CpuPool() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_=true;
        }
        wake_.notify_all();
        for (auto &worker:workers_) if (worker.joinable()) worker.join();
    }
    CpuPool(const CpuPool&)=delete;
    CpuPool& operator=(const CpuPool&)=delete;

    void parallelFor(size_t count,const std::function<void(size_t)>& fn) {
        if (count<256 || workers_.empty()) {
            for (size_t i=0;i<count;++i) fn(i);
            return;
        }
        std::unique_lock<std::mutex> lock(mutex_);
        task_=fn;
        itemCount_=count;
        pending_=workers_.size();
        ++generation_;
        const size_t participants=workers_.size()+1;
        const size_t ownEnd=count/participants;
        const auto ownTask=task_;
        lock.unlock();
        wake_.notify_all();
        for (size_t i=0;i<ownEnd;++i) ownTask(i);
        lock.lock();
        complete_.wait(lock,[this] { return pending_==0; });
        task_={};
    }
private:
    void workerLoop(size_t index) {
        uint64_t observed=0;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            wake_.wait(lock,[this,observed] {
                return stopping_ || generation_!=observed;
            });
            if (stopping_) return;
            observed=generation_;
            const size_t participants=workers_.size()+1;
            const size_t begin=itemCount_*(index+1)/participants;
            const size_t end=itemCount_*(index+2)/participants;
            const auto task=task_;
            lock.unlock();
            for (size_t i=begin;i<end;++i) task(i);
            lock.lock();
            if (--pending_==0) complete_.notify_one();
        }
    }
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable wake_,complete_;
    std::function<void(size_t)> task_;
    size_t itemCount_=0,pending_=0;
    uint64_t generation_=0;
    bool stopping_=false;
};
}
