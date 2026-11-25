/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/run_watchdog.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace Dynarmic::Backend::Arm64 {

struct WatchdogThread {
    static constexpr std::chrono::milliseconds INTERVAL{100};
    static constexpr int TIMES = 3;

    std::mutex mutex;
    std::condition_variable changed;
    std::vector<RunWatchdog*> watched;
    bool stop = false;
    std::thread thread;

    ~WatchdogThread() {
        {
            std::scoped_lock lock{mutex};
            stop = true;
        }
        changed.notify_all();
        if (thread.joinable()) {
            thread.join();
        }
    }

    static WatchdogThread& Get() {
        static WatchdogThread instance;
        return instance;
    }

    void Add(RunWatchdog* watchdog) {
        std::scoped_lock lock{mutex};
        watched.push_back(watchdog);
        if (!thread.joinable()) {
            thread = std::thread{[this] { Work(); }};
        }
        changed.notify_all();
    }

    void Remove(RunWatchdog* watchdog) {
        std::scoped_lock lock{mutex};
        watched.erase(std::remove(watched.begin(), watched.end(), watchdog), watched.end());
    }

    void Work() {
        std::unique_lock lock{mutex};
        while (!stop) {
            if (watched.empty()) {
                changed.wait(lock);
                continue;
            }
            changed.wait_for(lock, INTERVAL);
            for (RunWatchdog* const watchdog : watched) {
                const u32 now = watchdog->runs.load(std::memory_order_relaxed);
                if (now != watchdog->seen || (now & 1) == 0) {
                    watchdog->seen = now;
                    watchdog->times_seen = 0;
                } else if (++watchdog->times_seen >= TIMES) {
                    watchdog->on_stuck();
                }
            }
        }
    }
};

RunWatchdog::RunWatchdog(std::function<void()> on_stuck_)
        : on_stuck(std::move(on_stuck_)) {
    WatchdogThread::Get().Add(this);
}

RunWatchdog::~RunWatchdog() {
    WatchdogThread::Get().Remove(this);
}

}  // namespace Dynarmic::Backend::Arm64
