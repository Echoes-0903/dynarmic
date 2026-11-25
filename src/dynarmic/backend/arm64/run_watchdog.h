/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <atomic>
#include <functional>
#include <memory>

#include <mcl/stdint.hpp>

namespace Dynarmic::Backend::Arm64 {

/// Code of the direct translator does not look at whether its time is up where it returns and
/// where it calls: a program comes to a place where it does sooner or later, as it cannot go on
/// for ever without a branch backwards or a jump to an address it has made up. Should one manage
/// to all the same, this is what notices: a program that has not come back in this long, which is
/// hundreds of times as long as it is ever given, is made to.
class RunWatchdog {
public:
    /// on_stuck is called on a thread of its own, again and again for as long as it takes
    explicit RunWatchdog(std::function<void()> on_stuck);
    ~RunWatchdog();
    RunWatchdog(const RunWatchdog&) = delete;
    RunWatchdog& operator=(const RunWatchdog&) = delete;

    void Begin() { runs.store(runs.load(std::memory_order_relaxed) + 1, std::memory_order_relaxed); }
    void End() { Begin(); }

private:
    friend struct WatchdogThread;
    /// Odd: the program is running
    std::atomic<u32> runs{0};
    u32 seen = 0;
    int times_seen = 0;
    std::function<void()> on_stuck;
};

}  // namespace Dynarmic::Backend::Arm64
