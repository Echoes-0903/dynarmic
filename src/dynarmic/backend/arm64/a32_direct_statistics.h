/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <atomic>
#include <cstdint>

namespace Dynarmic::Backend::Arm64::Direct {

/// What has been translated so far, for a test to show that it was
struct Statistics {
    std::atomic<std::uint64_t> regions{0};
    std::atomic<std::uint64_t> blocks{0};
    std::atomic<std::uint64_t> instructions{0};
    std::atomic<std::uint64_t> host_instructions{0};
    std::atomic<std::uint64_t> slow_accesses{0};
};
inline Statistics statistics;

}  // namespace Dynarmic::Backend::Arm64::Direct
