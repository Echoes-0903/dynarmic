/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>

#include <mcl/stdint.hpp>

namespace Dynarmic::Backend::Arm64 {

#ifdef _MSC_VER
#    pragma warning(push)
#    pragma warning(disable : 4324)  // Structure was padded due to alignment specifier
#endif

constexpr size_t SpillCount = 64;

struct alignas(16) RSBEntry {
    u64 target;
    u64 code_ptr;
};

constexpr size_t RSBCount = 8;
constexpr u64 RSBIndexMask = (RSBCount - 1) * sizeof(RSBEntry);

struct alignas(16) StackLayout {
    std::array<RSBEntry, RSBCount> rsb;

    std::array<std::array<u64, 2>, SpillCount> spill;

    u32 rsb_ptr;

    s64 cycles_to_run;

    u32 save_host_fpcr;

    bool check_bit;

    /// Where the table of blocks by address is (AddressSpace::fast_dispatch_table), for code
    /// that looks a block up itself
    const void* fast_dispatch_table;

    /// The page table, where its register is used for something else
    const void* page_table;
    /// And where to look for whether to stop, likewise
    const volatile void* halt_reason;
    /// What accesses may do on each page (UserConfig::page_access)
    const void* page_access;
};

#ifdef _MSC_VER
#    pragma warning(pop)
#endif

static_assert(sizeof(StackLayout) % 16 == 0);

}  // namespace Dynarmic::Backend::Arm64
