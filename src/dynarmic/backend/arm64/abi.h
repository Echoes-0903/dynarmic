/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <cstddef>
#include <initializer_list>
#include <stdexcept>
#include <type_traits>

#include <mcl/mp/metavalue/lift_value.hpp>
#include <mcl/stdint.hpp>
#include <oaknut/oaknut.hpp>

#include "dynarmic/common/always_false.h"

namespace Dynarmic::Backend::Arm64 {

constexpr oaknut::XReg Xstate{28};
constexpr oaknut::XReg Xhalt{27};
constexpr oaknut::XReg Xticks{26};
constexpr oaknut::XReg Xfastmem{25};
constexpr oaknut::XReg Xpagetable{24};

constexpr oaknut::XReg Xscratch0{16}, Xscratch1{17}, Xscratch2{30};
constexpr oaknut::WReg Wscratch0{16}, Wscratch1{17}, Wscratch2{30};

template<size_t bitsize>
constexpr auto Rscratch0() {
    if constexpr (bitsize == 32) {
        return Wscratch0;
    } else if constexpr (bitsize == 64) {
        return Xscratch0;
    } else {
        static_assert(Common::always_false_v<mcl::mp::lift_value<bitsize>>);
    }
}

template<size_t bitsize>
constexpr auto Rscratch1() {
    if constexpr (bitsize == 32) {
        return Wscratch1;
    } else if constexpr (bitsize == 64) {
        return Xscratch1;
    } else {
        static_assert(Common::always_false_v<mcl::mp::lift_value<bitsize>>);
    }
}

constexpr std::initializer_list<int> GPR_ORDER{19, 20, 21, 22, 23, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8};
constexpr std::initializer_list<int> FPR_ORDER{8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

/// Where the guest's r0 to r14 are when they stay in host registers (A32, pin_guest_registers):
/// in none of the registers that arguments and results of calls travel in, so that neither the
/// dispatcher nor a call out has to move them out of its way. What is left for values that live
/// within a block is GPR_ORDER_PINNED.
constexpr size_t PINNED_GUEST_GPR_COUNT = 15;
constexpr std::array<int, PINNED_GUEST_GPR_COUNT> PINNED_GUEST_GPR{7, 8, 9, 10, 11, 12, 13, 14, 15, 19, 20, 21, 22, 23, 29};
constexpr std::initializer_list<int> GPR_ORDER_PINNED{0, 1, 2, 3, 4, 5, 6};

/// With the guest's flags in the host's (guest_flags_in_host_flags): where they are put, in
/// bits 31 to 28, while code that needs the host's flags for something else runs. Taken from
/// the registers above.
constexpr oaknut::XReg Xguestflags{6};
constexpr oaknut::WReg Wguestflags{6};
constexpr std::initializer_list<int> GPR_ORDER_PINNED_FLAGS{0, 1, 2, 3, 4, 5};

/// Where the guest's S0 to S15 are when its floating point registers stay in the host's (A32,
/// pin_guest_fp_registers): each in a host register of its own, so that a result can be made
/// right in it (an operation on single precision clears the rest of its register). A double
/// register of the guest is two of them. S16 to S31 stay in the state: the games' hot code
/// uses them for one access in twelve. What is left for values within a block is
/// FPR_ORDER_PINNED; V0 to V7 stay what they are without it, registers that emitters use by
/// name and that arguments of calls travel in.
constexpr size_t PINNED_GUEST_FPR_COUNT = 16;
constexpr int PINNED_GUEST_FPR_FIRST = 16;
constexpr std::initializer_list<int> FPR_ORDER_PINNED{8, 9, 10, 11, 12, 13, 14, 15};

/// Where the direct translator is in use, S16 to S23 are pinned as well, in V8 to V15: what is
/// left for values within a block of the recompiler proper is then FPR_ORDER_PINNED_MORE.
constexpr size_t PINNED_GUEST_FPR_COUNT_MORE = 24;
constexpr std::initializer_list<int> FPR_ORDER_PINNED_MORE{3, 4, 5, 6, 7};

/// The host register of a pinned S register of the guest
constexpr int PinnedGuestFpr(size_t s_index) {
    return s_index < PINNED_GUEST_FPR_COUNT ? PINNED_GUEST_FPR_FIRST + static_cast<int>(s_index)
                                            : 8 + static_cast<int>(s_index - PINNED_GUEST_FPR_COUNT);
}

/// The S register of the guest that a host register is for
constexpr size_t GuestOfPinnedFpr(int host) {
    return host >= PINNED_GUEST_FPR_FIRST ? static_cast<size_t>(host - PINNED_GUEST_FPR_FIRST)
                                          : PINNED_GUEST_FPR_COUNT + static_cast<size_t>(host - 8);
}

/// Where the direct translator is in use: host registers that hold the host address of the
/// guest's address space plus a distance, the distances that most accesses are at whose base
/// register is used for nothing else. An access at one of them is one instruction, whatever the
/// register holds in its upper half. They are none of what the recompiler proper keeps
/// anything in from one block to the next.
struct DirectBase {
    int distance;
    int host;
};
constexpr std::array<DirectBase, 5> DIRECT_BASES{{{4, 0}, {8, 1}, {12, 3}, {16, 5}, {20, 6}}};
void EmitDirectBases(oaknut::CodeGenerator& code);

using RegisterList = u64;

constexpr RegisterList ToRegList(oaknut::Reg reg) {
    if (reg.is_vector()) {
        return RegisterList{1} << (reg.index() + 32);
    }

    if (reg.index() == 31) {
        throw std::out_of_range("ZR not allowed in reg list");
    }

    if (reg.index() == -1) {
        return RegisterList{1} << 31;
    }

    return RegisterList{1} << reg.index();
}

constexpr RegisterList ABI_CALLEE_SAVE = 0x0000ff00'7ff80000;
constexpr RegisterList ABI_CALLER_SAVE = 0xffffffff'4000ffff;

void ABI_PushRegisters(oaknut::CodeGenerator& code, RegisterList rl, size_t stack_space);
void ABI_PopRegisters(oaknut::CodeGenerator& code, RegisterList rl, size_t stack_space);

/// The guest's r0 to r14 between their host registers and the state in memory (the array of
/// 32-bit registers at regs_offset from Xstate). Uses no other register and leaves the flags.
void EmitStoreGuestRegisters(oaknut::CodeGenerator& code, size_t regs_offset);
void EmitLoadGuestRegisters(oaknut::CodeGenerator& code, size_t regs_offset);

/// The guest's S0 up to S(count - 1) between their host registers and the state in memory (the
/// array of 32-bit words at ext_regs_offset from Xstate). Uses no other register and leaves the
/// flags.
void EmitStoreGuestFpRegisters(oaknut::CodeGenerator& code, size_t ext_regs_offset, size_t count);
void EmitLoadGuestFpRegisters(oaknut::CodeGenerator& code, size_t ext_regs_offset, size_t count);

}  // namespace Dynarmic::Backend::Arm64
