/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/abi.h"

#include <vector>

#include <mcl/bit/bit_field.hpp>
#include <mcl/stdint.hpp>
#include <oaknut/oaknut.hpp>

namespace Dynarmic::Backend::Arm64 {

using namespace oaknut::util;

static constexpr size_t gpr_size = 8;
static constexpr size_t fpr_size = 16;

struct FrameInfo {
    std::vector<int> gprs;
    std::vector<int> fprs;
    size_t frame_size;
    size_t gprs_size;
    size_t fprs_size;
};

static std::vector<int> ListToIndexes(u32 list) {
    std::vector<int> indexes;
    for (int i = 0; i < 32; i++) {
        if (mcl::bit::get_bit(i, list)) {
            indexes.push_back(i);
        }
    }
    return indexes;
}

static FrameInfo CalculateFrameInfo(RegisterList rl, size_t frame_size) {
    const auto gprs = ListToIndexes(static_cast<u32>(rl));
    const auto fprs = ListToIndexes(static_cast<u32>(rl >> 32));

    const size_t num_gprs = gprs.size();
    const size_t num_fprs = fprs.size();

    const size_t gprs_size = (num_gprs + 1) / 2 * 16;
    const size_t fprs_size = num_fprs * 16;

    return {
        gprs,
        fprs,
        frame_size,
        gprs_size,
        fprs_size,
    };
}

#define DO_IT(TYPE, REG_TYPE, PAIR_OP, SINGLE_OP, OFFSET)                                                                                       \
    if (frame_info.TYPE##s.size() > 0) {                                                                                                        \
        for (size_t i = 0; i < frame_info.TYPE##s.size() - 1; i += 2) {                                                                         \
            code.PAIR_OP(oaknut::REG_TYPE{frame_info.TYPE##s[i]}, oaknut::REG_TYPE{frame_info.TYPE##s[i + 1]}, SP, (OFFSET) + i * TYPE##_size); \
        }                                                                                                                                       \
        if (frame_info.TYPE##s.size() % 2 == 1) {                                                                                               \
            const size_t i = frame_info.TYPE##s.size() - 1;                                                                                     \
            code.SINGLE_OP(oaknut::REG_TYPE{frame_info.TYPE##s[i]}, SP, (OFFSET) + i * TYPE##_size);                                            \
        }                                                                                                                                       \
    }

void ABI_PushRegisters(oaknut::CodeGenerator& code, RegisterList rl, size_t frame_size) {
    const FrameInfo frame_info = CalculateFrameInfo(rl, frame_size);

    code.SUB(SP, SP, frame_info.gprs_size + frame_info.fprs_size);

    DO_IT(gpr, XReg, STP, STR, 0)
    DO_IT(fpr, QReg, STP, STR, frame_info.gprs_size)

    code.SUB(SP, SP, frame_info.frame_size);
}

void ABI_PopRegisters(oaknut::CodeGenerator& code, RegisterList rl, size_t frame_size) {
    const FrameInfo frame_info = CalculateFrameInfo(rl, frame_size);

    code.ADD(SP, SP, frame_info.frame_size);

    DO_IT(gpr, XReg, LDP, LDR, 0)
    DO_IT(fpr, QReg, LDP, LDR, frame_info.gprs_size)

    code.ADD(SP, SP, frame_info.gprs_size + frame_info.fprs_size);
}

void EmitDirectBases(oaknut::CodeGenerator& code) {
    for (const DirectBase& base : DIRECT_BASES) {
        code.ADD(oaknut::XReg{base.host}, Xfastmem, base.distance);
    }
}

void EmitStoreGuestRegisters(oaknut::CodeGenerator& code, size_t regs_offset) {
    using namespace oaknut::util;
    size_t i = 0;
    for (; i + 1 < PINNED_GUEST_GPR_COUNT; i += 2) {
        code.STP(oaknut::WReg{PINNED_GUEST_GPR[i]}, oaknut::WReg{PINNED_GUEST_GPR[i + 1]}, Xstate, regs_offset + i * sizeof(u32));
    }
    if (i < PINNED_GUEST_GPR_COUNT) {
        code.STR(oaknut::WReg{PINNED_GUEST_GPR[i]}, Xstate, regs_offset + i * sizeof(u32));
    }
}

void EmitStoreGuestFpRegisters(oaknut::CodeGenerator& code, size_t ext_regs_offset, size_t count) {
    using namespace oaknut::util;
    for (size_t i = 0; i < count; i += 2) {
        code.STP(oaknut::SReg{PinnedGuestFpr(i)}, oaknut::SReg{PinnedGuestFpr(i + 1)}, Xstate, ext_regs_offset + i * sizeof(u32));
    }
}

void EmitLoadGuestFpRegisters(oaknut::CodeGenerator& code, size_t ext_regs_offset, size_t count) {
    using namespace oaknut::util;
    for (size_t i = 0; i < count; i += 2) {
        code.LDP(oaknut::SReg{PinnedGuestFpr(i)}, oaknut::SReg{PinnedGuestFpr(i + 1)}, Xstate, ext_regs_offset + i * sizeof(u32));
    }
}

void EmitLoadGuestRegisters(oaknut::CodeGenerator& code, size_t regs_offset) {
    using namespace oaknut::util;
    // A load into the lower half of a register clears its upper half: code that takes a guest
    // register for a 64-bit value (an address) relies on that
    size_t i = 0;
    for (; i + 1 < PINNED_GUEST_GPR_COUNT; i += 2) {
        code.LDP(oaknut::WReg{PINNED_GUEST_GPR[i]}, oaknut::WReg{PINNED_GUEST_GPR[i + 1]}, Xstate, regs_offset + i * sizeof(u32));
    }
    if (i < PINNED_GUEST_GPR_COUNT) {
        code.LDR(oaknut::WReg{PINNED_GUEST_GPR[i]}, Xstate, regs_offset + i * sizeof(u32));
    }
}

}  // namespace Dynarmic::Backend::Arm64
