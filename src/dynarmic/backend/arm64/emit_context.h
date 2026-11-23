/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <functional>
#include <memory>
#include <unordered_set>
#include <vector>

#include <oaknut/oaknut.hpp>

#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/reg_alloc.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/ir/basic_block.h"

namespace Dynarmic::IR {
class Block;
class Inst;
}  // namespace Dynarmic::IR

namespace Dynarmic::Backend::Arm64 {

struct EmitConfig;
class FastmemManager;
class FpsrManager;

using SharedLabel = std::shared_ptr<oaknut::Label>;

inline SharedLabel GenSharedLabel() {
    return std::make_shared<oaknut::Label>();
}

struct EmitContext {
    IR::Block& block;
    RegAlloc& reg_alloc;
    const EmitConfig& conf;
    EmittedBlockInfo& ebi;
    FpsrManager& fpsr;
    FastmemManager& fastmem;

    std::vector<std::function<void()>> deferred_emits;

    /// Where the code jumps to that skips a conditional instruction (A32CondBegin), until
    /// the instruction's end is reached
    std::vector<SharedLabel> skipped_region_ends;

    /// The reads of the guest's floating point registers whose value nothing computes with:
    /// it goes to memory, to a core register or into another such register (A32,
    /// fp_registers_through_general). They are read into a general register.
    std::unordered_set<const IR::Inst*> fp_register_reads_into_general;

    FP::FPCR FPCR(bool fpcr_controlled = true) const {
        const FP::FPCR fpcr = conf.descriptor_to_fpcr(block.Location());
        return fpcr_controlled ? fpcr : fpcr.ASIMDStandardValue();
    }
};

/// Loads a host pointer into a register with a sequence of fixed length, and notes where, so
/// that the pointer can be replaced when the block is used in another place or run.
void EmitAbsolutePointer(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::XReg reg, u64 pointer);

}  // namespace Dynarmic::Backend::Arm64
