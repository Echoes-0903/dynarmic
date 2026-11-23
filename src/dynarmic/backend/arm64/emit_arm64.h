/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

#include <mcl/stdint.hpp>
#include <tsl/robin_map.h>

#include "dynarmic/backend/arm64/fastmem.h"
#include "dynarmic/interface/A32/coprocessor.h"
#include "dynarmic/interface/optimization_flags.h"
#include "dynarmic/ir/location_descriptor.h"

namespace oaknut {
struct CodeGenerator;
struct Label;
}  // namespace oaknut

namespace Dynarmic::FP {
class FPCR;
}  // namespace Dynarmic::FP

namespace Dynarmic::IR {
class Block;
class Inst;
enum class Cond;
enum class Opcode;
}  // namespace Dynarmic::IR

namespace Dynarmic::Backend::Arm64 {

struct EmitContext;

using CodePtr = std::byte*;

enum class LinkTarget {
    ReturnToDispatcher,
    ReturnFromRunCode,
    ReadMemory8,
    ReadMemory16,
    ReadMemory32,
    ReadMemory64,
    ReadMemory128,
    WrappedReadMemory8,
    WrappedReadMemory16,
    WrappedReadMemory32,
    WrappedReadMemory64,
    WrappedReadMemory128,
    ExclusiveReadMemory8,
    ExclusiveReadMemory16,
    ExclusiveReadMemory32,
    ExclusiveReadMemory64,
    ExclusiveReadMemory128,
    WriteMemory8,
    WriteMemory16,
    WriteMemory32,
    WriteMemory64,
    WriteMemory128,
    WrappedWriteMemory8,
    WrappedWriteMemory16,
    WrappedWriteMemory32,
    WrappedWriteMemory64,
    WrappedWriteMemory128,
    ExclusiveWriteMemory8,
    ExclusiveWriteMemory16,
    ExclusiveWriteMemory32,
    ExclusiveWriteMemory64,
    ExclusiveWriteMemory128,
    CallSVC,
    ExceptionRaised,
    InstructionSynchronizationBarrierRaised,
    InstructionCacheOperationRaised,
    DataCacheOperationRaised,
    GetCNTPCT,
    AddTicks,
    GetTicksRemaining,
};

/// How many bits choose the slot of the table of blocks that the dispatcher, and with
/// look_up_blocks_in_place the blocks themselves, look in. A game has tens of thousands of
/// blocks and several thousand of them are where returns and computed jumps go: with fewer
/// slots than those, two that share a slot throw each other out at every turn, and each of
/// those is a call out of the generated code with every guest register stored and loaded.
constexpr size_t FastDispatchTableBits = 16;

/// The slot of a location: bits 2 and up of the address, since ARM code only begins at
/// multiples of four, with bit 1 (Thumb code) folded into the top bit of the slot so that it
/// costs ARM code no slots. EmitFastDispatchSlot is the same in generated code.
constexpr size_t FastDispatchSlotOf(u64 location_descriptor) {
    return static_cast<size_t>((location_descriptor ^ (location_descriptor << FastDispatchTableBits)) >> 2) & ((size_t{1} << FastDispatchTableBits) - 1);
}

struct Relocation {
    std::ptrdiff_t code_offset;
    LinkTarget target;
};

enum class BlockRelocationType {
    Branch,
    MoveToScratch1,
};

struct BlockRelocation {
    std::ptrdiff_t code_offset;
    BlockRelocationType type;
};

/// A host pointer loaded into a register by a MOVZ and three MOVKs, see EmitAbsolutePointer.
struct AbsoluteRelocation {
    std::ptrdiff_t code_offset;
    u64 pointer;
};

struct EmittedBlockInfo {
    CodePtr entry_point;
    size_t size;
    std::vector<Relocation> relocations;
    tsl::robin_map<IR::LocationDescriptor, std::vector<BlockRelocation>> block_relocations;
    tsl::robin_map<std::ptrdiff_t, FastmemPatchInfo> fastmem_patch_info;
    std::vector<AbsoluteRelocation> absolute_relocations;
    /// The code holds host addresses that none of the above account for: it only works where
    /// and when it was emitted
    bool position_dependent = false;
    /// One of its memory accesses was made the slow way because it had faulted when it went
    /// straight to memory (see ShouldFastmem). That is for this run: such a block is not put
    /// into the store, or the access would be slow in every run to come because a page was
    /// in the way once. (A run in which reads of many pages faulted that should not have
    /// left Xenoblade Chronicles 3D 8% slower in every run after it, until its stored code
    /// was thrown away.)
    bool demoted_access = false;
};

struct EmitConfig {
    OptimizationFlag optimizations;
    bool HasOptimization(OptimizationFlag f) const { return (f & optimizations) != no_optimizations; }

    bool hook_isb;

    // System registers
    u64 cntfreq_el0;
    u32 ctr_el0;
    u32 dczid_el0;
    const u64* tpidrro_el0;
    u64* tpidr_el0;

    // Memory
    bool check_halt_on_memory_access;

    // Page table
    u64 page_table_pointer;
    size_t page_table_address_space_bits;
    int page_table_pointer_mask_bits;
    bool silently_mirror_page_table;
    bool absolute_offset_page_table;
    u8 detect_misaligned_access_via_page_table;
    bool only_detect_misalignment_via_page_table_on_page_boundary;

    // Fastmem
    std::optional<u64> fastmem_pointer;
    bool recompile_on_fastmem_failure;
    size_t fastmem_address_space_bits;
    bool silently_mirror_fastmem;

    // Timing
    bool wall_clock_cntpct;
    bool enable_cycle_counting;

    // Endianness
    bool always_little_endian;

    // Frontend specific callbacks
    FP::FPCR (*descriptor_to_fpcr)(const IR::LocationDescriptor& descriptor);
    oaknut::Label (*emit_cond)(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Cond cond);
    void (*emit_condition_failed_terminal)(oaknut::CodeGenerator& code, EmitContext& ctx);
    void (*emit_terminal)(oaknut::CodeGenerator& code, EmitContext& ctx);
    void (*emit_check_memory_abort)(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, oaknut::Label& end);

    // State offsets
    size_t state_nzcv_offset;
    size_t state_fpsr_offset;
    size_t state_exclusive_state_offset;

    // A32 specific
    std::array<std::shared_ptr<A32::Coprocessor>, 16> coprocessors{};

    // Debugging
    bool very_verbose_debugging_output;

    // Where the guest's state lives while generated code runs (A32)
    /// r0 to r14 in the host registers of PINNED_GUEST_GPR, see A32::UserConfig
    bool pin_guest_registers = false;
    size_t state_regs_offset = 0;
    /// Results made in the host register of the guest register they are for
    bool write_into_guest_registers = false;
    /// The guest's flags are the host's at every block boundary (with pin_guest_registers)
    bool guest_flags_in_host = false;
    /// The guest's cumulative floating point flags are in the host's FPSR at every block
    /// boundary
    bool guest_fp_status_in_host = false;
    /// See A32::UserConfig::fp_registers_through_general
    bool fp_registers_through_general = false;
    /// See A32::UserConfig::look_up_blocks_in_place
    bool look_up_blocks_in_place = false;
    /// S0 to S15 in the host registers from PINNED_GUEST_FPR_FIRST on, see A32::UserConfig
    bool pin_guest_fp_registers = false;
    size_t state_ext_regs_offset = 0;
};

/// (The block is not taken over: who has it made goes on to ask it where its code came from,
/// which for a block of several stretches is a list that a block moved away no longer holds)
EmittedBlockInfo EmitArm64(oaknut::CodeGenerator& code, IR::Block& block, const EmitConfig& emit_conf, FastmemManager& fastmem_manager);

/// Writes the four instructions that load a host pointer into a register, see AbsoluteRelocation.
void WriteAbsolutePointer(u32* instructions, int reg_index, u64 pointer);

template<IR::Opcode op>
void EmitIR(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst);
void EmitRelocation(oaknut::CodeGenerator& code, EmitContext& ctx, LinkTarget link_target);
void EmitBlockLinkRelocation(oaknut::CodeGenerator& code, EmitContext& ctx, const IR::LocationDescriptor& descriptor, BlockRelocationType type);
oaknut::Label EmitA32Cond(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Cond cond);
oaknut::Label EmitA64Cond(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Cond cond);
void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx);
void EmitA64Terminal(oaknut::CodeGenerator& code, EmitContext& ctx);
void EmitA32ConditionFailedTerminal(oaknut::CodeGenerator& code, EmitContext& ctx);
void EmitA64ConditionFailedTerminal(oaknut::CodeGenerator& code, EmitContext& ctx);
void EmitA32CheckMemoryAbort(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, oaknut::Label& end);
void EmitA64CheckMemoryAbort(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, oaknut::Label& end);

}  // namespace Dynarmic::Backend::Arm64
