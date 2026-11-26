/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <utility>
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

namespace Direct {
struct KeptRegion;
}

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
    // From code of the direct translator: address in w16, value in w17 or back in w16, and
    // every other register but x30 as it was
    DirectSlowAccess,
    /// Out of directly translated code: the program goes on at the address in W16, or at that and
    /// with its C and V from where they were put aside, or where the register for what is in none
    /// of the guest's says
    DirectExit,
    DirectExitFlagsAside,
    DirectExitToTarget,
    /// A word of data: the upper half of a host address of the guest's address space
    AddressHalf,
    /// The guest's floating point mode has changed: the table of code by guest address for the
    /// new one
    RefreshEntryTable,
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
    /// A branch to the target, or as long as there is no code for it to another place of the
    /// same code (else_offset)
    BranchElse,
    /// The same as a call, which the host's processor takes note of
    CallElse,
};

struct BlockRelocation {
    s32 code_offset;
    BlockRelocationType type;
    s32 else_offset = 0;
};

/// The places in a piece of code that go to other blocks, by where they go. There is one of these
/// for every piece of code: a list, as there are few places in each.
class BlockLinks {
public:
    using Link = std::pair<IR::LocationDescriptor, BlockRelocation>;

    void Add(IR::LocationDescriptor target, BlockRelocation relocation) {
        links.emplace_back(target, relocation);
    }
    /// All of them added: from here on they are in the order of where they go
    void Finish() {
        std::stable_sort(links.begin(), links.end(), [](const Link& a, const Link& b) { return a.first < b.first; });
        links.shrink_to_fit();
    }
    /// function(target, first, last) for each target, with the links to it
    template<typename Function>
    void ForEachTarget(Function&& function) const {
        for (size_t i = 0; i < links.size();) {
            size_t j = i + 1;
            while (j < links.size() && links[j].first == links[i].first) {
                j++;
            }
            function(links[i].first, links.data() + i, links.data() + j);
            i = j;
        }
    }
    std::pair<const Link*, const Link*> To(IR::LocationDescriptor target) const {
        const auto [first, last] = std::equal_range(links.begin(), links.end(), Link{target, {}}, [](const Link& a, const Link& b) { return a.first < b.first; });
        return {links.data() + (first - links.begin()), links.data() + (last - links.begin())};
    }
    size_t CountTargets() const {
        size_t count = 0;
        ForEachTarget([&](IR::LocationDescriptor, const Link*, const Link*) { count++; });
        return count;
    }
    size_t Size() const { return links.size(); }
    void Clear() { links.clear(); }

private:
    std::vector<Link> links;
};

/// A host pointer loaded into a register by a MOVZ and three MOVKs, see EmitAbsolutePointer.
struct AbsoluteRelocation {
    std::ptrdiff_t code_offset;
    u64 pointer;
};

struct EmittedBlockInfo {
    CodePtr entry_point;
    size_t size;
    /// Of a direct region: the part of it that is somewhere else, and where in it that begins
    CodePtr cold = nullptr;
    size_t cold_size = 0;
    u32 cold_start = 0xFFFFFFFF;
    /// Where something of it is
    CodePtr At(std::ptrdiff_t offset) const { return offset < static_cast<std::ptrdiff_t>(cold_start) ? entry_point + offset : cold + (offset - static_cast<std::ptrdiff_t>(cold_start)); }
    bool Holds(CodePtr ptr) const { return (ptr >= entry_point && ptr < entry_point + size) || (cold != nullptr && ptr >= cold && ptr < cold + cold_size); }
    std::vector<Relocation> relocations;
    BlockLinks block_relocations;
    /// Of a direct region: what it is, which is kept as long as this is, with its links, where it is
    /// entered and where the code of each guest instruction begins (offset, address)
    std::shared_ptr<const BlockLinks> region_links;
    const Direct::KeptRegion* region = nullptr;
    std::span<const std::pair<IR::LocationDescriptor, s32>> entries;
    std::span<const std::pair<u32, u32>> instruction_offsets;
    const BlockLinks& Links() const { return region_links ? *region_links : block_relocations; }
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
    /// Made by the direct translator (A32): an access that faults is carried out by looking at
    /// the instruction it is made with, see A32AddressSpace::SlowAccess
    bool direct = false;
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
    /// S0 to S15 or more in the host registers of PinnedGuestFpr, see A32::UserConfig
    bool pin_guest_fp_registers = false;
    size_t state_ext_regs_offset = 0;
    /// The upper halves of the guest's registers are anything at a block boundary, and that of
    /// the stack pointer is the one of the guest's address space in the host's (A32, where the
    /// direct translator is in use, see Direct::Translator)
    bool tagged_registers = false;
    /// How many S registers are in host registers, with pin_guest_fp_registers
    size_t pinned_guest_fp_count = 0;
    /// The register the page table's address is kept in is used for something else, and it is
    /// on the stack instead (StackLayout::page_table): where the direct translator is in use,
    /// which has the table of code by guest address there
    bool page_table_on_stack = false;
    /// The registers of DIRECT_BASES hold what they are for at every block boundary
    bool direct_bases = false;
};

/// (The block is not taken over: who has it made goes on to ask it where its code came from
/// and which words of guest memory it holds as constants)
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
