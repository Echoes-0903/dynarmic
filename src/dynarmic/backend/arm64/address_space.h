/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <vector>

#include <mcl/assert.hpp>
#include <mcl/stdint.hpp>
#include <oaknut/code_block.hpp>
#include <oaknut/oaknut.hpp>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>

#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/entry_table.h"
#include "dynarmic/backend/arm64/fastmem.h"
#include "dynarmic/interface/halt_reason.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::Backend::Arm64 {

class AddressSpace {
public:
    /// low_code: the code is wanted in the host's first 4 GiB, if there is room
    explicit AddressSpace(size_t code_cache_size, bool low_code = false);
    virtual ~AddressSpace();

    virtual IR::Block GenerateIR(IR::LocationDescriptor) const = 0;

    CodePtr Get(IR::LocationDescriptor descriptor);

    // Returns "most likely" LocationDescriptor assocated with the emitted code at that location
    std::optional<IR::LocationDescriptor> ReverseGetLocation(CodePtr host_pc);

    // Returns "most likely" entry_point associated with the emitted code at that location
    CodePtr ReverseGetEntryPoint(CodePtr host_pc);

    CodePtr GetOrEmit(IR::LocationDescriptor descriptor);

    void InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& descriptors);

    void ClearCache();

    void DumpDisassembly() const;

    /// Entry point, size of the host code and location of every block
    std::vector<std::tuple<CodePtr, size_t, IR::LocationDescriptor>> GetBlockLocations() const;
    /// Of the code that starts there, see EmittedBlockInfo
    std::vector<std::pair<u32, u32>> GetInstructionOffsets(CodePtr entry_point) const;

protected:
    virtual EmitConfig GetEmitConfig() = 0;
    virtual void RegisterNewBasicBlock(const IR::Block& block, const EmittedBlockInfo& block_info) = 0;

    /// Called before a block is translated: emits code kept from an earlier translation of it
    /// instead, if there is some that still applies. Returns its entry point, or nullptr.
    virtual CodePtr EmitFromCodeCache(IR::LocationDescriptor) { return nullptr; }

    /// Called with each block that was translated, for keeping its code.
    virtual void StoreInCodeCache(const IR::Block&, const EmittedBlockInfo&) {}

    /// Places code that was emitted earlier, described by block_info but for its entry point,
    /// at the current position, links it and makes it the code of the location.
    CodePtr EmitStoredBlock(IR::LocationDescriptor descriptor, std::span<const std::byte> stored_code, EmittedBlockInfo block_info);

    /// Called before anything else is tried for a location there is no code for. Returns its
    /// entry point, or nullptr.
    virtual CodePtr EmitDirect(IR::LocationDescriptor) { return nullptr; }

    /// Places code with more than one entry (EmittedBlockInfo::entries), links it and makes it the
    /// code of all of them there is no code for yet. One of those is `handle`, which the code is
    /// known by. When one of the entries goes, all go. To be called between BeginPlacing, which
    /// makes sure there is room for some pieces of code, and EndPlacing, before which none of them
    /// may be run: what the processor has to be told of new code it is told once for all of them.
    void BeginPlacing();
    bool HasRoomForMore() { return GetRemainingSize() >= 2 * PLACING_ROOM; }
    /// `cold_start`, `across`: see Direct::Region
    void PlaceRegion(IR::LocationDescriptor handle, std::span<const u32> region_code, std::span<const Relocation> relocations, u32 cold_start, std::span<const u32> across, EmittedBlockInfo block_info);
    void EndPlacing();
    static constexpr size_t PLACING_ROOM = 1024 * 1024;

    /// An access in directly translated code has faulted: where to go on
    virtual FakeCall DirectFault(const EmittedBlockInfo&, u64) {
        ASSERT_FALSE("No direct code here");
    }

    void ProtectCodeMemory() {
#if defined(DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT) || defined(__APPLE__) || defined(__OpenBSD__)
        mem.protect();
#endif
    }

    void UnprotectCodeMemory() {
#if defined(DYNARMIC_ENABLE_NO_EXECUTE_SUPPORT) || defined(__APPLE__) || defined(__OpenBSD__)
        mem.unprotect();
#endif
    }

    size_t GetRemainingSize();
    EmittedBlockInfo Emit(IR::Block ir_block);
    void Link(const EmittedBlockInfo& block);
    void ResolveRelocations(const EmittedBlockInfo& block_info, std::span<const Relocation> relocations);
    void LinkToBlocks(const EmittedBlockInfo& block);
    void LinkBlockLinks(const EmittedBlockInfo& block_info, const CodePtr target_ptr, const BlockLinks::Link* first, const BlockLinks::Link* last);
    void RelinkForDescriptor(IR::LocationDescriptor target_descriptor, CodePtr target_ptr);

    FakeCall FastmemCallback(u64 host_pc);

    const size_t code_cache_size;
    CodeMemory mem;
    oaknut::CodeGenerator code;

    // A IR::LocationDescriptor will have one current CodePtr.
    // However, there can be multiple other CodePtrs which are older, previously invalidated blocks.
    /// Locations are addresses in their low half: multiples of four and close to each other.
    /// Taken as they are for a table whose size is a power of two, three quarters of its
    /// places would be nobody's first choice and the rest crowded.
    struct LocationHash {
        size_t operator()(const IR::LocationDescriptor& descriptor) const noexcept {
            return static_cast<size_t>((descriptor.Value() * 0x9E3779B97F4A7C15ull) >> 24);
        }
    };
    tsl::robin_map<IR::LocationDescriptor, CodePtr, LocationHash> block_entries;

    /// Every piece of code in the order of where it is, which is the order they were made in
    struct PlacedCode {
        CodePtr start;
        IR::LocationDescriptor location;
        const EmittedBlockInfo* info;
    };
    std::vector<PlacedCode> placed_code;
    /// The parts of regions that are put apart, by where they begin
    std::vector<PlacedCode> placed_cold;
    /// Room for such parts, which is taken from the code memory a piece at a time: what refers to
    /// them has to be within reach
    static constexpr size_t COLD_ROOM = 64 * 1024;
    CodePtr cold_next = nullptr, cold_end = nullptr;
    /// Where such parts were put since BeginPlacing
    std::vector<std::pair<CodePtr, CodePtr>> placed_apart;
    CodePtr TakeColdRoom(size_t size, size_t beside);
    /// (Where one of them is stays as it is until all of them go)
    std::deque<EmittedBlockInfo> block_infos;
    const EmittedBlockInfo& NotePlaced(IR::LocationDescriptor location, EmittedBlockInfo&& info);
    /// The last piece that begins there or before
    const PlacedCode* FindPlaced(CodePtr host_pc) const;

    /// The code that goes to a location: one piece for most of them
    struct References {
        const EmittedBlockInfo* first = nullptr;
        std::vector<const EmittedBlockInfo*> more;
    };
    tsl::robin_map<IR::LocationDescriptor, References, LocationHash> block_references;
    /// Between BeginPlacing and EndPlacing: where the new code begins, and what has changed in code
    /// that was there before
    CodePtr placing_from = nullptr;
    std::vector<u32*> changed_words;

    /// Blocks the dispatcher was last asked for, by where they begin: one slot for each value
    /// of the low bits of the address. The dispatcher's code looks here first and only
    /// calls out for the block if the slot holds another one. Guest returns and indirect
    /// branches come through the dispatcher, thousands of times for each frame of a game.
    struct FastDispatchEntry {
        u64 location_descriptor;
        CodePtr code_ptr;
    };
    static constexpr size_t FastDispatchBits = FastDispatchTableBits;
    /// A value no block has
    static constexpr u64 FastDispatchEmpty = ~u64{0};
    std::vector<FastDispatchEntry> fast_dispatch_table;

    static constexpr size_t FastDispatchSlot(u64 location_descriptor) {
        return FastDispatchSlotOf(location_descriptor);
    }
    /// Every slot empty: for when every block goes
    void ClearFastDispatchTable();
    /// The slot of this location empty if it holds it: to be called whenever a block stops
    /// being the code of its location
    void ForgetForFastDispatch(IR::LocationDescriptor descriptor);
    void NoteForFastDispatch(IR::LocationDescriptor descriptor, CodePtr entry_point);
    /// The same for whatever table an architecture has besides
    virtual void ForgetEntry(IR::LocationDescriptor) {}
    virtual void ForgetAllEntries() {}

    ExceptionHandler exception_handler;
    FastmemManager fastmem_manager;

    struct PreludeInfo {
        std::ptrdiff_t end_of_prelude;

        using RunCodeFuncType = HaltReason (*)(CodePtr entry_point, void* jit_state, volatile u32* halt_reason);
        RunCodeFuncType run_code;
        RunCodeFuncType step_code;
        void* return_to_dispatcher;
        void* return_from_run_code;

        void* read_memory_8;
        void* read_memory_16;
        void* read_memory_32;
        void* read_memory_64;
        void* read_memory_128;
        void* wrapped_read_memory_8;
        void* wrapped_read_memory_16;
        void* wrapped_read_memory_32;
        void* wrapped_read_memory_64;
        void* wrapped_read_memory_128;
        void* exclusive_read_memory_8;
        void* exclusive_read_memory_16;
        void* exclusive_read_memory_32;
        void* exclusive_read_memory_64;
        void* exclusive_read_memory_128;
        void* write_memory_8;
        void* write_memory_16;
        void* write_memory_32;
        void* write_memory_64;
        void* write_memory_128;
        void* wrapped_write_memory_8;
        void* wrapped_write_memory_16;
        void* wrapped_write_memory_32;
        void* wrapped_write_memory_64;
        void* wrapped_write_memory_128;
        void* exclusive_write_memory_8;
        void* exclusive_write_memory_16;
        void* exclusive_write_memory_32;
        void* exclusive_write_memory_64;
        void* exclusive_write_memory_128;

        void* direct_soft_access;
        void* direct_exit;
        void* direct_exit_flags_aside;
        void* direct_exit_to_target;
        u32 address_half;
        void* direct_slow_access;
        void* direct_miss;
        void* refresh_entry_table;

        void* call_svc;
        void* exception_raised;
        void* dc_raised;
        void* ic_raised;
        void* isb_raised;

        void* get_cntpct;
        void* add_ticks;
        void* get_ticks_remaining;
    } prelude_info;
};

}  // namespace Dynarmic::Backend::Arm64
