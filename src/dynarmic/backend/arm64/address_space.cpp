/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <span>

#include <mcl/bit_cast.hpp>

#include "dynarmic/backend/arm64/a64_address_space.h"
#include "dynarmic/backend/arm64/a64_jitstate.h"
#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/devirtualize.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/stack_layout.h"
#include "dynarmic/common/cast_util.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/common/llvm_disassemble.h"
#include "dynarmic/interface/exclusive_monitor.h"

namespace Dynarmic::Backend::Arm64 {

AddressSpace::AddressSpace(size_t code_cache_size, bool low_code)
        : code_cache_size(code_cache_size)
        , mem(code_cache_size, low_code)
        , code(mem.ptr(), mem.ptr())
        , fastmem_manager(exception_handler) {
    ASSERT_MSG(code_cache_size <= 128 * 1024 * 1024, "code_cache_size > 128 MiB not currently supported");

    fast_dispatch_table.resize(size_t{1} << FastDispatchBits);
    ClearFastDispatchTable();

    exception_handler.Register(mem, code_cache_size);
    exception_handler.SetFastmemCallback([this](u64 host_pc) {
        return FastmemCallback(host_pc);
    });
}

AddressSpace::~AddressSpace() = default;

CodePtr AddressSpace::Get(IR::LocationDescriptor descriptor) {
    if (const auto iter = block_entries.find(descriptor); iter != block_entries.end()) {
        return iter->second;
    }
    return nullptr;
}

std::optional<IR::LocationDescriptor> AddressSpace::ReverseGetLocation(CodePtr host_pc) {
    if (const PlacedCode* const placed = FindPlaced(host_pc)) {
        return placed->location;
    }
    return std::nullopt;
}

CodePtr AddressSpace::ReverseGetEntryPoint(CodePtr host_pc) {
    const PlacedCode* const placed = FindPlaced(host_pc);
    return placed ? placed->start : nullptr;
}

const AddressSpace::PlacedCode* AddressSpace::FindPlaced(CodePtr host_pc) const {
    const auto after_cold = std::upper_bound(placed_cold.begin(), placed_cold.end(), host_pc, [](CodePtr value, const PlacedCode& placed) { return value < placed.start; });
    if (after_cold != placed_cold.begin() && std::prev(after_cold)->info->Holds(host_pc)) {
        return &*std::prev(after_cold);
    }
    const auto after = std::upper_bound(placed_code.begin(), placed_code.end(), host_pc, [](CodePtr value, const PlacedCode& placed) { return value < placed.start; });
    return after != placed_code.begin() ? &*std::prev(after) : nullptr;
}

const EmittedBlockInfo& AddressSpace::NotePlaced(IR::LocationDescriptor location, EmittedBlockInfo&& info) {
    ASSERT(placed_code.empty() || info.entry_point > placed_code.back().start);
    block_infos.push_back(std::move(info));
    placed_code.push_back({block_infos.back().entry_point, location, &block_infos.back()});
    if (block_infos.back().cold) {
        placed_cold.push_back({block_infos.back().cold, location, &block_infos.back()});
    }
    return block_infos.back();
}

CodePtr AddressSpace::GetOrEmit(IR::LocationDescriptor descriptor) {
    if (CodePtr block_entry = Get(descriptor)) {
        return block_entry;
    }

    if (CodePtr block_entry = EmitDirect(descriptor)) {
        return block_entry;
    }

    if (CodePtr block_entry = EmitFromCodeCache(descriptor)) {
        return block_entry;
    }

    IR::Block ir_block = GenerateIR(descriptor);
    const EmittedBlockInfo block_info = Emit(std::move(ir_block));
    return block_info.entry_point;
}

void AddressSpace::InvalidateBasicBlocks(const tsl::robin_set<IR::LocationDescriptor>& descriptors) {
    UnprotectCodeMemory();

    const auto invalidate_one = [this](const IR::LocationDescriptor& descriptor) {
        const auto iter = block_entries.find(descriptor);
        if (iter == block_entries.end()) {
            return;
        }

        // Unlink before removal because InvalidateBasicBlocks can be called within a fastmem callback,
        // and the currently executing block may have references to itself which need to be unlinked.
        RelinkForDescriptor(descriptor, nullptr);

        // Only what goes is forgotten: the table is large, and a game that changes a little
        // code now and then would otherwise look every block up anew each time
        ForgetForFastDispatch(descriptor);

        block_entries.erase(iter);
    };

    for (const auto& descriptor : descriptors) {
        const CodePtr code_ptr = Get(descriptor);
        if (!code_ptr) {
            continue;
        }
        const EmittedBlockInfo& info = *FindPlaced(code_ptr)->info;
        if (!info.direct) {
            invalidate_one(descriptor);
            continue;
        }
        for (const auto& [entry, offset] : info.entries) {
            if (Get(entry) == info.At(offset)) {
                invalidate_one(entry);
            }
        }
    }

    ProtectCodeMemory();
}

void AddressSpace::ForgetForFastDispatch(IR::LocationDescriptor descriptor) {
    FastDispatchEntry& entry = fast_dispatch_table[FastDispatchSlot(descriptor.Value())];
    if (entry.location_descriptor == descriptor.Value()) {
        entry = FastDispatchEntry{FastDispatchEmpty, nullptr};
    }
    ForgetEntry(descriptor);
}

void AddressSpace::ClearFastDispatchTable() {
    for (FastDispatchEntry& entry : fast_dispatch_table) {
        entry = FastDispatchEntry{FastDispatchEmpty, nullptr};
    }
}

void AddressSpace::NoteForFastDispatch(IR::LocationDescriptor descriptor, CodePtr entry_point) {
    if (descriptor.Value() != FastDispatchEmpty) {
        fast_dispatch_table[FastDispatchSlot(descriptor.Value())] = FastDispatchEntry{descriptor.Value(), entry_point};
    }
}

void AddressSpace::ClearCache() {
    ClearFastDispatchTable();
    ForgetAllEntries();
    block_entries.clear();
    placed_code.clear();
    placed_cold.clear();
    cold_next = cold_end = nullptr;
    block_infos.clear();
    block_references.clear();
    code.set_offset(prelude_info.end_of_prelude);
}

void AddressSpace::DumpDisassembly() const {
    for (u32* ptr = mem.ptr(); ptr < code.xptr<u32*>(); ptr++) {
        std::printf("%s", Common::DisassembleAArch64(*ptr, mcl::bit_cast<u64>(ptr)).c_str());
    }
}

std::vector<std::tuple<CodePtr, size_t, IR::LocationDescriptor>> AddressSpace::GetBlockLocations() const {
    std::vector<std::tuple<CodePtr, size_t, IR::LocationDescriptor>> result;
    result.reserve(placed_code.size());
    for (const auto& [start, location, info] : placed_code) {
        result.emplace_back(start, info->size, location);
    }
    return result;
}

std::vector<std::pair<u32, u32>> AddressSpace::GetInstructionOffsets(CodePtr entry_point) const {
    const PlacedCode* const placed = FindPlaced(entry_point);
    if (!placed) {
        return {};
    }
    const auto offsets = placed->info->instruction_offsets;
    return {offsets.begin(), offsets.end()};
}

size_t AddressSpace::GetRemainingSize() {
    return code_cache_size - static_cast<size_t>(code.offset());
}

EmittedBlockInfo AddressSpace::Emit(IR::Block block) {
    if (GetRemainingSize() < 1024 * 1024) {
        ClearCache();
    }

    UnprotectCodeMemory();

    EmittedBlockInfo block_info = EmitArm64(code, block, GetEmitConfig(), fastmem_manager);
    block_info.block_relocations.Finish();

    ASSERT(block_entries.insert({block.Location(), block_info.entry_point}).second);
    Link(NotePlaced(block.Location(), EmittedBlockInfo{block_info}));
    RelinkForDescriptor(block.Location(), block_info.entry_point);

    mem.invalidate(reinterpret_cast<u32*>(block_info.entry_point), block_info.size);
    ProtectCodeMemory();

    RegisterNewBasicBlock(block, block_info);
    StoreInCodeCache(block, block_info);

    return block_info;
}

CodePtr AddressSpace::EmitStoredBlock(IR::LocationDescriptor descriptor, std::span<const std::byte> stored_code, EmittedBlockInfo block_info) {
    if (GetRemainingSize() < 1024 * 1024) {
        ClearCache();
    }

    UnprotectCodeMemory();

    const CodePtr entry_point = code.xptr<CodePtr>();
    std::memcpy(entry_point, stored_code.data(), stored_code.size());
    code.set_offset(code.offset() + static_cast<std::ptrdiff_t>(stored_code.size()));

    block_info.entry_point = entry_point;
    block_info.size = stored_code.size();
    // The fallback code of an access through the host's MMU is known by its offset so far
    for (auto patch = block_info.fastmem_patch_info.begin(); patch != block_info.fastmem_patch_info.end(); ++patch) {
        patch.value().fc.call_pc += mcl::bit_cast<u64>(entry_point);
    }
    for (const AbsoluteRelocation& relocation : block_info.absolute_relocations) {
        u32* const instructions = reinterpret_cast<u32*>(entry_point + relocation.code_offset);
        WriteAbsolutePointer(instructions, static_cast<int>(instructions[0] & 0x1F), relocation.pointer);
    }

    const size_t size = block_info.size;
    ASSERT(block_entries.insert({descriptor, entry_point}).second);
    Link(NotePlaced(descriptor, std::move(block_info)));
    RelinkForDescriptor(descriptor, entry_point);

    mem.invalidate(reinterpret_cast<u32*>(entry_point), size);
    ProtectCodeMemory();

    return entry_point;
}

void AddressSpace::BeginPlacing() {
    if (!HasRoomForMore()) {
        ClearCache();
    }
    UnprotectCodeMemory();
    placing_from = code.xptr<CodePtr>();
}

void AddressSpace::EndPlacing() {
    const CodePtr end = code.xptr<CodePtr>();
    mem.invalidate(reinterpret_cast<u32*>(placing_from), static_cast<size_t>(end - placing_from));
    for (const auto& [first, last] : placed_apart) {
        if (first < placing_from) {
            mem.invalidate(reinterpret_cast<u32*>(first), static_cast<size_t>(last - first));
        }
    }
    placed_apart.clear();
    CodeMemory::InvalidateWords(changed_words);
    changed_words.clear();
    placing_from = nullptr;
    ProtectCodeMemory();
}

/// Room for `size` bytes that are put apart from what is put next at the end of the code, of which
/// there are `beside`
CodePtr AddressSpace::TakeColdRoom(size_t size, size_t beside) {
    constexpr std::ptrdiff_t REACH = 1024 * 1024 - 64 * 1024;
    const CodePtr end = code.xptr<CodePtr>();
    if (!cold_next || static_cast<size_t>(cold_end - cold_next) < size || end + beside - cold_next > REACH) {
        const size_t room = std::max(COLD_ROOM, (size + 15) & ~size_t{15});
        cold_next = end;
        cold_end = end + room;
        code.set_offset(code.offset() + static_cast<std::ptrdiff_t>(room));
    }
    const CodePtr result = cold_next;
    cold_next += size;
    return result;
}

void AddressSpace::PlaceRegion(IR::LocationDescriptor handle, std::span<const u32> region_code, std::span<const Relocation> relocations, u32 cold_start, std::span<const u32> across, EmittedBlockInfo block_info) {
    ASSERT(placing_from && region_code.size_bytes() + COLD_ROOM < PLACING_ROOM);

    const size_t hot_size = std::min<size_t>(cold_start, region_code.size_bytes());
    const size_t cold_size = region_code.size_bytes() - hot_size;
    const CodePtr cold = cold_size != 0 ? TakeColdRoom(cold_size, hot_size) : nullptr;
    const CodePtr start = code.xptr<CodePtr>();
    std::memcpy(start, region_code.data(), hot_size);
    code.set_offset(code.offset() + static_cast<std::ptrdiff_t>(hot_size));
    if (cold) {
        std::memcpy(cold, region_code.data() + hot_size / sizeof(u32), cold_size);
        placed_apart.emplace_back(cold, cold + cold_size);
    }

    block_info.entry_point = start;
    block_info.size = hot_size;
    block_info.cold = cold;
    block_info.cold_size = cold_size;
    block_info.cold_start = cold ? cold_start : 0xFFFFFFFF;
    block_info.direct = true;

    // What refers from one part to the other does so by the distance they had: behind each other
    const std::ptrdiff_t farther = cold ? ((cold - start) - static_cast<std::ptrdiff_t>(cold_start)) / 4 : 0;
    for (const u32 at : across) {
        const bool from_cold = at * sizeof(u32) >= cold_start;
        u32* const word = reinterpret_cast<u32*>(block_info.At(static_cast<std::ptrdiff_t>(at * sizeof(u32))));
        const bool is_long = (*word & 0x7C000000) == 0x14000000;
        const u32 shift = is_long ? 0 : 5, bits = is_long ? 26 : 19;
        const u32 mask = (u32{1} << bits) - 1;
        const s32 distance = static_cast<s32>(((*word >> shift) & mask) << (32 - bits)) >> (32 - bits);
        const std::ptrdiff_t now = distance + (from_cold ? -farther : farther);
        ASSERT(now >= -(std::ptrdiff_t{1} << (bits - 1)) && now < (std::ptrdiff_t{1} << (bits - 1)));
        *word = (*word & ~(mask << shift)) | (static_cast<u32>(now) & mask) << shift;
    }

    const EmittedBlockInfo& kept = NotePlaced(handle, std::move(block_info));
    ResolveRelocations(kept, relocations);
    for (const auto& [descriptor, offset] : kept.entries) {
        if (block_entries.insert({descriptor, kept.At(offset)}).second) {
            RelinkForDescriptor(descriptor, kept.At(offset));
        }
    }
    LinkToBlocks(kept);
    ASSERT(kept.Holds(Get(handle)));
}

void AddressSpace::Link(const EmittedBlockInfo& block_info) {
    ResolveRelocations(block_info, block_info.relocations);
    LinkToBlocks(block_info);
}

void AddressSpace::ResolveRelocations(const EmittedBlockInfo& block_info, std::span<const Relocation> relocations) {
    using namespace oaknut;
    using namespace oaknut::util;

    for (auto [ptr_offset, target] : relocations) {
        CodeGenerator c{mem.ptr(), mem.ptr()};
        c.set_xptr(reinterpret_cast<u32*>(block_info.At(ptr_offset)));

        switch (target) {
        case LinkTarget::ReturnToDispatcher:
            c.B(prelude_info.return_to_dispatcher);
            break;
        case LinkTarget::ReturnFromRunCode:
            c.B(prelude_info.return_from_run_code);
            break;
        case LinkTarget::ReadMemory8:
            c.BL(prelude_info.read_memory_8);
            break;
        case LinkTarget::ReadMemory16:
            c.BL(prelude_info.read_memory_16);
            break;
        case LinkTarget::ReadMemory32:
            c.BL(prelude_info.read_memory_32);
            break;
        case LinkTarget::ReadMemory64:
            c.BL(prelude_info.read_memory_64);
            break;
        case LinkTarget::ReadMemory128:
            c.BL(prelude_info.read_memory_128);
            break;
        case LinkTarget::WrappedReadMemory8:
            c.BL(prelude_info.wrapped_read_memory_8);
            break;
        case LinkTarget::WrappedReadMemory16:
            c.BL(prelude_info.wrapped_read_memory_16);
            break;
        case LinkTarget::WrappedReadMemory32:
            c.BL(prelude_info.wrapped_read_memory_32);
            break;
        case LinkTarget::WrappedReadMemory64:
            c.BL(prelude_info.wrapped_read_memory_64);
            break;
        case LinkTarget::WrappedReadMemory128:
            c.BL(prelude_info.wrapped_read_memory_128);
            break;
        case LinkTarget::ExclusiveReadMemory8:
            c.BL(prelude_info.exclusive_read_memory_8);
            break;
        case LinkTarget::ExclusiveReadMemory16:
            c.BL(prelude_info.exclusive_read_memory_16);
            break;
        case LinkTarget::ExclusiveReadMemory32:
            c.BL(prelude_info.exclusive_read_memory_32);
            break;
        case LinkTarget::ExclusiveReadMemory64:
            c.BL(prelude_info.exclusive_read_memory_64);
            break;
        case LinkTarget::ExclusiveReadMemory128:
            c.BL(prelude_info.exclusive_read_memory_128);
            break;
        case LinkTarget::WriteMemory8:
            c.BL(prelude_info.write_memory_8);
            break;
        case LinkTarget::WriteMemory16:
            c.BL(prelude_info.write_memory_16);
            break;
        case LinkTarget::WriteMemory32:
            c.BL(prelude_info.write_memory_32);
            break;
        case LinkTarget::WriteMemory64:
            c.BL(prelude_info.write_memory_64);
            break;
        case LinkTarget::WriteMemory128:
            c.BL(prelude_info.write_memory_128);
            break;
        case LinkTarget::WrappedWriteMemory8:
            c.BL(prelude_info.wrapped_write_memory_8);
            break;
        case LinkTarget::WrappedWriteMemory16:
            c.BL(prelude_info.wrapped_write_memory_16);
            break;
        case LinkTarget::WrappedWriteMemory32:
            c.BL(prelude_info.wrapped_write_memory_32);
            break;
        case LinkTarget::WrappedWriteMemory64:
            c.BL(prelude_info.wrapped_write_memory_64);
            break;
        case LinkTarget::WrappedWriteMemory128:
            c.BL(prelude_info.wrapped_write_memory_128);
            break;
        case LinkTarget::ExclusiveWriteMemory8:
            c.BL(prelude_info.exclusive_write_memory_8);
            break;
        case LinkTarget::ExclusiveWriteMemory16:
            c.BL(prelude_info.exclusive_write_memory_16);
            break;
        case LinkTarget::ExclusiveWriteMemory32:
            c.BL(prelude_info.exclusive_write_memory_32);
            break;
        case LinkTarget::ExclusiveWriteMemory64:
            c.BL(prelude_info.exclusive_write_memory_64);
            break;
        case LinkTarget::ExclusiveWriteMemory128:
            c.BL(prelude_info.exclusive_write_memory_128);
            break;
        case LinkTarget::CallSVC:
            c.BL(prelude_info.call_svc);
            break;
        case LinkTarget::ExceptionRaised:
            c.BL(prelude_info.exception_raised);
            break;
        case LinkTarget::InstructionSynchronizationBarrierRaised:
            c.BL(prelude_info.isb_raised);
            break;
        case LinkTarget::InstructionCacheOperationRaised:
            c.BL(prelude_info.ic_raised);
            break;
        case LinkTarget::DataCacheOperationRaised:
            c.BL(prelude_info.dc_raised);
            break;
        case LinkTarget::GetCNTPCT:
            c.BL(prelude_info.get_cntpct);
            break;
        case LinkTarget::AddTicks:
            c.BL(prelude_info.add_ticks);
            break;
        case LinkTarget::GetTicksRemaining:
            c.BL(prelude_info.get_ticks_remaining);
            break;
        case LinkTarget::DirectExit:
            c.B(prelude_info.direct_exit);
            break;
        case LinkTarget::DirectExitFlagsAside:
            c.B(prelude_info.direct_exit_flags_aside);
            break;
        case LinkTarget::DirectExitToTarget:
            c.B(prelude_info.direct_exit_to_target);
            break;
        case LinkTarget::AddressHalf:
            c.dw(prelude_info.address_half);
            break;
        case LinkTarget::DirectSlowAccess:
            c.B(prelude_info.direct_soft_access);
            break;
        case LinkTarget::RefreshEntryTable:
            c.BL(prelude_info.refresh_entry_table);
            break;
        default:
            ASSERT_FALSE("Invalid relocation target");
        }
    }

}

void AddressSpace::LinkToBlocks(const EmittedBlockInfo& block_info) {
    block_info.Links().ForEachTarget([&](IR::LocationDescriptor target, const BlockLinks::Link* first, const BlockLinks::Link* last) {
        References& references = block_references[target];
        if (!references.first) {
            references.first = &block_info;
        } else {
            references.more.push_back(&block_info);
        }
        LinkBlockLinks(block_info, Get(target), first, last);
    });
}

void AddressSpace::LinkBlockLinks(const EmittedBlockInfo& block_info, const CodePtr target_ptr, const BlockLinks::Link* first, const BlockLinks::Link* last) {
    using namespace oaknut;
    using namespace oaknut::util;

    for (const BlockLinks::Link* link = first; link != last; link++) {
        const auto [ptr_offset, type, else_offset] = link->second;
        CodeGenerator c{mem.ptr(), mem.ptr()};
        c.set_xptr(reinterpret_cast<u32*>(block_info.At(ptr_offset)));

        switch (type) {
        case BlockRelocationType::Branch:
            if (target_ptr) {
                c.B((void*)target_ptr);
            } else {
                c.NOP();
            }
            break;
        case BlockRelocationType::BranchElse:
            c.B((void*)(target_ptr ? target_ptr : block_info.At(else_offset)));
            break;
        case BlockRelocationType::CallElse:
            c.BL((void*)(target_ptr ? target_ptr : block_info.At(else_offset)));
            break;
        case BlockRelocationType::MoveToScratch1:
            if (target_ptr) {
                c.ADRL(Xscratch1, (void*)target_ptr);
            } else {
                c.ADRL(Xscratch1, prelude_info.return_to_dispatcher);
            }
            break;
        default:
            ASSERT_FALSE("Invalid BlockRelocationType");
        }
    }
}

void AddressSpace::RelinkForDescriptor(IR::LocationDescriptor target_descriptor, CodePtr target_ptr) {
    const auto references = block_references.find(target_descriptor);
    if (references == block_references.end()) {
        return;
    }
    const auto relink = [&](const EmittedBlockInfo& block_info) {
        const auto [first, last] = block_info.Links().To(target_descriptor);
        LinkBlockLinks(block_info, target_ptr, first, last);
        if (placing_from && block_info.entry_point >= placing_from) {
            // New code, all of which the processor is told of
            return;
        }
        for (const BlockLinks::Link* link = first; link != last; link++) {
            u32* const word = reinterpret_cast<u32*>(block_info.At(link->second.code_offset));
            changed_words.push_back(word);
            if (link->second.type == BlockRelocationType::MoveToScratch1) {
                changed_words.push_back(word + 1);
            }
        }
    };
    if (references->second.first) {
        relink(*references->second.first);
    }
    for (const EmittedBlockInfo* const block_info : references->second.more) {
        relink(*block_info);
    }
    if (!placing_from) {
        CodeMemory::InvalidateWords(changed_words);
        changed_words.clear();
    }
}

FakeCall AddressSpace::FastmemCallback(u64 host_pc) {
    {
        const auto host_ptr = mcl::bit_cast<CodePtr>(host_pc);

        const PlacedCode* const placed = FindPlaced(host_ptr);
        if (!placed) {
            goto fail;
        }
        const EmittedBlockInfo& block_info = *placed->info;

        if (block_info.direct) {
            return DirectFault(block_info, host_pc);
        }

        const auto patch_entry = block_info.fastmem_patch_info.find(host_ptr - placed->start);
        if (patch_entry == block_info.fastmem_patch_info.end()) {
            goto fail;
        }

        const auto fc = patch_entry->second.fc;

        if (patch_entry->second.recompile) {
            const auto marker = patch_entry->second.marker;
            if (fastmem_manager.FaultedOftenEnough(marker)) {
                fastmem_manager.MarkDoNotFastmem(marker);
                InvalidateBasicBlocks({std::get<0>(marker)});
            }
        }

        return fc;
    }

fail:
    fmt::print("dynarmic: Segfault happened within JITted code at host_pc = {:016x}\n", host_pc);
    fmt::print("Segfault wasn't at a fastmem patch location!\n");
    ASSERT_FALSE("segfault");
}

}  // namespace Dynarmic::Backend::Arm64
