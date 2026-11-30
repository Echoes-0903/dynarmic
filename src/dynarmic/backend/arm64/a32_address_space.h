/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include <tsl/robin_map.h>
#include <tsl/robin_set.h>

#include "dynarmic/backend/arm64/a32_direct_translator.h"
#include "dynarmic/backend/arm64/address_space.h"
#include "dynarmic/backend/arm64/guest_code_buckets.h"
#include "dynarmic/backend/arm64/run_watchdog.h"
#include "dynarmic/interface/A32/config.h"

namespace Dynarmic::Backend::Arm64 {

struct A32JitState;
struct EmittedBlockInfo;

class A32AddressSpace final : public AddressSpace {
public:
    explicit A32AddressSpace(const A32::UserConfig& conf);

    IR::Block GenerateIR(IR::LocationDescriptor) const override;

    void InvalidateCacheRanges(const boost::icl::interval_set<u32>& ranges);

    /// For code that reads the words of a thread where they are
    void SetThreadWords(A32JitState& state) const;

    /// With what is kept of which block took code from where
    void ClearCache() {
        block_ranges.Clear();
        direct_faults.clear();
        direct_checked.clear();
        AddressSpace::ClearCache();
    }

protected:
    friend class A32Core;

    void EmitPrelude();
    EmitConfig GetEmitConfig() override;
    bool LooksUpBlocksInPlace() const;
    bool KeepsConditionalInstructionsInBlocks() const;
    bool SharesHostAddresses() const;
    void RegisterNewBasicBlock(const IR::Block& block, const EmittedBlockInfo& block_info) override;
    CodePtr EmitFromCodeCache(IR::LocationDescriptor descriptor) override;

    /// Whether code is translated without the intermediate representation where it can be
    bool TranslatesDirectly() const;
    void PrepareDirectTranslator();
    void EmitDirectAccessTrampolines();
    void EmitDirectExits();
    oaknut::Label direct_exit_dispatcher;
    CodePtr EmitDirect(IR::LocationDescriptor descriptor) override;
    void PlaceDirect(IR::LocationDescriptor handle, const std::shared_ptr<const Direct::KeptRegion>& region);
    /// UserConfig::ahead_verify: what was taken against the same translated now
    void VerifyTaken(IR::LocationDescriptor descriptor, const Direct::KeptRegion& taken);
    FakeCall DirectFault(const EmittedBlockInfo& block_info, u64 host_pc) override;
    struct HostRegisters;
    /// Carries out the access that has faulted at direct_fault_pc, or would have, with the
    /// callbacks, and those that are next to it. Returns where to go on.
    u64 SlowAccess(HostRegisters& registers);
    u64 SlowJump(HostRegisters& registers);
    static bool IsDirectAccess(u32 word);
    void EmulateAccess(HostRegisters& registers, u32 word);

    /// S0 up to this one are in host registers
    size_t PinnedFpRegisters() const;
    /// Whether jumps of directly translated code to an address in a register go by a table of
    /// code by guest address. There is one for each floating point mode of the guest's.
    bool HasEntryTables() const;
    EntryTable* EntryTableFor(u32 upper, bool make);
    /// The table for the mode the guest is in becomes the one in use (entry_table)
    void ChooseEntryTable(const A32JitState& context);
    void ForgetEntry(IR::LocationDescriptor descriptor) override;
    void ForgetAllEntries() override;
    /// The code for where a jump goes that found none in the table
    u64 JumpTarget(HostRegisters& registers);
    CodePtr EmitJumpToThumb(u32 pc, u32 upper);
    void StoreInCodeCache(const IR::Block& block, const EmittedBlockInfo& block_info) override;

    /// Reads the words of guest code that cover a range of addresses. False if some of it is
    /// not there.
    bool ReadGuestCode(u32 start_pc, u32 end_pc, std::vector<u32>& words) const;

    const A32::UserConfig conf;
    GuestCodeBuckets block_ranges;

    Direct::TranslatorConfig direct_config;
    std::unique_ptr<Direct::Translator> direct_translator;
    /// The first of the tables, for which room is reserved before it is decided whether there
    /// are any
    std::unique_ptr<EntryTable> first_entry_table;
    bool has_entry_tables = false;
    /// What kind of code this takes of what is translated ahead
    u32 ahead_kind = 0;
    u64 direct_fault_pc = 0;
    std::vector<std::pair<u32, std::unique_ptr<EntryTable>>> entry_tables;
    /// The pieces of code EmitJumpToThumb has made, by where they go
    tsl::robin_map<u64, CodePtr> jumps_to_thumb;
    /// Of all modes but those, with nothing in it
    std::unique_ptr<EntryTable> shared_entry_table;
    const void* entry_table = nullptr;
    /// How often the access of the instruction at an address has faulted, and where that was
    /// often enough for a look at whether the page is open
    struct Faults {
        std::chrono::steady_clock::time_point since;
        u32 count = 0;
    };
    tsl::robin_map<u32, Faults> direct_faults;
    tsl::robin_set<u32> direct_checked;
    /// Only where there are tables of code
    std::unique_ptr<RunWatchdog> watchdog;
    /// Of the tables there are, for the watchdog's thread
    std::mutex entry_tables_mutex;
    std::atomic<size_t> forced_out{0};

    /// A bit for each page of the guest's that directly translated code was made from
    std::vector<u64> direct_pages;
};

}  // namespace Dynarmic::Backend::Arm64
