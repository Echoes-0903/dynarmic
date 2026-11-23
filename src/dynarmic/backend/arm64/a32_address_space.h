/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <vector>

#include "dynarmic/backend/arm64/address_space.h"
#include "dynarmic/backend/arm64/guest_code_buckets.h"
#include "dynarmic/interface/A32/config.h"

namespace Dynarmic::Backend::Arm64 {

struct EmittedBlockInfo;

class A32AddressSpace final : public AddressSpace {
public:
    explicit A32AddressSpace(const A32::UserConfig& conf);

    IR::Block GenerateIR(IR::LocationDescriptor) const override;

    void InvalidateCacheRanges(const boost::icl::interval_set<u32>& ranges);

    /// With what is kept of which block took code from where
    void ClearCache() {
        block_ranges.Clear();
        AddressSpace::ClearCache();
    }

protected:
    friend class A32Core;

    void EmitPrelude();
    EmitConfig GetEmitConfig() override;
    bool LooksUpBlocksInPlace() const;
    bool KeepsConditionalInstructionsInBlocks() const;
    bool KeepsSideExits() const;
    bool FollowsJumps() const;
    bool SharesHostAddresses() const;
    void RegisterNewBasicBlock(const IR::Block& block, const EmittedBlockInfo& block_info) override;
    CodePtr EmitFromCodeCache(IR::LocationDescriptor descriptor) override;
    void StoreInCodeCache(const IR::Block& block, const EmittedBlockInfo& block_info) override;

    /// Reads the words of guest code that cover a range of addresses. False if some of it is
    /// not there.
    bool ReadGuestCode(u32 start_pc, u32 end_pc, std::vector<u32>& words) const;

    const A32::UserConfig conf;
    GuestCodeBuckets block_ranges;
};

}  // namespace Dynarmic::Backend::Arm64
