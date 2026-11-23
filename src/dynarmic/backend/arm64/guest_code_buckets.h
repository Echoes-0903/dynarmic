/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <vector>

#include <boost/icl/interval_set.hpp>
#include <mcl/stdint.hpp>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>

#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::Backend::Arm64 {

/// Which blocks were made from which guest memory, for telling which to throw away when that
/// memory changes.
///
/// Kept by buckets of 64 bytes of guest memory and not by the exact stretches: a block may be
/// made of several stretches, and popular code is part of very many blocks (every block that
/// calls a small routine may go on into it). An interval map with a set of blocks for each
/// interval copies those sets whenever a new stretch cuts an interval in two, which with
/// thousands of blocks over the same routine took most of the time of making a block. Here a
/// stretch is a few appends. A block is thrown away when anything in a bucket it took code from
/// changes: now and then one more than strictly needed, never one less.
///
/// A block that was thrown away stays listed in its other buckets until those are taken as
/// well; a block that is no longer there is of no consequence to who asks.
class GuestCodeBuckets {
public:
    /// The stretch from `first` to `last` (both part of it) belongs to `block`
    void Add(u32 first, u32 last, IR::LocationDescriptor block) {
        // A stretch is a run of instructions translated one after the other: a few hundred
        // bytes at the most. Anything far longer is not a stretch but two addresses that were
        // taken for the ends of one, and walking it bucket by bucket would not end in any
        // useful time: what lies at its two ends is kept, which is where code was read.
        constexpr u32 LONGEST = 0x10000;
        if (last >= first && last - first > LONGEST) {
            Add(first, first + 0xFF, block);
            Add(last - 0xFF, last, block);
            return;
        }
        for (u64 bucket = first >> BUCKET_BITS; bucket <= (last >> BUCKET_BITS); bucket++) {
            std::vector<IR::LocationDescriptor>& blocks = buckets[static_cast<u32>(bucket)];
            if (blocks.empty() || blocks.back() != block) {
                blocks.push_back(block);
            }
        }
    }

    void Clear() {
        buckets.clear();
    }

    /// The blocks that took code from anywhere in `ranges`, which are forgotten there
    tsl::robin_set<IR::LocationDescriptor> Take(const boost::icl::interval_set<u32>& ranges) {
        tsl::robin_set<IR::LocationDescriptor> taken;
        for (const auto& range : ranges) {
            const u64 first = boost::icl::first(range) >> BUCKET_BITS;
            const u64 last = boost::icl::last(range) >> BUCKET_BITS;
            if (last - first >= buckets.size()) {
                // A long range: every bucket there is, looked at once
                for (auto iter = buckets.begin(); iter != buckets.end();) {
                    if (iter->first >= first && iter->first <= last) {
                        taken.insert(iter->second.begin(), iter->second.end());
                        iter = buckets.erase(iter);
                    } else {
                        ++iter;
                    }
                }
                continue;
            }
            for (u64 bucket = first; bucket <= last; bucket++) {
                const auto iter = buckets.find(static_cast<u32>(bucket));
                if (iter != buckets.end()) {
                    taken.insert(iter->second.begin(), iter->second.end());
                    buckets.erase(iter);
                }
            }
        }
        return taken;
    }

private:
    static constexpr u32 BUCKET_BITS = 6;

    tsl::robin_map<u32, std::vector<IR::LocationDescriptor>> buckets;
};

}  // namespace Dynarmic::Backend::Arm64
