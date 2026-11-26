/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include <mcl/stdint.hpp>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>

#include "dynarmic/backend/arm64/a32_direct_translator.h"
#include "dynarmic/interface/A32/translated_ahead.h"

namespace Dynarmic::Backend::Arm64::Direct {

/// A region as it is kept: nothing of it changes any more, and whoever uses it may go on doing
/// so when it is no longer kept
struct KeptRegion {
    std::vector<u32> code;
    std::vector<Relocation> relocations;
    BlockLinks links;
    std::vector<std::pair<IR::LocationDescriptor, s32>> entries;
    std::vector<std::pair<u32, u32>> guest_ranges;
    std::vector<u32> read_only_words;
    std::vector<std::pair<u32, u32>> instruction_offsets;
    u32 cold_start = 0xFFFFFFFF;
    std::vector<u32> across;
    /// What was in the guest's memory, range by range
    std::vector<u32> words;

    KeptRegion() = default;
    /// With what `read` (u32(u32 address) -> std::optional<u32>) says is in memory. Only good if
    /// everything the region was made from can be read: IsComplete
    template<typename Read>
    KeptRegion(Region&& region, Read&& read)
            : code(std::move(region.code))
            , relocations(std::move(region.relocations))
            , links(std::move(region.links))
            , entries(std::move(region.entries))
            , guest_ranges(std::move(region.guest_ranges))
            , read_only_words(std::move(region.read_only_words)) {
        instruction_offsets = std::move(region.instruction_offsets);
        instruction_offsets.shrink_to_fit();
        cold_start = region.cold_start;
        across = std::move(region.across);
        across.shrink_to_fit();
        MergeRanges();
        complete = ForEachWord([&](u32 address) {
            const std::optional<u32> word = read(address);
            words.push_back(word.value_or(0));
            return word.has_value();
        });
        code.shrink_to_fit();
        relocations.shrink_to_fit();
        entries.shrink_to_fit();
        guest_ranges.shrink_to_fit();
        read_only_words.shrink_to_fit();
        words.shrink_to_fit();
    }

    bool IsComplete() const { return complete; }

    /// Whether the guest's memory holds what this was made from
    bool Matches(A32::UserCallbacks& callbacks) const {
        const u32* expected = words.data();
        for (const auto& [first, last] : guest_ranges) {
            const u32 start = first & ~u32{3};
            const size_t count = (last / 4) - (start / 4) + 1;
            if (!callbacks.MemoryHoldsCode(start, expected, count)) {
                return false;
            }
            expected += count;
        }
        return true;
    }

    size_t MemoryUse() const {
        return sizeof(*this) + code.capacity() * 4 + relocations.capacity() * sizeof(Relocation) + links.Size() * sizeof(BlockLinks::Link)
             + entries.capacity() * sizeof(entries[0]) + guest_ranges.capacity() * 8 + read_only_words.capacity() * 4 + words.capacity() * 4
             + instruction_offsets.capacity() * 8 + across.capacity() * 4;
    }

private:
    bool complete = false;

    template<typename Function>
    bool ForEachWord(Function&& function) const {
        for (const auto& [first, last] : guest_ranges) {
            for (u32 address = first & ~u32{3};; address += 4) {
                if (!function(address)) {
                    return false;
                }
                if (address == (last & ~u32{3})) {
                    break;
                }
            }
        }
        return true;
    }

    /// The same memory once
    void MergeRanges();
};

}  // namespace Dynarmic::Backend::Arm64::Direct

namespace Dynarmic::A32 {

struct TranslatedAhead::Impl {
    using KeptRegion = Backend::Arm64::Direct::KeptRegion;
    using TranslatorConfig = Backend::Arm64::Direct::TranslatorConfig;

    /// A JIT will take code that is made like this. What was made for another kind of code goes.
    /// Returns a number for this kind of code, which says in what follows which kind is meant: a
    /// JIT that was made before and takes another kind gets nothing any more.
    u32 Configure(const TranslatorConfig& wanted);

    std::shared_ptr<const KeptRegion> Find(IR::LocationDescriptor location, u32 kind) const;
    /// The guest's memory holds something else by now
    void Drop(const std::shared_ptr<const KeptRegion>& region);
    /// Nothing is kept if there is code for its first entry
    void Keep(std::shared_ptr<const KeptRegion> region, u32 kind);

    struct LocationHash {
        size_t operator()(u64 location) const noexcept { return static_cast<size_t>((location * 0x9E3779B97F4A7C15ull) >> 24); }
    };

    mutable std::mutex mutex;
    std::optional<TranslatorConfig> config;
    u32 current_kind = 0;
    /// By every entry
    tsl::robin_map<u64, std::shared_ptr<const KeptRegion>, LocationHash> regions;
    size_t num_regions = 0, host_bytes = 0;
    /// Not more than this
    static constexpr size_t MOST_HOST_BYTES = 24 * 1024 * 1024;

    std::atomic<size_t> taken{0}, stale{0}, missed{0}, refused{0}, along{0}, faults{0}, checked{0}, not_open{0};
    std::atomic<u64> placing_ns{0}, translating_ns{0};

    /// Of the thread that translates ahead: for one kind of code
    struct Worker;
    std::unique_ptr<Worker> worker;

    Impl();
    ~Impl();

private:
    void Insert(const std::shared_ptr<const KeptRegion>& region);
};

}  // namespace Dynarmic::A32
