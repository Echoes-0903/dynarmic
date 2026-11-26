/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/a32_translated_ahead.h"

#include <algorithm>
#include <tuple>

#include "dynarmic/frontend/A32/a32_location_descriptor.h"
#include "dynarmic/interface/A32/config.h"

namespace Dynarmic::Backend::Arm64::Direct {

void KeptRegion::MergeRanges() {
    std::sort(guest_ranges.begin(), guest_ranges.end());
    size_t kept = 0;
    for (size_t i = 0; i < guest_ranges.size(); i++) {
        if (kept > 0 && guest_ranges[i].first <= guest_ranges[kept - 1].second + 1) {
            guest_ranges[kept - 1].second = std::max(guest_ranges[kept - 1].second, guest_ranges[i].second);
        } else {
            guest_ranges[kept++] = guest_ranges[i];
        }
    }
    guest_ranges.resize(kept);
}

namespace {

/// What code looks like depends on these
auto Shape(const TranslatorConfig& c) {
    return std::make_tuple(c.arch_version, c.always_little_endian, c.hook_hint_instructions, c.fold_read_only_loads, c.count_cycles, c.link_blocks,
                           c.guard_size, c.pinned_fp_registers, c.most_instructions, c.entry_table, c.fixed_bases, c.cold_apart, c.host_returns, c.literal_return_addresses, c.literal_constants, c.literal_addresses, c.unlooked_returns,
                           c.merge_time, c.pair_accesses, c.lazy_flags, c.thread_words,
                           c.state_pc_offset, c.state_upper_offset, c.state_ext_regs_offset, c.state_fpsr_nzcv_offset, c.stack_dispatch_table_offset, c.state_thread_words_offset);
}

/// The copy of the guest's memory as the translator looks at it
class Callbacks final : public A32::UserCallbacks {
public:
    A32::TranslatedAhead::Memory* memory = nullptr;

    std::optional<std::uint32_t> MemoryReadCode(u32 vaddr) override { return memory->Read(vaddr); }
    std::uint32_t MemoryRead32(u32 vaddr) override { return memory->Read(vaddr).value_or(0); }
    bool IsReadOnlyMemory(u32 vaddr) override { return memory->IsReadOnly(vaddr) && memory->Read(vaddr).has_value(); }
    std::uint64_t GetTicksForCode(bool, u32 vaddr, std::uint32_t instruction) override { return memory->GetTicksForCode(vaddr, instruction); }

    std::uint8_t MemoryRead8(u32) override { return 0; }
    std::uint16_t MemoryRead16(u32) override { return 0; }
    std::uint64_t MemoryRead64(u32) override { return 0; }
    void MemoryWrite8(u32, std::uint8_t) override {}
    void MemoryWrite16(u32, std::uint16_t) override {}
    void MemoryWrite32(u32, std::uint32_t) override {}
    void MemoryWrite64(u32, std::uint64_t) override {}
    void InterpreterFallback(u32, size_t) override {}
    void CallSVC(std::uint32_t) override {}
    void ExceptionRaised(u32, A32::Exception) override {}
    void AddTicks(std::uint64_t) override {}
    std::uint64_t GetTicksRemaining() override { return 0; }
};

}  // namespace
}  // namespace Dynarmic::Backend::Arm64::Direct

namespace Dynarmic::A32 {

using namespace Backend::Arm64;

struct TranslatedAhead::Impl::Worker {
    u32 kind;
    Direct::Callbacks callbacks;
    TranslatorConfig config;
    Direct::Translator translator{config};
};

TranslatedAhead::Impl::Impl() = default;
TranslatedAhead::Impl::~Impl() = default;

u32 TranslatedAhead::Impl::Configure(const TranslatorConfig& wanted) {
    std::scoped_lock lock{mutex};
    if (config && Direct::Shape(*config) == Direct::Shape(wanted)) {
        return current_kind;
    }
    config = wanted;
    // (Those are of the JIT's)
    config->callbacks = nullptr;
    config->is_known = nullptr;
    config->is_checked = nullptr;
    regions.clear();
    num_regions = host_bytes = 0;
    return ++current_kind;
}

std::shared_ptr<const TranslatedAhead::Impl::KeptRegion> TranslatedAhead::Impl::Find(IR::LocationDescriptor location, u32 kind) const {
    std::scoped_lock lock{mutex};
    if (kind != current_kind) {
        return nullptr;
    }
    const auto found = regions.find(location.Value());
    return found != regions.end() ? found->second : nullptr;
}

void TranslatedAhead::Impl::Drop(const std::shared_ptr<const KeptRegion>& region) {
    std::scoped_lock lock{mutex};
    bool any = false;
    for (const auto& [entry, offset] : region->entries) {
        const auto found = regions.find(entry.Value());
        if (found != regions.end() && found->second == region) {
            regions.erase(found);
            any = true;
        }
    }
    if (any) {
        num_regions--;
        host_bytes -= region->code.size() * sizeof(u32);
    }
}

void TranslatedAhead::Impl::Insert(const std::shared_ptr<const KeptRegion>& region) {
    for (const auto& [entry, offset] : region->entries) {
        regions.insert({entry.Value(), region});
    }
    num_regions++;
    host_bytes += region->code.size() * sizeof(u32);
}

void TranslatedAhead::Impl::Keep(std::shared_ptr<const KeptRegion> region, u32 kind) {
    std::scoped_lock lock{mutex};
    if (kind != current_kind || !region->IsComplete() || host_bytes >= MOST_HOST_BYTES || regions.contains(region->entries.front().first.Value())) {
        return;
    }
    Insert(region);
}

TranslatedAhead::TranslatedAhead()
        : impl(std::make_unique<Impl>()) {}

TranslatedAhead::~TranslatedAhead() = default;

bool TranslatedAhead::IsReady() const {
    std::scoped_lock lock{impl->mutex};
    return impl->config.has_value();
}

TranslatedAhead::Translation TranslatedAhead::Translate(std::uint64_t location, Memory& memory) {
    Translation result;
    u32 kind;
    {
        std::scoped_lock lock{impl->mutex};
        kind = impl->current_kind;
        if (!impl->config || impl->host_bytes >= Impl::MOST_HOST_BYTES || impl->regions.contains(location)) {
            return result;
        }
        if (!impl->worker || impl->worker->kind != kind) {
            impl->worker = std::make_unique<Impl::Worker>();
            impl->worker->kind = kind;
            Direct::TranslatorConfig& config = impl->worker->config;
            config = *impl->config;
            config.callbacks = &impl->worker->callbacks;
            config.is_known = [this](IR::LocationDescriptor descriptor) {
                std::scoped_lock lock{impl->mutex};
                return impl->regions.contains(descriptor.Value());
            };
            config.is_checked = [](u32) { return false; };
        }
    }
    impl->worker->callbacks.memory = &memory;
    std::optional<Direct::Region> region = impl->worker->translator.Translate(A32::LocationDescriptor{IR::LocationDescriptor{location}});
    if (!region) {
        return result;
    }
    result.instructions = region->num_instructions;
    result.host_bytes = region->code.size() * sizeof(u32);
    result.code = region->guest_code;

    const auto kept = std::make_shared<const Direct::KeptRegion>(std::move(*region), [&](u32 address) { return memory.Read(address); });
    impl->Keep(kept, kind);
    result.made = kept->IsComplete();
    return result;
}

std::vector<std::uint32_t> TranslatedAhead::LeadsTo(std::uint64_t location) const {
    std::vector<std::uint32_t> result;
    std::scoped_lock lock{impl->mutex};
    if (const auto found = impl->regions.find(location); found != impl->regions.end()) {
        found->second->links.ForEachTarget([&](IR::LocationDescriptor target, const BlockLinks::Link*, const BlockLinks::Link*) {
            result.push_back(static_cast<u32>(target.Value()));
        });
    }
    return result;
}

void TranslatedAhead::Clear() {
    std::scoped_lock lock{impl->mutex};
    impl->regions.clear();
    impl->num_regions = impl->host_bytes = 0;
}

TranslatedAhead::Statistics TranslatedAhead::GetStatistics() const {
    std::scoped_lock lock{impl->mutex};
    return Statistics{
        .regions = impl->num_regions,
        .locations = impl->regions.size(),
        .host_bytes = impl->host_bytes,
        .taken = impl->taken.load(),
        .stale = impl->stale.load(),
        .missed = impl->missed.load(),
        .refused = impl->refused.load(),
        .along = impl->along.load(),
        .faults = impl->faults.load(),
        .checked = impl->checked.load(),
        .not_open = impl->not_open.load(),
        .placing_ns = impl->placing_ns.load(),
        .translating_ns = impl->translating_ns.load(),
    };
}

}  // namespace Dynarmic::A32
