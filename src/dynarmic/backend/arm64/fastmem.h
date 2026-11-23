/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <cstddef>
#include <tuple>

#include <mcl/hash/xmrx.hpp>
#include <mcl/stdint.hpp>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>

#include "dynarmic/backend/exception_handler.h"
#include "dynarmic/ir/location_descriptor.h"

namespace Dynarmic::Backend::Arm64 {

using DoNotFastmemMarker = std::tuple<IR::LocationDescriptor, unsigned>;

struct DoNotFastmemMarkerHash {
    size_t operator()(const DoNotFastmemMarker& value) const {
        return mcl::hash::xmrx(std::get<0>(value).Value() ^ static_cast<u64>(std::get<1>(value)));
    }
};

struct FastmemPatchInfo {
    DoNotFastmemMarker marker;
    FakeCall fc;
    bool recompile;
};

class FastmemManager {
public:
    explicit FastmemManager(ExceptionHandler& eh)
            : exception_handler(eh) {}

    bool SupportsFastmem() const {
        return exception_handler.SupportsFastmem();
    }

    bool ShouldFastmem(DoNotFastmemMarker marker) const {
        return do_not_fastmem.count(marker) == 0;
    }

    void MarkDoNotFastmem(DoNotFastmemMarker marker) {
        do_not_fastmem.insert(marker);
    }

    /// An access that went straight to memory has faulted. Whether it is to be made the slow
    /// way from now on (with a look into the page table every time): only once it has
    /// faulted this often. A fault is a few microseconds, served by the fallback; the slow
    /// way costs every later run of the access. One fault says little: a page is protected
    /// for a moment while something else is going on with it, and the instructions that run
    /// into that are the ones that read and write everything (a copy loop, a list walk).
    /// With the first fault deciding, 3% of the time in recompiled code was in blocks with
    /// such an access after 18 seconds of a game, and it only ever grew.
    bool FaultedOftenEnough(DoNotFastmemMarker marker) {
        return ++faults[marker] >= faults_before_slow_way;
    }

    void SetFaultsBeforeSlowWay(u32 count) {
        faults_before_slow_way = count;
    }

private:
    ExceptionHandler& exception_handler;
    tsl::robin_set<DoNotFastmemMarker, DoNotFastmemMarkerHash> do_not_fastmem;
    tsl::robin_map<DoNotFastmemMarker, u32, DoNotFastmemMarkerHash> faults;
    u32 faults_before_slow_way = 8;
};

}  // namespace Dynarmic::Backend::Arm64
