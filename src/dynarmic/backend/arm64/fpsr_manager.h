/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <mcl/stdint.hpp>

namespace oaknut {
struct CodeGenerator;
struct WReg;
}  // namespace oaknut

namespace Dynarmic::Backend::Arm64 {

class FpsrManager {
public:
    /// guest_status_in_host: the host's FPSR holds the guest's cumulative flags when a block
    /// begins and has to when it ends. Then Load says "floating point code follows, the
    /// host's register has to be the guest's" and Spill "what follows may change the host's
    /// register or look at the state: the state gets it", after which the next Load takes it
    /// from the state again.
    explicit FpsrManager(oaknut::CodeGenerator& code, size_t state_fpsr_offset, bool guest_status_in_host = false);

    void Spill();
    void Load();
    void Overwrite();
    /// At the end of a block
    void FinishBlock();
    /// Before a place that code reaches by two ways: what this keeps track of is brought to
    /// the same on both
    void SettleBeforeJoin() { FinishBlock(); }

    void GetFpsr(oaknut::WReg);

private:
    oaknut::CodeGenerator& code;
    size_t state_fpsr_offset;
    bool guest_status_in_host;
    bool fpsr_loaded = false;
    bool host_holds_guest_status = true;
};

}  // namespace Dynarmic::Backend::Arm64
