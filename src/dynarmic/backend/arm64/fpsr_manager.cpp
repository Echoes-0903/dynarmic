/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/fpsr_manager.h"

#include <oaknut/oaknut.hpp>

#include "dynarmic/backend/arm64/abi.h"

namespace Dynarmic::Backend::Arm64 {

using namespace oaknut::util;

FpsrManager::FpsrManager(oaknut::CodeGenerator& code, size_t state_fpsr_offset, bool guest_status_in_host)
        : code{code}, state_fpsr_offset{state_fpsr_offset}, guest_status_in_host{guest_status_in_host} {}

void FpsrManager::Overwrite() {
    // The state is being written
    fpsr_loaded = false;
    host_holds_guest_status = false;
}

void FpsrManager::FinishBlock() {
    if (guest_status_in_host) {
        Load();
    } else {
        Spill();
    }
}

void FpsrManager::Spill() {
    if (guest_status_in_host) {
        if (host_holds_guest_status) {
            code.MRS(Xscratch1, oaknut::SystemReg::FPSR);
            code.STR(Wscratch1, Xstate, state_fpsr_offset);
            host_holds_guest_status = false;
        }
        return;
    }

    if (!fpsr_loaded)
        return;

    code.LDR(Wscratch0, Xstate, state_fpsr_offset);
    code.MRS(Xscratch1, oaknut::SystemReg::FPSR);
    code.ORR(Wscratch0, Wscratch0, Wscratch1);
    code.STR(Wscratch0, Xstate, state_fpsr_offset);

    fpsr_loaded = false;
}

void FpsrManager::Load() {
    if (guest_status_in_host) {
        if (!host_holds_guest_status) {
            code.LDR(Wscratch2, Xstate, state_fpsr_offset);
            code.MSR(oaknut::SystemReg::FPSR, Xscratch2);
            host_holds_guest_status = true;
        }
        return;
    }

    if (fpsr_loaded)
        return;

    code.MSR(oaknut::SystemReg::FPSR, XZR);

    fpsr_loaded = true;
}

void FpsrManager::GetFpsr(oaknut::WReg dest) {
    if (guest_status_in_host) {
        if (host_holds_guest_status) {
            code.MRS(dest.toX(), oaknut::SystemReg::FPSR);
        } else {
            code.LDR(dest, Xstate, state_fpsr_offset);
        }
        return;
    }

    code.LDR(dest, Xstate, state_fpsr_offset);

    if (fpsr_loaded) {
        code.MRS(Xscratch1, oaknut::SystemReg::FPSR);
        code.ORR(dest, dest, Wscratch1);
    }
}

}  // namespace Dynarmic::Backend::Arm64
