/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <mcl/bit/bit_field.hpp>

#include "dynarmic/frontend/A32/translate/impl/a32_translate_impl.h"

namespace Dynarmic::A32 {

bool TranslatorVisitor::CanFollow(u32 target) const {
    // A few to a block, and not without end: a block is one run of host code, made anew for
    // every place it is entered at
    constexpr u32 MAX_FOLLOWS = 4;
    constexpr size_t MAX_CYCLES = 96;
    if (!options.follow_jumps || ir.current_location.SingleStepping() || cond_state != ConditionalState::None || in_skipped_region || follows >= MAX_FOLLOWS || ir.block.CycleCount() > MAX_CYCLES) {
        return false;
    }
    // Not into what the block is made of already: that is a loop, which a block is not
    if (target >= stretch_start && target <= ir.current_location.PC()) {
        return false;
    }
    for (const auto& [first, end] : stretches) {
        if (target >= first && target < end) {
            return false;
        }
    }
    return true;
}

// B <label>
bool TranslatorVisitor::arm_B(Cond cond, Imm<24> imm24) {
    const u32 imm32 = mcl::bit::sign_extend<26, u32>(imm24.ZeroExtend() << 2) + 8;

    // A branch ahead, in a block that runs without a condition of its own: taken, it leaves
    // the block by a way out; not taken, the block goes on. (A branch back is the end of a
    // loop's body, which is where a block ends in any case.) A few to a block, so that one
    // block is not all of a long function many times over.
    constexpr u32 MAX_SIDE_EXITS = 6;
    if (options.side_exits && cond != Cond::AL && cond != Cond::NV && cond_state == ConditionalState::None && !in_skipped_region && !ir.current_location.SingleStepping() && side_exits < MAX_SIDE_EXITS && static_cast<s32>(imm32) > 4) {
        ir.CondExit(cond, ir.current_location.AdvancePC(imm32), ir.block.CycleCount() + ticks_for_this_instruction);
        side_exits++;
        return true;
    }

    if (options.fold_conditional_branches && cond != Cond::AL && cond != Cond::NV) {
        // Where the branch would go on under the condition the block was entered with, it is
        // part of that run already. Everywhere else the block would end before it: here it
        // ends with it, the terminal doing the test. Nothing in a block that has a condition
        // changes the flags before its last instruction (CondCanContinue), so the test at the
        // end sees what the instruction itself would see.
        const bool in_its_run = cond_state == ConditionalState::Translating && ir.block.ConditionFailedLocation() == ir.current_location && cond == ir.block.GetCondition();
        if (!in_its_run) {
            const auto taken = ir.current_location.AdvancePC(imm32);
            const auto not_taken = ir.current_location.AdvancePC(4);
            ir.SetTerm(IR::Term::If{cond, IR::Term::LinkBlock{taken}, IR::Term::LinkBlock{not_taken}});
            return false;
        }
    }

    if (!ArmConditionPassed(cond)) {
        return true;
    }

    // Always taken, ahead: the block goes on there
    if (cond == Cond::AL && static_cast<s32>(imm32) > 4 && CanFollow(ir.current_location.PC() + imm32)) {
        follow_to = ir.current_location.PC() + imm32;
        return true;
    }

    const auto new_location = ir.current_location.AdvancePC(imm32);
    ir.SetTerm(IR::Term::LinkBlock{new_location});
    return false;
}

// BL <label>
bool TranslatorVisitor::arm_BL(Cond cond, Imm<24> imm24) {
    if (!ArmConditionPassed(cond)) {
        return true;
    }

    const u32 imm32 = mcl::bit::sign_extend<26, u32>(imm24.ZeroExtend() << 2) + 8;

    // The block goes on in the routine that is called. What the link register holds from
    // here on is known, which a return that finds it untouched makes use of (arm_BX).
    if (cond == Cond::AL && CanFollow(ir.current_location.PC() + imm32)) {
        ir.SetRegister(Reg::LR, ir.Imm32(ir.current_location.PC() + 4));
        follow_to = ir.current_location.PC() + imm32;
        call_return = ir.current_location.PC() + 4;
        return true;
    }

    ir.PushRSB(ir.current_location.AdvancePC(4));
    ir.SetRegister(Reg::LR, ir.Imm32(ir.current_location.PC() + 4));

    const auto new_location = ir.current_location.AdvancePC(imm32);
    ir.SetTerm(IR::Term::LinkBlock{new_location});
    return false;
}

// BLX <label>
bool TranslatorVisitor::arm_BLX_imm(bool H, Imm<24> imm24) {
    ir.PushRSB(ir.current_location.AdvancePC(4));
    ir.SetRegister(Reg::LR, ir.Imm32(ir.current_location.PC() + 4));

    const u32 imm32 = mcl::bit::sign_extend<26, u32>((imm24.ZeroExtend() << 2)) + (H ? 2 : 0) + 8;
    const auto new_location = ir.current_location.AdvancePC(imm32).SetTFlag(true);
    ir.SetTerm(IR::Term::LinkBlock{new_location});
    return false;
}

// BLX <Rm>
bool TranslatorVisitor::arm_BLX_reg(Cond cond, Reg m) {
    if (m == Reg::PC) {
        return UnpredictableInstruction();
    }

    if (!ArmConditionPassed(cond)) {
        return true;
    }

    ir.PushRSB(ir.current_location.AdvancePC(4));
    ir.BXWritePC(ir.GetRegister(m));
    ir.SetRegister(Reg::LR, ir.Imm32(ir.current_location.PC() + 4));
    ir.SetTerm(IR::Term::FastDispatchHint{});
    return false;
}

// BX <Rm>
bool TranslatorVisitor::arm_BX(Cond cond, Reg m) {
    if (!ArmConditionPassed(cond)) {
        return true;
    }

    // The return of a routine the block went into by a call, with the link register as the
    // call left it: where it goes is known, and it is code of the same kind (the call was
    // one from ARM code to ARM code). A jump there, or the block goes on there.
    if (m == Reg::R14 && cond == Cond::AL && options.follow_jumps && known_return && cond_state == ConditionalState::None && !in_skipped_region && !ir.current_location.SingleStepping()) {
        const u32 target = *known_return;
        if (CanFollow(target)) {
            follow_to = target;
            return true;
        }
        ir.SetTerm(IR::Term::LinkBlock{ir.current_location.SetPC(target)});
        return false;
    }

    ir.BXWritePC(ir.GetRegister(m));
    if (m == Reg::R14) {
        ir.SetTerm(IR::Term::PopRSBHint{});
    } else {
        ir.SetTerm(IR::Term::FastDispatchHint{});
    }

    return false;
}

bool TranslatorVisitor::arm_BXJ(Cond cond, Reg m) {
    // Jazelle not supported
    return arm_BX(cond, m);
}

}  // namespace Dynarmic::A32
