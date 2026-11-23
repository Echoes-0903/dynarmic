/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <mcl/assert.hpp>

#include "dynarmic/frontend/A32/a32_location_descriptor.h"
#include "dynarmic/frontend/A32/a32_types.h"
#include "dynarmic/frontend/A32/decoder/arm.h"
#include "dynarmic/frontend/A32/decoder/asimd.h"
#include "dynarmic/frontend/A32/decoder/vfp.h"
#include "dynarmic/frontend/A32/translate/a32_translate.h"
#include "dynarmic/frontend/A32/translate/conditional_state.h"
#include "dynarmic/frontend/A32/translate/impl/a32_translate_impl.h"
#include "dynarmic/frontend/A32/translate/translate_callbacks.h"
#include "dynarmic/interface/A32/config.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::A32 {

void PrepareArmTranslator() {
    // Each of these builds its table when it is first called
    (void)DecodeVFP<TranslatorVisitor>(0);
    (void)DecodeASIMD<TranslatorVisitor>(0);
    (void)DecodeArm<TranslatorVisitor>(0);
}

namespace {

bool TranslateOne(TranslatorVisitor& visitor, u32 arm_instruction) {
    if (const auto vfp_decoder = DecodeVFP<TranslatorVisitor>(arm_instruction)) {
        return vfp_decoder->get().call(visitor, arm_instruction);
    }
    if (const auto asimd_decoder = DecodeASIMD<TranslatorVisitor>(arm_instruction)) {
        return asimd_decoder->get().call(visitor, arm_instruction);
    }
    if (const auto decoder = DecodeArm<TranslatorVisitor>(arm_instruction)) {
        return decoder->get().call(visitor, arm_instruction);
    }
    return visitor.arm_UDF();
}

/// Whether a conditional instruction can stay in the block with its code skipped where the
/// condition does not hold: tried alone first, it has to be an instruction that tests its
/// condition the usual way, goes on to the next one, and neither leaves the generated code nor
/// changes where the guest is or how its code is read.
bool CanBeSkippedInPlace(const TranslatorVisitor& visitor, u32 arm_instruction) {
    const IR::Cond cond = static_cast<IR::Cond>(arm_instruction >> 28);
    if (cond == IR::Cond::AL || cond == IR::Cond::NV || visitor.cond_state != ConditionalState::None) {
        return false;
    }

    IR::Block scratch{visitor.ir.current_location};
    TranslatorVisitor trial{scratch, visitor.ir.current_location, visitor.options};
    trial.current_instruction_size = 4;
    if (!TranslateOne(trial, arm_instruction) || scratch.HasTerminal() || trial.cond_state != ConditionalState::Translating) {
        return false;
    }
    for (const auto& inst : scratch) {
        switch (inst.GetOpcode()) {
        case IR::Opcode::A32ExceptionRaised:
        case IR::Opcode::A32CallSupervisor:
        case IR::Opcode::A32BXWritePC:
        case IR::Opcode::A32UpdateUpperLocationDescriptor:
        case IR::Opcode::A32SetCpsr:
        case IR::Opcode::A32SetFpscr:
        case IR::Opcode::A32SetCheckBit:
        case IR::Opcode::A32CoprocInternalOperation:
        case IR::Opcode::A32CoprocSendOneWord:
        case IR::Opcode::A32CoprocSendTwoWords:
        case IR::Opcode::A32CoprocGetOneWord:
        case IR::Opcode::A32CoprocGetTwoWords:
        case IR::Opcode::A32CoprocLoadWords:
        case IR::Opcode::A32CoprocStoreWords:
        case IR::Opcode::A32ExclusiveReadMemory8:
        case IR::Opcode::A32ExclusiveReadMemory16:
        case IR::Opcode::A32ExclusiveReadMemory32:
        case IR::Opcode::A32ExclusiveReadMemory64:
        case IR::Opcode::A32ExclusiveWriteMemory8:
        case IR::Opcode::A32ExclusiveWriteMemory16:
        case IR::Opcode::A32ExclusiveWriteMemory32:
        case IR::Opcode::A32ExclusiveWriteMemory64:
        case IR::Opcode::A32ClearExclusive:
        case IR::Opcode::PushRSB:
        case IR::Opcode::CallHostFunction:
            return false;
        case IR::Opcode::A32SetRegister:
            if (inst.GetArg(0).GetA32RegRef() == Reg::PC) {
                return false;
            }
            break;
        default:
            break;
        }
    }
    return true;
}

}  // namespace

IR::Block TranslateArm(LocationDescriptor descriptor, TranslateCallbacks* tcb, const TranslationOptions& options) {
    const bool single_step = descriptor.SingleStepping();

    IR::Block block{descriptor};
    TranslatorVisitor visitor{block, descriptor, options};

    bool should_continue = true;
    do {
        const u32 arm_pc = visitor.ir.current_location.PC();
        u64 ticks_for_instruction = 1;

        if (!tcb->PreCodeReadHook(false, arm_pc, visitor.ir)) {
            should_continue = false;
            break;
        }

        const bool had_instructions = !block.empty();
        const auto tail = had_instructions ? std::prev(block.end()) : block.end();

        if (const auto arm_instruction = tcb->MemoryReadCode(arm_pc)) {
            visitor.current_instruction_size = 4;

            tcb->PreCodeTranslationHook(false, arm_pc, visitor.ir);
            ticks_for_instruction = tcb->GetTicksForCode(false, arm_pc, *arm_instruction);
            visitor.ticks_for_this_instruction = ticks_for_instruction;

            if (options.conditional_instructions_in_blocks && !single_step && CanBeSkippedInPlace(visitor, *arm_instruction)) {
                visitor.ir.CondBegin(static_cast<IR::Cond>(*arm_instruction >> 28));
                visitor.in_skipped_region = true;
                should_continue = TranslateOne(visitor, *arm_instruction);
                visitor.in_skipped_region = false;
                visitor.ir.CondEnd();
                ASSERT(should_continue);
            } else {
                should_continue = TranslateOne(visitor, *arm_instruction);
            }
        } else {
            visitor.current_instruction_size = 4;

            should_continue = visitor.RaiseException(Exception::NoExecuteFault);
        }

        if (options.follow_jumps) {
            // What the link register is known to hold ends with anything that writes it
            for (auto iter = had_instructions ? std::next(tail) : block.begin(); iter != block.end(); ++iter) {
                if (iter->GetOpcode() == IR::Opcode::A32SetRegister && iter->GetArg(0).GetA32RegRef() == Reg::R14) {
                    visitor.known_return.reset();
                }
            }
            if (visitor.call_return) {
                visitor.known_return = visitor.call_return;
                visitor.call_return.reset();
            }
        }

        if (visitor.cond_state == ConditionalState::Break) {
            break;
        }

        if (visitor.follow_to) {
            // The instruction was a jump the block goes on behind: a new stretch begins
            block.CycleCount() += ticks_for_instruction;
            visitor.stretches.emplace_back(visitor.stretch_start, arm_pc + 4);
            visitor.stretch_start = *visitor.follow_to;
            visitor.ir.current_location = visitor.ir.current_location.SetPC(*visitor.follow_to);
            visitor.follow_to.reset();
            visitor.follows++;
            continue;
        }

        visitor.ir.current_location = visitor.ir.current_location.AdvancePC(4);
        block.CycleCount() += ticks_for_instruction;
    } while (should_continue && CondCanContinue(visitor.cond_state, visitor.ir) && !single_step);

    if (visitor.cond_state == ConditionalState::Translating || visitor.cond_state == ConditionalState::Trailing || single_step) {
        if (should_continue) {
            if (single_step) {
                visitor.ir.SetTerm(IR::Term::LinkBlock{visitor.ir.current_location});
            } else {
                visitor.ir.SetTerm(IR::Term::LinkBlockFast{visitor.ir.current_location});
            }
        }
    }

    ASSERT_MSG(block.HasTerminal(), "Terminal has not been set");

    block.SetEndLocation(visitor.ir.current_location);
    if (!visitor.stretches.empty()) {
        visitor.stretches.emplace_back(visitor.stretch_start, visitor.ir.current_location.PC());
        block.Stretches() = std::move(visitor.stretches);
    }

    return block;
}

bool TranslateSingleArmInstruction(IR::Block& block, LocationDescriptor descriptor, u32 arm_instruction) {
    TranslatorVisitor visitor{block, descriptor, {}};

    bool should_continue = true;

    // TODO: Proper cond handling

    visitor.current_instruction_size = 4;

    const u64 ticks_for_instruction = 1;

    if (const auto vfp_decoder = DecodeVFP<TranslatorVisitor>(arm_instruction)) {
        should_continue = vfp_decoder->get().call(visitor, arm_instruction);
    } else if (const auto asimd_decoder = DecodeASIMD<TranslatorVisitor>(arm_instruction)) {
        should_continue = asimd_decoder->get().call(visitor, arm_instruction);
    } else if (const auto decoder = DecodeArm<TranslatorVisitor>(arm_instruction)) {
        should_continue = decoder->get().call(visitor, arm_instruction);
    } else {
        should_continue = visitor.arm_UDF();
    }

    // TODO: Feedback resulting cond status to caller somehow.

    visitor.ir.current_location = visitor.ir.current_location.AdvancePC(4);
    block.CycleCount() += ticks_for_instruction;

    block.SetEndLocation(visitor.ir.current_location);

    return should_continue;
}

}  // namespace Dynarmic::A32
