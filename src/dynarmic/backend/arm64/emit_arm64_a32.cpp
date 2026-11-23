/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <mcl/bit/bit_field.hpp>
#include <oaknut/oaknut.hpp>

#include "dynarmic/backend/arm64/a32_jitstate.h"
#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/emit_context.h"
#include "dynarmic/backend/arm64/fpsr_manager.h"
#include "dynarmic/backend/arm64/reg_alloc.h"
#include "dynarmic/frontend/A32/a32_types.h"
#include "dynarmic/interface/halt_reason.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::Backend::Arm64 {

using namespace oaknut::util;

oaknut::Label EmitA32Cond(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Cond cond) {
    oaknut::Label pass;
    if (ctx.conf.guest_flags_in_host) {
        // At the start of a block and where its terminal begins, the host's flags are the
        // guest's
        code.B(static_cast<oaknut::Cond>(cond), pass);
        return pass;
    }
    code.LDR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
    code.MSR(oaknut::SystemReg::NZCV, Xscratch0);
    code.B(static_cast<oaknut::Cond>(cond), pass);
    return pass;
}

void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Term::Terminal terminal, IR::LocationDescriptor initial_location, bool is_single_step);

void EmitA32Terminal(oaknut::CodeGenerator&, EmitContext&, IR::Term::Interpret, IR::LocationDescriptor, bool) {
    ASSERT_FALSE("Interpret should never be emitted.");
}

void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Term::ReturnToDispatch, IR::LocationDescriptor, bool) {
    EmitRelocation(code, ctx, LinkTarget::ReturnToDispatcher);
}

static void EmitSetUpperLocationDescriptor(oaknut::CodeGenerator& code, EmitContext& ctx, IR::LocationDescriptor new_location, IR::LocationDescriptor old_location) {
    auto get_upper = [](const IR::LocationDescriptor& desc) -> u32 {
        return static_cast<u32>(A32::LocationDescriptor{desc}.SetSingleStepping(false).UniqueHash() >> 32);
    };

    const u32 old_upper = get_upper(old_location);
    const u32 new_upper = [&] {
        const u32 mask = ~u32(ctx.conf.always_little_endian ? 0x2 : 0);
        return get_upper(new_location) & mask;
    }();

    if (old_upper != new_upper) {
        code.MOV(Wscratch0, new_upper);
        code.STR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));
    }
}

/// Whether a jump to `target` goes to an address at or after the end of all the block is made
/// of: a run of such jumps comes to an end by itself (see the terminal below). A block that
/// runs over the top of the address space has no such thing (its end is below its start).
static bool IsAheadOfBlock(const IR::Block& block, u32 target) {
    if (block.Stretches().empty()) {
        const u32 block_start = A32::LocationDescriptor{block.Location()}.PC();
        const u32 block_end = A32::LocationDescriptor{block.EndLocation()}.PC();
        return block_end > block_start && target >= block_end;
    }
    for (const auto& [first, end] : block.Stretches()) {
        if (end < first || target < end) {
            return false;
        }
    }
    return true;
}

void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Term::LinkBlock terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    EmitSetUpperLocationDescriptor(code, ctx, terminal.next, initial_location);

    oaknut::Label fail;

    if (ctx.conf.HasOptimization(OptimizationFlag::BlockLinking) && !is_single_step) {
        if (ctx.conf.enable_cycle_counting && ctx.conf.pin_guest_registers) {
            // The count is kept one lower than what is left, see the prelude. It is looked at
            // only on the way back: code cannot go on for ever without a jump to where it has
            // been (or a jump whose target has to be looked up, and the dispatcher looks at the
            // time too), and what a run of blocks takes on the way forward is counted all the
            // same and seen at the next look.
            // "Forward" is to an address at or after the end of this block; a block that runs
            // over the top of the address space has no such thing (its end is below its start).
            const bool forward = IsAheadOfBlock(ctx.block, A32::LocationDescriptor{terminal.next}.PC());
            if (!forward) {
                code.TBNZ(Xticks, 63, fail);
            }
            EmitBlockLinkRelocation(code, ctx, terminal.next, BlockRelocationType::Branch);
        } else if (ctx.conf.enable_cycle_counting) {
            code.CMP(Xticks, 0);
            code.B(LE, fail);
            EmitBlockLinkRelocation(code, ctx, terminal.next, BlockRelocationType::Branch);
        } else {
            code.LDAR(Wscratch0, Xhalt);
            code.CBNZ(Wscratch0, fail);
            EmitBlockLinkRelocation(code, ctx, terminal.next, BlockRelocationType::Branch);
        }
    }

    code.l(fail);
    code.MOV(Wscratch0, A32::LocationDescriptor{terminal.next}.PC());
    code.STR(Wscratch0, Xstate, offsetof(A32JitState, regs) + sizeof(u32) * 15);
    EmitRelocation(code, ctx, LinkTarget::ReturnToDispatcher);
}

void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Term::LinkBlockFast terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    EmitSetUpperLocationDescriptor(code, ctx, terminal.next, initial_location);

    if (ctx.conf.HasOptimization(OptimizationFlag::BlockLinking) && !is_single_step) {
        EmitBlockLinkRelocation(code, ctx, terminal.next, BlockRelocationType::Branch);
    }

    code.MOV(Wscratch0, A32::LocationDescriptor{terminal.next}.PC());
    code.STR(Wscratch0, Xstate, offsetof(A32JitState, regs) + sizeof(u32) * 15);
    EmitRelocation(code, ctx, LinkTarget::ReturnToDispatcher);
}

/// The block for where the guest is now (the state holds the address), taken from the table
/// of blocks by address if it is the one in its slot; the dispatcher otherwise, which fills the
/// slot. As the dispatcher's own first steps (see the prelude), without the jump there, and
/// with the time looked at: a return or a computed jump may go to where code has been.
static void EmitBlockLookup(oaknut::CodeGenerator& code, EmitContext& ctx) {
    oaknut::Label miss;

    static_assert(offsetof(A32JitState, regs) + 16 * sizeof(u32) == offsetof(A32JitState, upper_location_descriptor));

    if (ctx.conf.enable_cycle_counting) {
        code.TBNZ(Xticks, 63, miss);
    }
    code.LDUR(X0, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));
    code.LDR(Xscratch0, SP, offsetof(StackLayout, fast_dispatch_table));
    // FastDispatchSlotOf
    code.EOR(X1, X0, X0, LSL, FastDispatchTableBits);
    code.UBFX(X1, X1, 2, FastDispatchTableBits);
    code.ADD(Xscratch0, Xscratch0, X1, LSL, 4);
    code.LDP(X2, X3, Xscratch0, 0);
    code.EOR(X2, X2, X0);
    code.CBNZ(X2, miss);
    code.BR(X3);

    code.l(miss);
    EmitRelocation(code, ctx, LinkTarget::ReturnToDispatcher);
}

void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Term::PopRSBHint, IR::LocationDescriptor, bool is_single_step) {
    if (ctx.conf.look_up_blocks_in_place && !is_single_step) {
        EmitBlockLookup(code, ctx);
        return;
    }

    if (ctx.conf.HasOptimization(OptimizationFlag::ReturnStackBuffer) && !is_single_step) {
        oaknut::Label fail;

        if (ctx.conf.enable_cycle_counting && ctx.conf.pin_guest_registers) {
            // A return goes to where code has been. With the jumps ahead not looking at the
            // time (see LinkBlock), a round of calls ahead and predicted returns would never
            // look at it: this is where it does.
            code.TBNZ(Xticks, 63, fail);
        }

        code.LDR(Wscratch2, SP, offsetof(StackLayout, rsb_ptr));
        code.AND(Wscratch2, Wscratch2, RSBIndexMask);
        code.ADD(X2, SP, Xscratch2);
        code.SUB(Wscratch2, Wscratch2, sizeof(RSBEntry));
        code.STR(Wscratch2, SP, offsetof(StackLayout, rsb_ptr));

        code.LDP(Xscratch0, Xscratch1, X2, offsetof(StackLayout, rsb));

        static_assert(offsetof(A32JitState, regs) + 16 * sizeof(u32) == offsetof(A32JitState, upper_location_descriptor));
        code.LDUR(X0, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));

        if (ctx.conf.guest_flags_in_host) {
            code.EOR(X0, X0, Xscratch0);
            code.CBNZ(X0, fail);
        } else {
            code.CMP(X0, Xscratch0);
            code.B(NE, fail);
        }
        code.BR(Xscratch1);

        code.l(fail);
    }

    EmitRelocation(code, ctx, LinkTarget::ReturnToDispatcher);
}

void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Term::FastDispatchHint, IR::LocationDescriptor, bool is_single_step) {
    if (ctx.conf.look_up_blocks_in_place && !is_single_step) {
        EmitBlockLookup(code, ctx);
        return;
    }

    EmitRelocation(code, ctx, LinkTarget::ReturnToDispatcher);
}

void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Term::If terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    oaknut::Label pass = EmitA32Cond(code, ctx, terminal.if_);
    EmitA32Terminal(code, ctx, terminal.else_, initial_location, is_single_step);
    code.l(pass);
    EmitA32Terminal(code, ctx, terminal.then_, initial_location, is_single_step);
}

void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Term::CheckBit terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    oaknut::Label fail;
    code.LDRB(Wscratch0, SP, offsetof(StackLayout, check_bit));
    code.CBZ(Wscratch0, fail);
    EmitA32Terminal(code, ctx, terminal.then_, initial_location, is_single_step);
    code.l(fail);
    EmitA32Terminal(code, ctx, terminal.else_, initial_location, is_single_step);
}

void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Term::CheckHalt terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    oaknut::Label fail;
    code.LDAR(Wscratch0, Xhalt);
    code.CBNZ(Wscratch0, fail);
    EmitA32Terminal(code, ctx, terminal.else_, initial_location, is_single_step);
    code.l(fail);
    EmitRelocation(code, ctx, LinkTarget::ReturnToDispatcher);
}

void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Term::Terminal terminal, IR::LocationDescriptor initial_location, bool is_single_step) {
    boost::apply_visitor([&](const auto& t) { EmitA32Terminal(code, ctx, t, initial_location, is_single_step); }, terminal);
}

void EmitA32Terminal(oaknut::CodeGenerator& code, EmitContext& ctx) {
    const A32::LocationDescriptor location{ctx.block.Location()};
    EmitA32Terminal(code, ctx, ctx.block.GetTerminal(), location.SetSingleStepping(false), location.SingleStepping());
}

void EmitA32ConditionFailedTerminal(oaknut::CodeGenerator& code, EmitContext& ctx) {
    const A32::LocationDescriptor location{ctx.block.Location()};
    EmitA32Terminal(code, ctx, IR::Term::LinkBlock{ctx.block.ConditionFailedLocation()}, location.SetSingleStepping(false), location.SingleStepping());
}

void EmitA32CheckMemoryAbort(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst, oaknut::Label& end) {
    if (!ctx.conf.check_halt_on_memory_access) {
        return;
    }

    const A32::LocationDescriptor current_location{IR::LocationDescriptor{inst->GetArg(0).GetU64()}};

    code.LDAR(Xscratch0, Xhalt);
    code.TST(Xscratch0, static_cast<u32>(HaltReason::MemoryAbort));
    code.B(EQ, end);
    EmitSetUpperLocationDescriptor(code, ctx, current_location, ctx.block.Location());
    code.MOV(Wscratch0, current_location.PC());
    code.STR(Wscratch0, Xstate, offsetof(A32JitState, regs) + sizeof(u32) * 15);
    EmitRelocation(code, ctx, LinkTarget::ReturnFromRunCode);
}

template<>
void EmitIR<IR::Opcode::A32SetCheckBit>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (args[0].IsImmediate()) {
        if (args[0].GetImmediateU1()) {
            code.MOV(Wscratch0, 1);
            code.STRB(Wscratch0, SP, offsetof(StackLayout, check_bit));
        } else {
            code.STRB(WZR, SP, offsetof(StackLayout, check_bit));
        }
    } else {
        auto Wbit = ctx.reg_alloc.ReadW(args[0]);
        RegAlloc::Realize(Wbit);
        code.STRB(Wbit, SP, offsetof(StackLayout, check_bit));
    }
}

template<>
void EmitIR<IR::Opcode::A32GetRegister>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    const A32::Reg reg = inst->GetArg(0).GetA32RegRef();

    if (ctx.conf.pin_guest_registers && reg != A32::Reg::PC) {
        ctx.reg_alloc.DefineAsGuestRegister(inst, static_cast<size_t>(reg));
        return;
    }

    auto Wresult = ctx.reg_alloc.WriteW(inst);
    RegAlloc::Realize(Wresult);

    // TODO: Detect if Gpr vs Fpr is more appropriate

    code.LDR(Wresult, Xstate, offsetof(A32JitState, regs) + sizeof(u32) * static_cast<size_t>(reg));
}

template<>
void EmitIR<IR::Opcode::A32GetExtendedRegister32>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    const A32::ExtReg reg = inst->GetArg(0).GetA32ExtRegRef();
    ASSERT(A32::IsSingleExtReg(reg));
    const size_t index = static_cast<size_t>(reg) - static_cast<size_t>(A32::ExtReg::S0);

    if (ctx.reg_alloc.PinsGuestFpRegister(index)) {
        if (ctx.fp_register_reads_into_general.contains(inst)) {
            auto Wresult = ctx.reg_alloc.WriteW(inst);
            RegAlloc::Realize(Wresult);
            code.FMOV(Wresult, oaknut::SReg{PINNED_GUEST_FPR_FIRST + static_cast<int>(index)});
        } else {
            ctx.reg_alloc.DefineAsGuestFpRegister(inst, index);
        }
        return;
    }

    if (ctx.fp_register_reads_into_general.contains(inst)) {
        auto Wresult = ctx.reg_alloc.WriteW(inst);
        RegAlloc::Realize(Wresult);
        code.LDR(Wresult, Xstate, offsetof(A32JitState, ext_regs) + sizeof(u32) * index);
        return;
    }

    auto Sresult = ctx.reg_alloc.WriteS(inst);
    RegAlloc::Realize(Sresult);

    // TODO: Detect if Gpr vs Fpr is more appropriate

    code.LDR(Sresult, Xstate, offsetof(A32JitState, ext_regs) + sizeof(u32) * index);
}

/// With the guest's S registers in the host's: the vector instructions, which the 3DS has
/// none of, go through the state. The S registers from `first` on that are pinned are stored
/// there before a vector register is read, and taken from there after one is written.
static void EmitPinnedFpToState(oaknut::CodeGenerator& code, EmitContext& ctx, size_t first, size_t count) {
    for (size_t s = first; s < first + count; s += 2) {
        if (ctx.reg_alloc.PinsGuestFpRegister(s)) {
            code.STP(oaknut::SReg{PINNED_GUEST_FPR_FIRST + static_cast<int>(s)}, oaknut::SReg{PINNED_GUEST_FPR_FIRST + static_cast<int>(s) + 1}, Xstate, offsetof(A32JitState, ext_regs) + sizeof(u32) * s);
        }
    }
}

static void EmitPinnedFpFromState(oaknut::CodeGenerator& code, EmitContext& ctx, size_t first, size_t count) {
    for (size_t s = first; s < first + count; s += 2) {
        if (ctx.reg_alloc.PinsGuestFpRegister(s)) {
            code.LDP(oaknut::SReg{PINNED_GUEST_FPR_FIRST + static_cast<int>(s)}, oaknut::SReg{PINNED_GUEST_FPR_FIRST + static_cast<int>(s) + 1}, Xstate, offsetof(A32JitState, ext_regs) + sizeof(u32) * s);
        }
    }
}

template<>
void EmitIR<IR::Opcode::A32GetVector>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    const A32::ExtReg reg = inst->GetArg(0).GetA32ExtRegRef();
    ASSERT(A32::IsDoubleExtReg(reg) || A32::IsQuadExtReg(reg));

    if (A32::IsDoubleExtReg(reg)) {
        const size_t index = static_cast<size_t>(reg) - static_cast<size_t>(A32::ExtReg::D0);
        EmitPinnedFpToState(code, ctx, index * 2, 2);
        auto Dresult = ctx.reg_alloc.WriteD(inst);
        RegAlloc::Realize(Dresult);
        code.LDR(Dresult, Xstate, offsetof(A32JitState, ext_regs) + sizeof(u64) * index);
    } else {
        const size_t index = static_cast<size_t>(reg) - static_cast<size_t>(A32::ExtReg::Q0);
        EmitPinnedFpToState(code, ctx, index * 4, 4);
        auto Qresult = ctx.reg_alloc.WriteQ(inst);
        RegAlloc::Realize(Qresult);
        code.LDR(Qresult, Xstate, offsetof(A32JitState, ext_regs) + 2 * sizeof(u64) * index);
    }
}

template<>
void EmitIR<IR::Opcode::A32GetExtendedRegister64>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    const A32::ExtReg reg = inst->GetArg(0).GetA32ExtRegRef();
    ASSERT(A32::IsDoubleExtReg(reg));
    const size_t index = static_cast<size_t>(reg) - static_cast<size_t>(A32::ExtReg::D0);

    if (ctx.reg_alloc.PinsGuestFpRegister(index * 2 + 1)) {
        // A double register of the guest is two of the pinned single ones
        const oaknut::SReg Slow{PINNED_GUEST_FPR_FIRST + static_cast<int>(index * 2)};
        const oaknut::QReg Qhigh{PINNED_GUEST_FPR_FIRST + static_cast<int>(index * 2) + 1};
        if (ctx.fp_register_reads_into_general.contains(inst)) {
            auto Xresult = ctx.reg_alloc.WriteX(inst);
            RegAlloc::Realize(Xresult);
            code.FMOV(Xresult->toW(), Slow);
            code.FMOV(Wscratch0, Qhigh.toS());
            code.ORR(Xresult, Xresult, Xscratch0, LSL, 32);
        } else {
            auto Dresult = ctx.reg_alloc.WriteD(inst);
            RegAlloc::Realize(Dresult);
            code.FMOV(Dresult->toS(), Slow);
            code.MOV(Dresult->toQ().Selem()[1], Qhigh.Selem()[0]);
        }
        return;
    }

    if (ctx.fp_register_reads_into_general.contains(inst)) {
        auto Xresult = ctx.reg_alloc.WriteX(inst);
        RegAlloc::Realize(Xresult);
        code.LDR(Xresult, Xstate, offsetof(A32JitState, ext_regs) + 2 * sizeof(u32) * index);
        return;
    }

    auto Dresult = ctx.reg_alloc.WriteD(inst);
    RegAlloc::Realize(Dresult);

    // TODO: Detect if Gpr vs Fpr is more appropriate

    code.LDR(Dresult, Xstate, offsetof(A32JitState, ext_regs) + 2 * sizeof(u32) * index);
}

template<>
void EmitIR<IR::Opcode::A32SetRegister>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    const A32::Reg reg = inst->GetArg(0).GetA32RegRef();

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    // The program counter stays in the state: what a block leaves there says where to go on
    if (ctx.conf.pin_guest_registers && reg != A32::Reg::PC) {
        ctx.reg_alloc.WriteGuestRegister(static_cast<size_t>(reg), args[1]);
        return;
    }

    auto Wvalue = ctx.reg_alloc.ReadW(args[1]);
    RegAlloc::Realize(Wvalue);

    // TODO: Detect if Gpr vs Fpr is more appropriate

    code.STR(Wvalue, Xstate, offsetof(A32JitState, regs) + sizeof(u32) * static_cast<size_t>(reg));
}

template<>
void EmitIR<IR::Opcode::A32SetExtendedRegister32>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    const A32::ExtReg reg = inst->GetArg(0).GetA32ExtRegRef();
    ASSERT(A32::IsSingleExtReg(reg));
    const size_t index = static_cast<size_t>(reg) - static_cast<size_t>(A32::ExtReg::S0);

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.reg_alloc.PinsGuestFpRegister(index)) {
        ctx.reg_alloc.WriteGuestFpRegister(index, args[1]);
        return;
    }

    if (ctx.conf.fp_registers_through_general && (args[1].IsImmediate() || args[1].IsInGpr())) {
        // It is in a general register (it came from memory or from a core register): stored
        // from there
        auto Wvalue = ctx.reg_alloc.ReadW(args[1]);
        RegAlloc::Realize(Wvalue);
        code.STR(Wvalue, Xstate, offsetof(A32JitState, ext_regs) + sizeof(u32) * index);
        return;
    }

    auto Svalue = ctx.reg_alloc.ReadS(args[1]);
    RegAlloc::Realize(Svalue);

    // TODO: Detect if Gpr vs Fpr is more appropriate

    code.STR(Svalue, Xstate, offsetof(A32JitState, ext_regs) + sizeof(u32) * index);
}

template<>
void EmitIR<IR::Opcode::A32SetExtendedRegister64>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    const A32::ExtReg reg = inst->GetArg(0).GetA32ExtRegRef();
    ASSERT(A32::IsDoubleExtReg(reg));
    const size_t index = static_cast<size_t>(reg) - static_cast<size_t>(A32::ExtReg::D0);

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.reg_alloc.PinsGuestFpRegister(index * 2 + 1)) {
        const oaknut::SReg Slow{PINNED_GUEST_FPR_FIRST + static_cast<int>(index * 2)};
        const oaknut::SReg Shigh{PINNED_GUEST_FPR_FIRST + static_cast<int>(index * 2) + 1};
        if (args[1].IsImmediate() || args[1].IsInGpr()) {
            auto Xvalue = ctx.reg_alloc.ReadX(args[1]);
            RegAlloc::Realize(Xvalue);
            ctx.reg_alloc.MoveOutOfGuestFpRegister(index * 2);
            ctx.reg_alloc.MoveOutOfGuestFpRegister(index * 2 + 1);
            code.FMOV(Slow, Xvalue->toW());
            code.LSR(Xscratch0, Xvalue, 32);
            code.FMOV(Shigh, Wscratch0);
        } else {
            auto Dvalue = ctx.reg_alloc.ReadD(args[1]);
            RegAlloc::Realize(Dvalue);
            ctx.reg_alloc.MoveOutOfGuestFpRegister(index * 2);
            ctx.reg_alloc.MoveOutOfGuestFpRegister(index * 2 + 1);
            code.FMOV(Slow, Dvalue->toS());
            code.MOV(Shigh, Dvalue->toQ().Selem()[1]);
        }
        return;
    }

    if (ctx.conf.fp_registers_through_general && (args[1].IsImmediate() || args[1].IsInGpr())) {
        auto Xvalue = ctx.reg_alloc.ReadX(args[1]);
        RegAlloc::Realize(Xvalue);
        code.STR(Xvalue, Xstate, offsetof(A32JitState, ext_regs) + 2 * sizeof(u32) * index);
        return;
    }

    auto Dvalue = ctx.reg_alloc.ReadD(args[1]);
    RegAlloc::Realize(Dvalue);

    // TODO: Detect if Gpr vs Fpr is more appropriate

    code.STR(Dvalue, Xstate, offsetof(A32JitState, ext_regs) + 2 * sizeof(u32) * index);
}

template<>
void EmitIR<IR::Opcode::A32SetVector>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    const A32::ExtReg reg = inst->GetArg(0).GetA32ExtRegRef();
    ASSERT(A32::IsDoubleExtReg(reg) || A32::IsQuadExtReg(reg));
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (A32::IsDoubleExtReg(reg)) {
        const size_t index = static_cast<size_t>(reg) - static_cast<size_t>(A32::ExtReg::D0);
        auto Dvalue = ctx.reg_alloc.ReadD(args[1]);
        RegAlloc::Realize(Dvalue);
        code.STR(Dvalue, Xstate, offsetof(A32JitState, ext_regs) + sizeof(u64) * index);
        for (size_t s = index * 2; s < index * 2 + 2; s++) {
            if (ctx.reg_alloc.PinsGuestFpRegister(s)) {
                ctx.reg_alloc.MoveOutOfGuestFpRegister(s);
            }
        }
        EmitPinnedFpFromState(code, ctx, index * 2, 2);
    } else {
        const size_t index = static_cast<size_t>(reg) - static_cast<size_t>(A32::ExtReg::Q0);
        auto Qvalue = ctx.reg_alloc.ReadQ(args[1]);
        RegAlloc::Realize(Qvalue);
        code.STR(Qvalue, Xstate, offsetof(A32JitState, ext_regs) + 2 * sizeof(u64) * index);
        for (size_t s = index * 4; s < index * 4 + 4; s++) {
            if (ctx.reg_alloc.PinsGuestFpRegister(s)) {
                ctx.reg_alloc.MoveOutOfGuestFpRegister(s);
            }
        }
        EmitPinnedFpFromState(code, ctx, index * 4, 4);
    }
}

template<>
void EmitIR<IR::Opcode::A32GetCpsr>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto Wcpsr = ctx.reg_alloc.WriteW(inst);
    RegAlloc::Realize(Wcpsr);

    static_assert(offsetof(A32JitState, cpsr_nzcv) + sizeof(u32) == offsetof(A32JitState, cpsr_q));

    if (ctx.conf.guest_flags_in_host) {
        ctx.reg_alloc.GuestFlagsToRegister();
        code.LDR(Wscratch1, Xstate, offsetof(A32JitState, cpsr_q));
        code.LDR(Wcpsr, Xstate, offsetof(A32JitState, cpsr_jaifm));
        code.ORR(Wcpsr, Wcpsr, Wguestflags);
        code.ORR(Wcpsr, Wcpsr, Wscratch1);
    } else {
        code.LDP(Wscratch0, Wscratch1, Xstate, offsetof(A32JitState, cpsr_nzcv));
        code.LDR(Wcpsr, Xstate, offsetof(A32JitState, cpsr_jaifm));
        code.ORR(Wcpsr, Wcpsr, Wscratch0);
        code.ORR(Wcpsr, Wcpsr, Wscratch1);
    }

    code.LDR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_ge));
    code.AND(Wscratch0, Wscratch0, 0x80808080);
    code.MOV(Wscratch1, 0x00204081);
    code.MUL(Wscratch0, Wscratch0, Wscratch1);
    code.AND(Wscratch0, Wscratch0, 0xf0000000);
    code.ORR(Wcpsr, Wcpsr, Wscratch0, LSR, 12);

    code.LDR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));
    code.AND(Wscratch0, Wscratch0, 0b11);
    // 9 8 7 6 5
    //       E T
    code.ORR(Wscratch0, Wscratch0, Wscratch0, LSL, 3);
    code.AND(Wscratch0, Wscratch0, 0x11111111);
    code.ORR(Wcpsr, Wcpsr, Wscratch0, LSL, 5);
}

template<>
void EmitIR<IR::Opcode::A32SetCpsr>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Wcpsr = ctx.reg_alloc.ReadW(args[0]);
    RegAlloc::Realize(Wcpsr);

    // NZCV, Q flags
    static_assert(offsetof(A32JitState, cpsr_nzcv) + sizeof(u32) == offsetof(A32JitState, cpsr_q));
    if (ctx.conf.guest_flags_in_host) {
        code.AND(Wguestflags, Wcpsr, 0xF0000000);
        code.AND(Wscratch1, Wcpsr, 1 << 27);
        code.STR(Wscratch1, Xstate, offsetof(A32JitState, cpsr_q));
        ctx.reg_alloc.RegisterHoldsGuestFlags();
    } else {
        code.AND(Wscratch0, Wcpsr, 0xF0000000);
        code.AND(Wscratch1, Wcpsr, 1 << 27);
        code.STP(Wscratch0, Wscratch1, Xstate, offsetof(A32JitState, cpsr_nzcv));
    }

    // GE flags
    // this does the following:
    // cpsr_ge |= mcl::bit::get_bit<19>(cpsr) ? 0xFF000000 : 0;
    // cpsr_ge |= mcl::bit::get_bit<18>(cpsr) ? 0x00FF0000 : 0;
    // cpsr_ge |= mcl::bit::get_bit<17>(cpsr) ? 0x0000FF00 : 0;
    // cpsr_ge |= mcl::bit::get_bit<16>(cpsr) ? 0x000000FF : 0;
    code.UBFX(Wscratch0, Wcpsr, 16, 4);
    code.MOV(Wscratch1, 0x00204081);
    code.MUL(Wscratch0, Wscratch0, Wscratch1);
    code.AND(Wscratch0, Wscratch0, 0x01010101);
    code.LSL(Wscratch1, Wscratch0, 8);
    code.SUB(Wscratch0, Wscratch1, Wscratch0);

    // Other flags
    code.MOV(Wscratch1, 0x010001DF);
    code.AND(Wscratch1, Wcpsr, Wscratch1);

    static_assert(offsetof(A32JitState, cpsr_jaifm) + sizeof(u32) == offsetof(A32JitState, cpsr_ge));
    code.STP(Wscratch1, Wscratch0, Xstate, offsetof(A32JitState, cpsr_jaifm));

    // IT state
    code.AND(Wscratch0, Wcpsr, 0xFC00);
    code.LSR(Wscratch1, Wcpsr, 17);
    code.AND(Wscratch1, Wscratch1, 0x300);
    code.ORR(Wscratch0, Wscratch0, Wscratch1);

    // E flag, T flag
    code.LSR(Wscratch1, Wcpsr, 8);
    code.AND(Wscratch1, Wscratch1, 0x2);
    code.ORR(Wscratch0, Wscratch0, Wscratch1);
    code.LDR(Wscratch1, Xstate, offsetof(A32JitState, upper_location_descriptor));
    code.BFXIL(Wscratch0, Wcpsr, 5, 1);
    code.AND(Wscratch1, Wscratch1, 0xFFFF0000);
    code.ORR(Wscratch0, Wscratch0, Wscratch1);
    code.STR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));
}

/// All four of the guest's flags from a value: nothing to do where it is what the host's
/// flags hold, which is the case right after the instruction that computed it.
static void EmitSetGuestFlags(oaknut::CodeGenerator& code, EmitContext& ctx, Argument& value) {
    if (value.IsImmediate()) {
        code.MOV(Wguestflags, value.GetImmediateU32());
        ctx.reg_alloc.RegisterHoldsGuestFlags();
        return;
    }
    if (ctx.reg_alloc.IsInHostFlags(value)) {
        ctx.reg_alloc.HostFlagsAreGuestFlags();
        return;
    }
    auto Wnzcv = ctx.reg_alloc.ReadW(value);
    RegAlloc::Realize(Wnzcv);
    if (ctx.reg_alloc.HostFlagsFree()) {
        code.MSR(oaknut::SystemReg::NZCV, Wnzcv->toX());
        ctx.reg_alloc.HostFlagsAreGuestFlags();
    } else {
        code.MOV(Wguestflags, *Wnzcv);
        ctx.reg_alloc.RegisterHoldsGuestFlags();
    }
}

template<>
void EmitIR<IR::Opcode::A32SetCpsrNZCV>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.conf.guest_flags_in_host) {
        EmitSetGuestFlags(code, ctx, args[0]);
        return;
    }

    auto Wnzcv = ctx.reg_alloc.ReadW(args[0]);
    RegAlloc::Realize(Wnzcv);

    code.STR(Wnzcv, Xstate, offsetof(A32JitState, cpsr_nzcv));
}

template<>
void EmitIR<IR::Opcode::A32SetCpsrNZCVRaw>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.conf.guest_flags_in_host) {
        EmitSetGuestFlags(code, ctx, args[0]);
        return;
    }

    auto Wnzcv = ctx.reg_alloc.ReadW(args[0]);
    RegAlloc::Realize(Wnzcv);

    code.STR(Wnzcv, Xstate, offsetof(A32JitState, cpsr_nzcv));
}

template<>
void EmitIR<IR::Opcode::A32SetCpsrNZCVQ>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Wnzcv = ctx.reg_alloc.ReadW(args[0]);
    RegAlloc::Realize(Wnzcv);

    static_assert(offsetof(A32JitState, cpsr_nzcv) + sizeof(u32) == offsetof(A32JitState, cpsr_q));

    if (ctx.conf.guest_flags_in_host) {
        code.AND(Wguestflags, Wnzcv, 0xf000'0000);
        code.AND(Wscratch1, Wnzcv, 0x0800'0000);
        code.STR(Wscratch1, Xstate, offsetof(A32JitState, cpsr_q));
        ctx.reg_alloc.RegisterHoldsGuestFlags();
        return;
    }

    code.AND(Wscratch0, Wnzcv, 0xf000'0000);
    code.AND(Wscratch1, Wnzcv, 0x0800'0000);
    code.STP(Wscratch0, Wscratch1, Xstate, offsetof(A32JitState, cpsr_nzcv));
}

template<>
void EmitIR<IR::Opcode::A32SetCpsrNZ>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.conf.guest_flags_in_host && ctx.reg_alloc.IsInHostFlags(args[0]) && ctx.reg_alloc.HostFlagsValueEndsHere()) {
        // N and Z were just computed in the host's flags and what the guest's flags were is
        // in the register (it was put there before): C and V, and the unused bits below
        // them, are taken from there and the host's flags are the guest's again
        ctx.reg_alloc.GuestFlagsToRegister();
        code.MRS(Xscratch0, oaknut::SystemReg::NZCV);
        code.BFXIL(Xscratch0, Xguestflags, 0, 30);
        code.MSR(oaknut::SystemReg::NZCV, Xscratch0);
        ctx.reg_alloc.HostFlagsAreGuestFlags();
        return;
    }

    auto Wnz = ctx.reg_alloc.ReadW(args[0]);
    RegAlloc::Realize(Wnz);

    if (ctx.conf.guest_flags_in_host) {
        // C and V stay: what the guest's flags were is in the register (it was put there
        // before the host's flags were used to compute N and Z)
        ctx.reg_alloc.GuestFlagsToRegister();
        code.AND(Wguestflags, Wguestflags, 0x30000000);
        code.ORR(Wguestflags, Wguestflags, Wnz);
        ctx.reg_alloc.RegisterHoldsGuestFlags();
        return;
    }

    // TODO: Track latent value

    code.LDR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
    code.AND(Wscratch0, Wscratch0, 0x30000000);
    code.ORR(Wscratch0, Wscratch0, Wnz);
    code.STR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
}

template<>
void EmitIR<IR::Opcode::A32SetCpsrNZC>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.conf.guest_flags_in_host) {
        // V stays, see A32SetCpsrNZ. N and Z are bits 31 and 30 of their value (nothing else
        // is set in it), the carry is bit 29 of its value. An immediate in the place of N and
        // Z is the mark that they are set anew before anything looks at them.
        ctx.reg_alloc.GuestFlagsToRegister();
        code.AND(Wguestflags, Wguestflags, 0x10000000);
        if (!args[0].IsImmediate()) {
            auto Wnz = ctx.reg_alloc.ReadW(args[0]);
            RegAlloc::Realize(Wnz);
            code.ORR(Wguestflags, Wguestflags, Wnz);
        }
        if (args[1].IsImmediate()) {
            if (args[1].GetImmediateU1()) {
                code.ORR(Wguestflags, Wguestflags, 0x2000'0000);
            }
        } else {
            auto Wc = ctx.reg_alloc.ReadW(args[1]);
            RegAlloc::Realize(Wc);
            code.ORR(Wguestflags, Wguestflags, Wc);
        }
        ctx.reg_alloc.RegisterHoldsGuestFlags();
        return;
    }

    // TODO: Track latent value

    if (args[0].IsImmediate()) {
        if (args[1].IsImmediate()) {
            const u32 carry = args[1].GetImmediateU1() ? 0x2000'0000 : 0;

            code.LDR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
            code.AND(Wscratch0, Wscratch0, 0x10000000);
            if (carry) {
                code.ORR(Wscratch0, Wscratch0, carry);
            }
            code.STR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
        } else {
            auto Wc = ctx.reg_alloc.ReadW(args[1]);
            RegAlloc::Realize(Wc);

            code.LDR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
            code.AND(Wscratch0, Wscratch0, 0x10000000);
            code.ORR(Wscratch0, Wscratch0, Wc);
            code.STR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
        }
    } else {
        if (args[1].IsImmediate()) {
            const u32 carry = args[1].GetImmediateU1() ? 0x2000'0000 : 0;
            auto Wnz = ctx.reg_alloc.ReadW(args[0]);
            RegAlloc::Realize(Wnz);

            code.LDR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
            code.AND(Wscratch0, Wscratch0, 0x10000000);
            code.ORR(Wscratch0, Wscratch0, Wnz);
            if (carry) {
                code.ORR(Wscratch0, Wscratch0, carry);
            }
            code.STR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
        } else {
            auto Wnz = ctx.reg_alloc.ReadW(args[0]);
            auto Wc = ctx.reg_alloc.ReadW(args[1]);
            RegAlloc::Realize(Wnz, Wc);

            code.LDR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
            code.AND(Wscratch0, Wscratch0, 0x10000000);
            code.ORR(Wscratch0, Wscratch0, Wnz);
            code.ORR(Wscratch0, Wscratch0, Wc);
            code.STR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
        }
    }
}

template<>
void EmitIR<IR::Opcode::A32GetCFlag>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto Wflag = ctx.reg_alloc.WriteW(inst);
    RegAlloc::Realize(Wflag);

    if (ctx.conf.guest_flags_in_host) {
        ctx.reg_alloc.GuestFlagsToRegister();
        code.AND(Wflag, Wguestflags, 1 << 29);
        return;
    }

    code.LDR(Wflag, Xstate, offsetof(A32JitState, cpsr_nzcv));
    code.AND(Wflag, Wflag, 1 << 29);
}

template<>
void EmitIR<IR::Opcode::A32OrQFlag>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Wflag = ctx.reg_alloc.ReadW(args[0]);
    RegAlloc::Realize(Wflag);

    code.LDR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_q));
    code.ORR(Wscratch0, Wscratch0, Wflag, LSL, 27);
    code.STR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_q));
}

template<>
void EmitIR<IR::Opcode::A32GetGEFlags>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto Snzcv = ctx.reg_alloc.WriteS(inst);
    RegAlloc::Realize(Snzcv);

    code.LDR(Snzcv, Xstate, offsetof(A32JitState, cpsr_ge));
}

template<>
void EmitIR<IR::Opcode::A32SetGEFlags>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    auto Snzcv = ctx.reg_alloc.ReadS(args[0]);
    RegAlloc::Realize(Snzcv);

    code.STR(Snzcv, Xstate, offsetof(A32JitState, cpsr_ge));
}

template<>
void EmitIR<IR::Opcode::A32SetGEFlagsCompressed>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Wge = ctx.reg_alloc.ReadW(args[0]);
    RegAlloc::Realize(Wge);

    code.LSR(Wscratch0, Wge, 16);
    code.MOV(Wscratch1, 0x00204081);
    code.MUL(Wscratch0, Wscratch0, Wscratch1);
    code.AND(Wscratch0, Wscratch0, 0x01010101);
    code.LSL(Wscratch1, Wscratch0, 8);
    code.SUB(Wscratch0, Wscratch1, Wscratch0);
    code.STR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_ge));
}

template<>
void EmitIR<IR::Opcode::A32BXWritePC>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    const u32 upper_without_t = (A32::LocationDescriptor{ctx.block.EndLocation()}.SetSingleStepping(false).UniqueHash() >> 32) & 0xFFFFFFFE;

    static_assert(offsetof(A32JitState, regs) + 16 * sizeof(u32) == offsetof(A32JitState, upper_location_descriptor));

    if (args[0].IsImmediate()) {
        const u32 new_pc = args[0].GetImmediateU32();
        const u32 mask = mcl::bit::get_bit<0>(new_pc) ? 0xFFFFFFFE : 0xFFFFFFFC;
        const u32 new_upper = upper_without_t | (mcl::bit::get_bit<0>(new_pc) ? 1 : 0);

        code.MOV(Xscratch0, (u64{new_upper} << 32) | (new_pc & mask));
        code.STUR(Xscratch0, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));
    } else {
        auto Wpc = ctx.reg_alloc.ReadW(args[0]);
        RegAlloc::Realize(Wpc);

        if (ctx.conf.guest_flags_in_host) {
            // The same without the host's flags: bit 0 says Thumb, which clears one low bit
            // of the address instead of two and goes into the location
            const auto any_target = [&code, upper_without_t](oaknut::WReg Wtarget) {
                code.AND(Wscratch0, Wtarget, 1);
                code.MOV(Wscratch1, 3);
                code.SUB(Wscratch1, Wscratch1, Wscratch0, LSL, 1);
                code.BIC(Wscratch1, Wtarget, Wscratch1);
                code.MOV(Wscratch2, upper_without_t);
                code.ADD(Wscratch0, Wscratch2, Wscratch0);
                code.STP(Wscratch1, Wscratch0, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));
            };

            // From ARM code to ARM code, which nearly every return is: the upper half of the
            // location stays what the state holds since this block was entered (nothing in the
            // block has written it and the block does not end in another one), so the address
            // alone is stored. A target in Thumb takes the long way, out of line.
            const auto upper_of = [](const IR::LocationDescriptor& desc) {
                return static_cast<u32>(A32::LocationDescriptor{desc}.SetSingleStepping(false).UniqueHash() >> 32);
            };
            bool upper_stays = !A32::LocationDescriptor{ctx.block.Location()}.TFlag() && upper_of(ctx.block.Location()) == upper_of(ctx.block.EndLocation());
            for (const auto& other : ctx.block) {
                const IR::Opcode op = other.GetOpcode();
                upper_stays &= op != IR::Opcode::A32SetFpscr && op != IR::Opcode::A32SetCpsr;
            }
            if (upper_stays) {
                SharedLabel to_thumb = GenSharedLabel(), done = GenSharedLabel();
                code.TBNZ(Wpc, 0, *to_thumb);
                code.AND(Wscratch0, Wpc, 0xFFFFFFFC);
                code.STR(Wscratch0, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));
                code.l(*done);
                ctx.deferred_emits.emplace_back([&code, any_target, Wtarget = *Wpc, to_thumb, done] {
                    code.l(*to_thumb);
                    any_target(Wtarget);
                    code.B(*done);
                });
                return;
            }

            any_target(*Wpc);
            return;
        }

        ctx.reg_alloc.SpillFlags();

        code.ANDS(Wscratch0, Wpc, 1);
        code.MOV(Wscratch1, 3);
        code.CSEL(Wscratch1, Wscratch0, Wscratch1, NE);
        code.BIC(Wscratch1, Wpc, Wscratch1);
        code.MOV(Wscratch0, upper_without_t);
        code.CINC(Wscratch0, Wscratch0, NE);
        code.STP(Wscratch1, Wscratch0, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));
    }
}

// A conditional instruction inside a block: a branch over its code where the condition does
// not hold. Nothing of the block is in a register across either end (the passes do not carry a
// register's or a flag's value over them, see Inst::ReadsFromCoreRegister), so the two ways to
// the end leave the allocator in the same state; what else it keeps track of is settled here.
template<>
void EmitIR<IR::Opcode::A32CondBegin>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    ASSERT(ctx.conf.guest_flags_in_host);
    const IR::Cond cond = inst->GetArg(0).GetCond();

    ctx.reg_alloc.AssertNoMoreUses();
    ctx.fpsr.SettleBeforeJoin();
    ctx.reg_alloc.GuestFlagsToHost();

    SharedLabel end = GenSharedLabel();
    ctx.skipped_region_ends.push_back(end);
    // The inverse of a condition is the condition with its lowest bit flipped
    code.B(static_cast<oaknut::Cond>(static_cast<u8>(cond) ^ 1), *end);
}

template<>
void EmitIR<IR::Opcode::A32CondEnd>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst*) {
    ASSERT(!ctx.skipped_region_ends.empty());

    ctx.reg_alloc.AssertNoMoreUses();
    ctx.fpsr.SettleBeforeJoin();
    ctx.reg_alloc.GuestFlagsToHost();
    ctx.reg_alloc.GuestFlagsRegisterUnknown();

    code.l(*ctx.skipped_region_ends.back());
    ctx.skipped_region_ends.pop_back();
}

template<>
void EmitIR<IR::Opcode::A32CondExit>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    ASSERT(ctx.conf.guest_flags_in_host);
    const IR::Cond cond = inst->GetArg(0).GetCond();
    const IR::LocationDescriptor target{inst->GetArg(1).GetU64()};
    const u64 cycles = inst->GetArg(2).GetU64();

    // The way out finds the guest's state as the end of a block leaves it: the registers are
    // in theirs at any time, the flags have to be in the host's (the test needs them there in
    // any case), the floating point status has to be settled.
    ctx.fpsr.SettleBeforeJoin();
    ctx.reg_alloc.GuestFlagsToHost();

    // The state's word of the location is the one the block began with, unless something
    // before this has written it
    bool location_written = false;
    for (const auto& other : ctx.block) {
        if (&other == inst) {
            break;
        }
        const IR::Opcode op = other.GetOpcode();
        location_written |= op == IR::Opcode::A32UpdateUpperLocationDescriptor || op == IR::Opcode::A32BXWritePC || op == IR::Opcode::A32SetFpscr || op == IR::Opcode::A32SetCpsr;
    }

    SharedLabel leave = GenSharedLabel();
    code.B(static_cast<oaknut::Cond>(cond), *leave);

    ctx.deferred_emits.emplace_back([&code, &ctx, leave, target, cycles, location_written] {
        code.l(*leave);
        if (ctx.conf.enable_cycle_counting && cycles != 0) {
            if (oaknut::AddSubImm::is_valid(cycles)) {
                code.SUB(Xticks, Xticks, cycles);
            } else {
                code.MOV(Xscratch1, cycles);
                code.SUB(Xticks, Xticks, Xscratch1);
            }
        }
        if (location_written) {
            const u32 mask = ~u32(ctx.conf.always_little_endian ? 0x2 : 0);
            const u32 upper = static_cast<u32>(A32::LocationDescriptor{target}.SetSingleStepping(false).UniqueHash() >> 32) & mask;
            code.MOV(Wscratch0, upper);
            code.STR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));
        }
        EmitA32Terminal(code, ctx, IR::Term::LinkBlock{target}, location_written ? target : ctx.block.Location(), false);
    });
}

template<>
void EmitIR<IR::Opcode::A32UpdateUpperLocationDescriptor>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst*) {
    for (auto& inst : ctx.block) {
        if (inst.GetOpcode() == IR::Opcode::A32BXWritePC) {
            return;
        }
    }
    EmitSetUpperLocationDescriptor(code, ctx, ctx.block.EndLocation(), ctx.block.Location());
}

template<>
void EmitIR<IR::Opcode::A32CallSupervisor>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.PrepareForCall();

    if (ctx.conf.enable_cycle_counting) {
        code.LDR(X1, SP, offsetof(StackLayout, cycles_to_run));
        code.SUB(X1, X1, Xticks);
        if (ctx.conf.pin_guest_registers) {
            code.SUB(X1, X1, 1);
        }
        EmitRelocation(code, ctx, LinkTarget::AddTicks);
    }

    code.MOV(W1, args[0].GetImmediateU32());
    EmitRelocation(code, ctx, LinkTarget::CallSVC);

    if (ctx.conf.enable_cycle_counting) {
        EmitRelocation(code, ctx, LinkTarget::GetTicksRemaining);
        code.STR(X0, SP, offsetof(StackLayout, cycles_to_run));
        if (ctx.conf.pin_guest_registers) {
            code.SUB(Xticks, X0, 1);
        } else {
            code.MOV(Xticks, X0);
        }
    }
}

template<>
void EmitIR<IR::Opcode::A32ExceptionRaised>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ctx.reg_alloc.PrepareForCall();

    if (ctx.conf.enable_cycle_counting) {
        code.LDR(X1, SP, offsetof(StackLayout, cycles_to_run));
        code.SUB(X1, X1, Xticks);
        if (ctx.conf.pin_guest_registers) {
            code.SUB(X1, X1, 1);
        }
        EmitRelocation(code, ctx, LinkTarget::AddTicks);
    }

    code.MOV(W1, args[0].GetImmediateU32());
    code.MOV(W2, args[1].GetImmediateU32());
    EmitRelocation(code, ctx, LinkTarget::ExceptionRaised);

    if (ctx.conf.enable_cycle_counting) {
        EmitRelocation(code, ctx, LinkTarget::GetTicksRemaining);
        code.STR(X0, SP, offsetof(StackLayout, cycles_to_run));
        if (ctx.conf.pin_guest_registers) {
            code.SUB(Xticks, X0, 1);
        } else {
            code.MOV(Xticks, X0);
        }
    }
}

template<>
void EmitIR<IR::Opcode::A32DataSynchronizationBarrier>(oaknut::CodeGenerator& code, EmitContext&, IR::Inst*) {
    code.DSB(oaknut::BarrierOp::SY);
}

template<>
void EmitIR<IR::Opcode::A32DataMemoryBarrier>(oaknut::CodeGenerator& code, EmitContext&, IR::Inst*) {
    code.DMB(oaknut::BarrierOp::SY);
}

template<>
void EmitIR<IR::Opcode::A32InstructionSynchronizationBarrier>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst*) {
    if (!ctx.conf.hook_isb) {
        return;
    }

    ctx.reg_alloc.PrepareForCall();
    EmitRelocation(code, ctx, LinkTarget::InstructionSynchronizationBarrierRaised);
}

template<>
void EmitIR<IR::Opcode::A32GetFpscr>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto Wfpscr = ctx.reg_alloc.WriteW(inst);
    RegAlloc::Realize(Wfpscr);
    ctx.fpsr.Spill();

    static_assert(offsetof(A32JitState, fpsr) + sizeof(u32) == offsetof(A32JitState, fpsr_nzcv));

    code.LDR(Wfpscr, Xstate, offsetof(A32JitState, upper_location_descriptor));
    code.LDP(Wscratch0, Wscratch1, Xstate, offsetof(A32JitState, fpsr));
    code.AND(Wfpscr, Wfpscr, 0xffff'0000);
    code.ORR(Wscratch0, Wscratch0, Wscratch1);
    code.ORR(Wfpscr, Wfpscr, Wscratch0);
}

template<>
void EmitIR<IR::Opcode::A32SetFpscr>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    auto Wfpscr = ctx.reg_alloc.ReadW(args[0]);
    RegAlloc::Realize(Wfpscr);
    ctx.fpsr.Overwrite();

    static_assert(offsetof(A32JitState, fpsr) + sizeof(u32) == offsetof(A32JitState, fpsr_nzcv));

    code.LDR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));
    code.MOV(Wscratch1, 0x07f7'0000);
    code.AND(Wscratch1, Wfpscr, Wscratch1);
    code.AND(Wscratch0, Wscratch0, 0x0000'ffff);
    code.ORR(Wscratch0, Wscratch0, Wscratch1);
    code.STR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));

    code.MOV(Wscratch0, 0x0800'009f);
    code.AND(Wscratch0, Wfpscr, Wscratch0);
    code.AND(Wscratch1, Wfpscr, 0xf000'0000);
    code.STP(Wscratch0, Wscratch1, Xstate, offsetof(A32JitState, fpsr));
}

template<>
void EmitIR<IR::Opcode::A32GetFpscrNZCV>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto Wnzcv = ctx.reg_alloc.WriteW(inst);
    RegAlloc::Realize(Wnzcv);

    code.LDR(Wnzcv, Xstate, offsetof(A32JitState, fpsr_nzcv));
}

template<>
void EmitIR<IR::Opcode::A32SetFpscrNZCV>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.conf.guest_flags_in_host && ctx.reg_alloc.IsInHostFlags(args[0])) {
        // They stay in the host's flags, where the instruction that usually follows (the
        // flags of the comparison into the guest's own) finds them
        code.MRS(Xscratch0, oaknut::SystemReg::NZCV);
        code.STR(Wscratch0, Xstate, offsetof(A32JitState, fpsr_nzcv));
        return;
    }

    auto Wnzcv = ctx.reg_alloc.ReadW(args[0]);
    RegAlloc::Realize(Wnzcv);

    code.STR(Wnzcv, Xstate, offsetof(A32JitState, fpsr_nzcv));
}

}  // namespace Dynarmic::Backend::Arm64
