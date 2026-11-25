/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/emit_arm64.h"

#include <array>
#include <unordered_set>

#include <oaknut/oaknut.hpp>

#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/emit_context.h"
#include "dynarmic/backend/arm64/fpsr_manager.h"
#include "dynarmic/backend/arm64/reg_alloc.h"
#include "dynarmic/backend/arm64/verbose_debugging_output.h"
#include "dynarmic/frontend/A32/a32_types.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::Backend::Arm64 {

using namespace oaknut::util;

template<>
void EmitIR<IR::Opcode::Void>(oaknut::CodeGenerator&, EmitContext&, IR::Inst*) {}

template<>
void EmitIR<IR::Opcode::Identity>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    ctx.reg_alloc.DefineAsExisting(inst, args[0]);
}

template<>
void EmitIR<IR::Opcode::Breakpoint>(oaknut::CodeGenerator& code, EmitContext&, IR::Inst*) {
    code.BRK(0);
}

template<>
void EmitIR<IR::Opcode::CallHostFunction>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    ctx.reg_alloc.PrepareForCall(args[1], args[2], args[3]);
    code.MOV(Xscratch0, args[0].GetImmediateU64());
    code.BLR(Xscratch0);
}

template<>
void EmitIR<IR::Opcode::PushRSB>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    if (!ctx.conf.HasOptimization(OptimizationFlag::ReturnStackBuffer) || ctx.conf.look_up_blocks_in_place) {
        return;
    }

    auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(args[0].IsImmediate());
    const IR::LocationDescriptor target{args[0].GetImmediateU64()};

    code.LDR(Wscratch2, SP, offsetof(StackLayout, rsb_ptr));
    code.ADD(Wscratch2, Wscratch2, sizeof(RSBEntry));
    code.AND(Wscratch2, Wscratch2, RSBIndexMask);
    code.STR(Wscratch2, SP, offsetof(StackLayout, rsb_ptr));
    code.ADD(Xscratch2, SP, Xscratch2);

    code.MOV(Xscratch0, target.Value());
    EmitBlockLinkRelocation(code, ctx, target, BlockRelocationType::MoveToScratch1);
    code.STP(Xscratch0, Xscratch1, Xscratch2, offsetof(StackLayout, rsb));
}

template<>
void EmitIR<IR::Opcode::GetCarryFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetOverflowFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetGEFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetNZCVFromOp>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.reg_alloc.WasValueDefined(inst)) {
        return;
    }

    switch (args[0].GetType()) {
    case IR::Type::U32: {
        auto Wvalue = ctx.reg_alloc.ReadW(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Wvalue, flags);

        code.TST(*Wvalue, Wvalue);
        break;
    }
    case IR::Type::U64: {
        auto Xvalue = ctx.reg_alloc.ReadX(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Xvalue, flags);

        code.TST(*Xvalue, Xvalue);
        break;
    }
    default:
        ASSERT_FALSE("Invalid type for GetNZCVFromOp");
        break;
    }
}

template<>
void EmitIR<IR::Opcode::GetNZFromOp>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    if (ctx.reg_alloc.WasValueDefined(inst)) {
        return;
    }

    switch (args[0].GetType()) {
    case IR::Type::U32: {
        auto Wvalue = ctx.reg_alloc.ReadW(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Wvalue, flags);

        code.TST(*Wvalue, *Wvalue);
        break;
    }
    case IR::Type::U64: {
        auto Xvalue = ctx.reg_alloc.ReadX(args[0]);
        auto flags = ctx.reg_alloc.WriteFlags(inst);
        RegAlloc::Realize(Xvalue, flags);

        code.TST(*Xvalue, *Xvalue);
        break;
    }
    default:
        ASSERT_FALSE("Invalid type for GetNZFromOp");
        break;
    }
}

template<>
void EmitIR<IR::Opcode::GetUpperFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetLowerFromOp>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    [[maybe_unused]] auto args = ctx.reg_alloc.GetArgumentInfo(inst);
    ASSERT(ctx.reg_alloc.WasValueDefined(inst));
}

template<>
void EmitIR<IR::Opcode::GetCFlagFromNZCV>(oaknut::CodeGenerator& code, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    auto Wc = ctx.reg_alloc.WriteW(inst);
    auto Wnzcv = ctx.reg_alloc.ReadW(args[0]);
    RegAlloc::Realize(Wc, Wnzcv);

    code.AND(Wc, Wnzcv, 1 << 29);
}

template<>
void EmitIR<IR::Opcode::NZCVFromPackedFlags>(oaknut::CodeGenerator&, EmitContext& ctx, IR::Inst* inst) {
    auto args = ctx.reg_alloc.GetArgumentInfo(inst);

    ctx.reg_alloc.DefineAsExisting(inst, args[0]);
}

static void EmitAddCycles(oaknut::CodeGenerator& code, EmitContext& ctx, size_t cycles_to_add) {
    if (!ctx.conf.enable_cycle_counting) {
        return;
    }
    if (cycles_to_add == 0) {
        return;
    }

    if (oaknut::AddSubImm::is_valid(cycles_to_add)) {
        code.SUB(Xticks, Xticks, cycles_to_add);
    } else {
        code.MOV(Xscratch1, cycles_to_add);
        code.SUB(Xticks, Xticks, Xscratch1);
    }
}

EmittedBlockInfo EmitArm64(oaknut::CodeGenerator& code, IR::Block& block, const EmitConfig& conf, FastmemManager& fastmem_manager) {
    if (conf.very_verbose_debugging_output) {
        std::puts(IR::DumpBlock(block).c_str());
    }

    EmittedBlockInfo ebi;

    FpsrManager fpsr_manager{code, conf.state_fpsr_offset, conf.guest_fp_status_in_host};
    RegAlloc reg_alloc{code, fpsr_manager, !conf.pin_guest_registers ? GPR_ORDER : conf.guest_flags_in_host ? GPR_ORDER_PINNED_FLAGS
                                                                                                            : GPR_ORDER_PINNED,
                       !conf.pin_guest_fp_registers ? FPR_ORDER : conf.pinned_guest_fp_count > PINNED_GUEST_FPR_COUNT ? FPR_ORDER_PINNED_MORE
                                                                                                                    : FPR_ORDER_PINNED};
    if (conf.pin_guest_fp_registers) {
        reg_alloc.PinGuestFpRegisters(conf.state_ext_regs_offset, conf.pinned_guest_fp_count);
        if (conf.write_into_guest_registers) {
            reg_alloc.PlanGuestFpRegisterWrites(block);
        }
    }
    if (conf.pin_guest_registers) {
        reg_alloc.PinGuestRegisters(conf.state_regs_offset);
        if (conf.write_into_guest_registers) {
            reg_alloc.PlanGuestRegisterWrites(block);
        }
        if (conf.guest_flags_in_host) {
            reg_alloc.KeepGuestFlagsInHost(conf.state_nzcv_offset, block);
        }
    }
    EmitContext ctx{block, reg_alloc, conf, ebi, fpsr_manager, fastmem_manager, {}};

    if (conf.fp_registers_through_general) {
        // A read of a floating point register is taken into a general register when every
        // use of it is one that wants it there
        std::unordered_set<const IR::Inst*> computed_with;
        for (const auto& inst : block) {
            const IR::Opcode op = inst.GetOpcode();
            for (size_t i = 0; i < inst.NumArgs(); i++) {
                const IR::Value arg = inst.GetArg(i);
                if (arg.IsImmediate()) {
                    continue;
                }
                const IR::Inst* const from = arg.GetInst();
                if (from->GetOpcode() != IR::Opcode::A32GetExtendedRegister32 && from->GetOpcode() != IR::Opcode::A32GetExtendedRegister64) {
                    continue;
                }
                if (conf.pin_guest_fp_registers && from->GetOpcode() == IR::Opcode::A32GetExtendedRegister32 && static_cast<size_t>(from->GetArg(0).GetA32ExtRegRef()) - static_cast<size_t>(A32::ExtReg::S0) < conf.pinned_guest_fp_count) {
                    // A pinned one is in a register already, and stores are made from there
                    computed_with.insert(from);
                    continue;
                }
                const bool wants_general = ((op == IR::Opcode::A32WriteMemory32 || op == IR::Opcode::A32WriteMemory64) && i == 2)
                                        || ((op == IR::Opcode::A32SetRegister || op == IR::Opcode::A32SetExtendedRegister32 || op == IR::Opcode::A32SetExtendedRegister64) && i == 1)
                                        || ((op == IR::Opcode::LeastSignificantWord || op == IR::Opcode::MostSignificantWord) && i == 0);
                if (!wants_general) {
                    computed_with.insert(from);
                }
            }
        }
        for (const auto& inst : block) {
            const IR::Opcode op = inst.GetOpcode();
            if ((op == IR::Opcode::A32GetExtendedRegister32 || op == IR::Opcode::A32GetExtendedRegister64) && !computed_with.contains(&inst)) {
                ctx.fp_register_reads_into_general.insert(&inst);
            }
        }
    }

    ebi.entry_point = code.xptr<CodePtr>();

    if (ctx.block.GetCondition() == IR::Cond::AL) {
        ASSERT(!ctx.block.HasConditionFailedLocation());
    } else {
        ASSERT(ctx.block.HasConditionFailedLocation());
        oaknut::Label pass;

        pass = conf.emit_cond(code, ctx, ctx.block.GetCondition());
        EmitAddCycles(code, ctx, ctx.block.ConditionFailedCycleCount());
        conf.emit_condition_failed_terminal(code, ctx);

        code.l(pass);
    }

    if (conf.tagged_registers) {
        // Values here are the guest's registers as 64-bit registers with nothing above the
        // word
        u32 cleaned = 0;
        for (const auto& inst : block) {
            if (inst.GetOpcode() != IR::Opcode::A32GetRegister) {
                continue;
            }
            const size_t reg = static_cast<size_t>(inst.GetArg(0).GetA32RegRef());
            if (reg < PINNED_GUEST_GPR_COUNT && !(cleaned >> reg & 1)) {
                cleaned |= 1u << reg;
                const oaknut::WReg Wreg{PINNED_GUEST_GPR[reg]};
                code.MOV(Wreg, Wreg);
            }
        }
    }

    for (auto iter = block.begin(); iter != block.end(); ++iter) {
        IR::Inst* inst = &*iter;
        reg_alloc.BeginInstruction(inst);

        switch (inst->GetOpcode()) {
#define OPCODE(name, type, ...)                    \
    case IR::Opcode::name:                         \
        EmitIR<IR::Opcode::name>(code, ctx, inst); \
        break;
#define A32OPC(name, type, ...)                         \
    case IR::Opcode::A32##name:                         \
        EmitIR<IR::Opcode::A32##name>(code, ctx, inst); \
        break;
#define A64OPC(name, type, ...)                         \
    case IR::Opcode::A64##name:                         \
        EmitIR<IR::Opcode::A64##name>(code, ctx, inst); \
        break;
#include "dynarmic/ir/opcodes.inc"
#undef OPCODE
#undef A32OPC
#undef A64OPC
        default:
            ASSERT_FALSE("Invalid opcode: {}", inst->GetOpcode());
            break;
        }

        reg_alloc.FinishInstruction();
        reg_alloc.UpdateAllUses();
        reg_alloc.AssertAllUnlocked();

        if (conf.very_verbose_debugging_output) {
            EmitVerboseDebuggingOutput(code, ctx);
        }
    }

    fpsr_manager.FinishBlock();

    reg_alloc.AssertNoMoreUses();

    if (conf.guest_flags_in_host) {
        // What comes next finds the guest's flags in the host's
        reg_alloc.BeginInstruction(nullptr);
        reg_alloc.GuestFlagsToHost();
    }

    if (conf.tagged_registers) {
        // What comes next finds the stack pointer as a host address
        const oaknut::XReg Xsp{PINNED_GUEST_GPR[13]};
        code.ADD(Xsp, Xfastmem, Xsp.toW(), oaknut::AddSubExt::UXTW);
    }
    if (conf.direct_bases) {
        EmitDirectBases(code);
    }

    EmitAddCycles(code, ctx, block.CycleCount());
    conf.emit_terminal(code, ctx);
    code.BRK(0);

    for (const auto& deferred_emit : ctx.deferred_emits) {
        deferred_emit();
    }
    code.BRK(0);

    ebi.size = code.xptr<CodePtr>() - ebi.entry_point;
    return ebi;
}

void WriteAbsolutePointer(u32* instructions, int reg_index, u64 pointer) {
    // MOVZ Xd, #imm16 followed by MOVK Xd, #imm16, LSL #16 / #32 / #48
    for (u32 part = 0; part < 4; part++) {
        const u32 opcode = part == 0 ? 0xD2800000 : 0xF2800000;
        const u32 imm16 = static_cast<u32>((pointer >> (16 * part)) & 0xFFFF);
        instructions[part] = opcode | (part << 21) | (imm16 << 5) | static_cast<u32>(reg_index);
    }
}

void EmitAbsolutePointer(oaknut::CodeGenerator& code, EmitContext& ctx, oaknut::XReg reg, u64 pointer) {
    ctx.ebi.absolute_relocations.emplace_back(AbsoluteRelocation{code.xptr<CodePtr>() - ctx.ebi.entry_point, pointer});

    std::array<u32, 4> instructions;
    WriteAbsolutePointer(instructions.data(), reg.index(), pointer);
    for (const u32 instruction : instructions) {
        code.dw(instruction);
    }
}

void EmitRelocation(oaknut::CodeGenerator& code, EmitContext& ctx, LinkTarget link_target) {
    ctx.ebi.relocations.emplace_back(Relocation{code.xptr<CodePtr>() - ctx.ebi.entry_point, link_target});
    code.NOP();
}

void EmitBlockLinkRelocation(oaknut::CodeGenerator& code, EmitContext& ctx, const IR::LocationDescriptor& descriptor, BlockRelocationType type) {
    ctx.ebi.block_relocations.Add(descriptor, BlockRelocation{static_cast<s32>(code.xptr<CodePtr>() - ctx.ebi.entry_point), type});
    switch (type) {
    case BlockRelocationType::Branch:
        code.NOP();
        break;
    case BlockRelocationType::MoveToScratch1:
        code.BRK(0);
        code.NOP();
        break;
    default:
        UNREACHABLE();
    }
}

}  // namespace Dynarmic::Backend::Arm64
