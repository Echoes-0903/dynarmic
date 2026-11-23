/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/reg_alloc.h"

#include <algorithm>
#include <array>
#include <iterator>

#include <mcl/assert.hpp>
#include <mcl/bit/bit_field.hpp>
#include <mcl/bit_cast.hpp>
#include <mcl/mp/metavalue/lift_value.hpp>
#include <mcl/stdint.hpp>

#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/emit_context.h"
#include "dynarmic/backend/arm64/fpsr_manager.h"
#include "dynarmic/backend/arm64/verbose_debugging_output.h"
#include "dynarmic/common/always_false.h"
#include "dynarmic/frontend/A32/a32_types.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"

namespace Dynarmic::Backend::Arm64 {

using namespace oaknut::util;

constexpr size_t spill_offset = offsetof(StackLayout, spill);
constexpr size_t spill_slot_size = sizeof(decltype(StackLayout::spill)::value_type);

static bool IsValuelessType(IR::Type type) {
    switch (type) {
    case IR::Type::Table:
        return true;
    default:
        return false;
    }
}

IR::Type Argument::GetType() const {
    return value.GetType();
}

bool Argument::IsImmediate() const {
    return value.IsImmediate();
}

bool Argument::GetImmediateU1() const {
    return value.GetU1();
}

u8 Argument::GetImmediateU8() const {
    const u64 imm = value.GetImmediateAsU64();
    ASSERT(imm < 0x100);
    return u8(imm);
}

u16 Argument::GetImmediateU16() const {
    const u64 imm = value.GetImmediateAsU64();
    ASSERT(imm < 0x10000);
    return u16(imm);
}

u32 Argument::GetImmediateU32() const {
    const u64 imm = value.GetImmediateAsU64();
    ASSERT(imm < 0x100000000);
    return u32(imm);
}

u64 Argument::GetImmediateU64() const {
    return value.GetImmediateAsU64();
}

IR::Cond Argument::GetImmediateCond() const {
    ASSERT(IsImmediate() && GetType() == IR::Type::Cond);
    return value.GetCond();
}

IR::AccType Argument::GetImmediateAccType() const {
    ASSERT(IsImmediate() && GetType() == IR::Type::AccType);
    return value.GetAccType();
}

HostLoc::Kind Argument::CurrentLocationKind() const {
    return reg_alloc.ValueLocation(value.GetInst())->kind;
}

bool HostLocInfo::Contains(const IR::Inst* value) const {
    return std::find(values.begin(), values.end(), value) != values.end();
}

void HostLocInfo::SetupScratchLocation() {
    ASSERT(IsCompletelyEmpty());
    realized = true;
}

void HostLocInfo::SetupLocation(const IR::Inst* value) {
    ASSERT(IsCompletelyEmpty());
    values.clear();
    values.push_back(value);
    realized = true;
    uses_this_inst = 0;
    accumulated_uses = 0;
    expected_uses = value->UseCount();
}

bool HostLocInfo::IsCompletelyEmpty() const {
    return values.empty() && !locked && !realized && !accumulated_uses && !expected_uses && !uses_this_inst;
}

bool HostLocInfo::MaybeAllocatable() const {
    return !locked && !realized;
}

bool HostLocInfo::IsOneRemainingUse() const {
    return accumulated_uses + 1 == expected_uses && uses_this_inst == 1;
}

void HostLocInfo::UpdateUses() {
    accumulated_uses += uses_this_inst;
    uses_this_inst = 0;

    if (accumulated_uses == expected_uses) {
        values.clear();
        accumulated_uses = 0;
        expected_uses = 0;
    }
}

RegAlloc::ArgumentInfo RegAlloc::GetArgumentInfo(IR::Inst* inst) {
    ArgumentInfo ret = {Argument{*this}, Argument{*this}, Argument{*this}, Argument{*this}};
    for (size_t i = 0; i < inst->NumArgs(); i++) {
        const IR::Value arg = inst->GetArg(i);
        ret[i].value = arg;
        if (!arg.IsImmediate() && !IsValuelessType(arg.GetType())) {
            ASSERT_MSG(ValueLocation(arg.GetInst()), "argument must already been defined");
            ValueInfo(arg.GetInst()).uses_this_inst++;
        }
    }
    return ret;
}

bool RegAlloc::WasValueDefined(IR::Inst* inst) const {
    return defined_insts.count(inst) > 0;
}

void RegAlloc::PrepareForCall(std::optional<Argument::copyable_reference> arg0, std::optional<Argument::copyable_reference> arg1, std::optional<Argument::copyable_reference> arg2, std::optional<Argument::copyable_reference> arg3) {
    fpsr_manager.Spill();
    if (guest_flags_mode) {
        // The call may look at the flags in the state and change them, and it leaves neither
        // the host's flags nor the register as they are. (Where the guest's flags are in
        // neither place, nothing may look at them: there is nothing to hand over.)
        MoveValueOutOfFlags();
        if (guest_flags_in_host || guest_flags_in_register) {
            GuestFlagsToRegister();
            code.STR(Wguestflags, Xstate, guest_nzcv_offset);
            reload_guest_flags = true;
        }
        guest_flags_in_host = false;
        guest_flags_in_register = false;
    } else {
        SpillFlags();
    }

    if (pins_guest_fp_registers) {
        // As for the core registers below
        for (size_t s = 0; s < PINNED_GUEST_FPR_COUNT; s++) {
            SpillFpr(PINNED_GUEST_FPR_FIRST + static_cast<int>(s));
        }
        EmitStoreGuestFpRegisters(code, guest_ext_regs_offset);
        reload_guest_fp_registers = true;
    }

    if (pins_guest_registers) {
        // What a call may look at and change is the state in memory. Values that stand for what
        // a guest register holds now are parted from it first: the call may change the register.
        for (const int host : PINNED_GUEST_GPR) {
            SpillGpr(host);
        }
        EmitStoreGuestRegisters(code, guest_regs_offset);
        reload_guest_registers = true;
    }

    // TODO: Spill into callee-save registers

    for (int i = 0; i < 32; i++) {
        if (mcl::bit::get_bit(i, static_cast<u32>(ABI_CALLER_SAVE))) {
            SpillGpr(i);
        }
    }

    for (int i = 0; i < 32; i++) {
        if (mcl::bit::get_bit(i, static_cast<u32>(ABI_CALLER_SAVE >> 32))) {
            SpillFpr(i);
        }
    }

    const std::array<std::optional<Argument::copyable_reference>, 4> args{arg0, arg1, arg2, arg3};

    // AAPCS64 Next General-purpose Register Number
    int ngrn = 0;
    // AAPCS64 Next SIMD and Floating-point Register Number
    int nsrn = 0;

    for (int i = 0; i < 4; i++) {
        if (args[i]) {
            if (args[i]->get().GetType() == IR::Type::U128) {
                ASSERT(fprs[nsrn].IsCompletelyEmpty());
                LoadCopyInto(args[i]->get().value, oaknut::QReg{nsrn});
                nsrn++;
            } else {
                ASSERT(gprs[ngrn].IsCompletelyEmpty());
                LoadCopyInto(args[i]->get().value, oaknut::XReg{ngrn});
                ngrn++;
            }
        } else {
            // Gaps are assumed to be in general-purpose registers
            // TODO: should there be a separate list passed for FPRs instead?
            ngrn++;
        }
    }
}

void RegAlloc::DefineAsExisting(IR::Inst* inst, Argument& arg) {
    defined_insts.insert(inst);

    ASSERT(!ValueLocation(inst));

    if (arg.value.IsImmediate()) {
        inst->ReplaceUsesWith(arg.value);
        return;
    }

    auto& info = ValueInfo(arg.value.GetInst());
    info.values.push_back(inst);
    info.expected_uses += inst->UseCount();
}

void RegAlloc::DefineAsRegister(IR::Inst* inst, oaknut::Reg reg) {
    defined_insts.insert(inst);

    ASSERT(!ValueLocation(inst));
    auto& info = reg.is_vector() ? fprs[reg.index()] : gprs[reg.index()];
    ASSERT(info.IsCompletelyEmpty());
    info.values.push_back(inst);
    info.expected_uses += inst->UseCount();
}

void RegAlloc::PinGuestRegisters(size_t regs_offset) {
    pins_guest_registers = true;
    guest_regs_offset = regs_offset;
}

void RegAlloc::DefineAsGuestRegister(IR::Inst* inst, size_t guest_reg) {
    ASSERT(pins_guest_registers && guest_reg < PINNED_GUEST_GPR_COUNT);
    defined_insts.insert(inst);

    ASSERT(!ValueLocation(inst));
    HostLocInfo& info = gprs[PINNED_GUEST_GPR[guest_reg]];
    info.values.push_back(inst);
    info.expected_uses += inst->UseCount();
}

void RegAlloc::WriteGuestRegister(size_t guest_reg, Argument& value) {
    ASSERT(pins_guest_registers && guest_reg < PINNED_GUEST_GPR_COUNT);
    const int host = PINNED_GUEST_GPR[guest_reg];

    if (value.IsImmediate()) {
        MoveOutOfGuestRegister(host);
        code.MOV(oaknut::WReg{host}, value.GetImmediateU32());
        return;
    }

    const auto location = ValueLocation(value.value.GetInst());
    ASSERT(location);
    if (location->kind == HostLoc::Kind::Gpr && location->index == host) {
        // It is what the register holds
        return;
    }

    auto Wvalue = ReadW(value);
    Realize(Wvalue);
    MoveOutOfGuestRegister(host);
    // Writing the lower half clears the upper one, see EmitLoadGuestRegisters
    code.MOV(oaknut::WReg{host}, *Wvalue);
}

void RegAlloc::MoveOutOfGuestRegister(int host_index) {
    HostLocInfo& info = gprs[host_index];
    if (info.values.empty()) {
        return;
    }
    ASSERT(!info.locked && !info.realized);

    const int new_location_index = AllocateRegister(gprs, gpr_order);
    SpillGpr(new_location_index);
    code.MOV(oaknut::XReg{new_location_index}, oaknut::XReg{host_index});
    gprs[new_location_index] = std::exchange(info, {});
}

namespace {

/// Emitted as another name for its operand, without code
bool IsNameForItsOperand(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::Identity:
    case IR::Opcode::ZeroExtendByteToWord:
    case IR::Opcode::ZeroExtendHalfToWord:
        return true;
    default:
        return false;
    }
}

/// The emitted code writes the result with its last instruction, after everything was read
/// (for the memory reads: the paths taken when the access itself cannot be done use the address
/// before they write the result)
bool WritesItsResultLast(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::Add32:
    case IR::Opcode::Sub32:
    case IR::Opcode::Mul32:
    case IR::Opcode::And32:
    case IR::Opcode::AndNot32:
    case IR::Opcode::Eor32:
    case IR::Opcode::Or32:
    case IR::Opcode::Not32:
    case IR::Opcode::SignExtendByteToWord:
    case IR::Opcode::SignExtendHalfToWord:
    case IR::Opcode::A32ReadMemory8:
    case IR::Opcode::A32ReadMemory16:
    case IR::Opcode::A32ReadMemory32:
        return true;
    default:
        return false;
    }
}

/// Something outside the generated code is shown the guest's registers
bool ShowsGuestRegisters(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::CallHostFunction:
    case IR::Opcode::A32CallSupervisor:
    case IR::Opcode::A32ExceptionRaised:
    case IR::Opcode::A32InstructionSynchronizationBarrier:
    case IR::Opcode::A32CoprocInternalOperation:
    case IR::Opcode::A32CoprocSendOneWord:
    case IR::Opcode::A32CoprocSendTwoWords:
    case IR::Opcode::A32CoprocGetOneWord:
    case IR::Opcode::A32CoprocGetTwoWords:
    case IR::Opcode::A32CoprocLoadWords:
    case IR::Opcode::A32CoprocStoreWords:
    // Not shown to anything outside, but the registers and flags have to be the guest's on
    // both ways to the end of a skipped instruction
    case IR::Opcode::A32CondBegin:
    case IR::Opcode::A32CondEnd:
    // And where the block may be left
    case IR::Opcode::A32CondExit:
        return true;
    default:
        return false;
    }
}

}  // namespace

void RegAlloc::PlanGuestRegisterWrites(IR::Block& block) {
    ASSERT(pins_guest_registers);
    for (auto iter = block.begin(); iter != block.end(); ++iter) {
        if (iter->GetOpcode() != IR::Opcode::A32SetRegister) {
            continue;
        }
        const size_t guest_reg = static_cast<size_t>(iter->GetArg(0).GetA32RegRef());
        const IR::Value written = iter->GetArg(1);
        if (guest_reg >= PINNED_GUEST_GPR_COUNT || written.IsImmediate()) {
            continue;
        }
        const IR::Inst* maker = written.GetInst();
        while (IsNameForItsOperand(maker->GetOpcode()) && !maker->GetArg(0).IsImmediate()) {
            maker = maker->GetArg(0).GetInst();
        }
        const IR::Type type = maker->GetType();
        if (type != IR::Type::U32 && type != IR::Type::U16 && type != IR::Type::U8) {
            continue;
        }
        if (maker->GetOpcode() == IR::Opcode::A32GetRegister || guest_write_plans.contains(maker)) {
            continue;
        }

        // From where the value is made to where the guest register is written, the host
        // register holds the new value already. Nothing in between may take it for the guest
        // register as it was, or show it to anything outside.
        bool found = false;
        for (auto back = iter; back != block.begin();) {
            --back;
            if (&*back == maker) {
                found = true;
                break;
            }
            const IR::Opcode op = back->GetOpcode();
            if (ShowsGuestRegisters(op)) {
                break;
            }
            if (op == IR::Opcode::A32GetRegister && static_cast<size_t>(back->GetArg(0).GetA32RegRef()) == guest_reg) {
                break;
            }
        }
        if (found) {
            guest_write_plans.emplace(maker, GuestWritePlan{PINNED_GUEST_GPR[guest_reg], WritesItsResultLast(maker->GetOpcode())});
        }
    }
}

int RegAlloc::TakeGuestRegisterFor(const IR::Inst* value) {
    const auto plan = guest_write_plans.find(value);
    if (plan == guest_write_plans.end()) {
        return -1;
    }
    const int host = plan->second.host;
    HostLocInfo& info = gprs[host];
    if (info.realized) {
        return -1;
    }

    if (info.uses_this_inst == 0 && info.locked == 0) {
        // Nothing the instruction reads is in the register. What stands for the guest
        // register as it was, and is needed later, moves out.
        MoveOutOfGuestRegister(host);
        info.SetupLocation(value);
        return host;
    }

    if (plan->second.result_written_last && info.accumulated_uses + info.uses_this_inst == info.expected_uses) {
        // The instruction reads the guest register as it was, nothing after it does, and its
        // code reads before it writes: the result goes where the operand is. The values that
        // lived here have no use left once the instruction is done, the new one joins them.
        info.values.push_back(value);
        info.expected_uses += value->UseCount();
        info.realized = true;
        return host;
    }

    return -1;
}

void RegAlloc::FinishInstruction() {
    if (reload_guest_registers) {
        EmitLoadGuestRegisters(code, guest_regs_offset);
        reload_guest_registers = false;
    }
    if (reload_guest_fp_registers) {
        EmitLoadGuestFpRegisters(code, guest_ext_regs_offset);
        reload_guest_fp_registers = false;
    }
    if (reload_guest_flags) {
        code.LDR(Wguestflags, Xstate, guest_nzcv_offset);
        guest_flags_in_register = true;
        guest_flags_in_host = false;
        reload_guest_flags = false;
    }
}

namespace {

/// Looks at the guest's flags as they are
bool ReadsGuestFlags(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::A32GetCpsr:
    case IR::Opcode::A32GetCFlag:
    case IR::Opcode::A32SetCpsrNZ:
    case IR::Opcode::A32SetCpsrNZC:
    case IR::Opcode::ConditionalSelect32:
    case IR::Opcode::ConditionalSelect64:
    case IR::Opcode::ConditionalSelectNZCV:
        return true;
    default:
        return ShowsGuestRegisters(op);
    }
}

/// Sets all four of the guest's flags without looking at them
bool SetsAllGuestFlags(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::A32SetCpsr:
    case IR::Opcode::A32SetCpsrNZCV:
    case IR::Opcode::A32SetCpsrNZCVRaw:
    case IR::Opcode::A32SetCpsrNZCVQ:
        return true;
    default:
        return false;
    }
}

}  // namespace

namespace {

/// The emitted code is one instruction that reads its operands and writes the result
bool IsOneFpInstruction(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::FPAdd32:
    case IR::Opcode::FPSub32:
    case IR::Opcode::FPMul32:
    case IR::Opcode::FPDiv32:
    case IR::Opcode::FPMulAdd32:
    case IR::Opcode::FPMulSub32:
    case IR::Opcode::FPNeg32:
    case IR::Opcode::FPAbs32:
    case IR::Opcode::FPSqrt32:
        return true;
    default:
        return false;
    }
}

}  // namespace

void RegAlloc::PinGuestFpRegisters(size_t ext_regs_offset) {
    pins_guest_fp_registers = true;
    guest_ext_regs_offset = ext_regs_offset;
}

void RegAlloc::DefineAsGuestFpRegister(IR::Inst* inst, size_t s_index) {
    ASSERT(PinsGuestFpRegister(s_index));
    defined_insts.insert(inst);

    ASSERT(!ValueLocation(inst));
    HostLocInfo& info = fprs[PINNED_GUEST_FPR_FIRST + s_index];
    info.values.push_back(inst);
    info.expected_uses += inst->UseCount();
}

void RegAlloc::WriteGuestFpRegister(size_t s_index, Argument& value) {
    ASSERT(PinsGuestFpRegister(s_index));
    const int host = PINNED_GUEST_FPR_FIRST + static_cast<int>(s_index);
    const oaknut::SReg Shost{host};

    if (value.IsImmediate()) {
        MoveOutOfGuestFpRegister(s_index);
        code.MOV(Wscratch0, value.GetImmediateU32());
        code.FMOV(Shost, Wscratch0);
        return;
    }

    const auto location = ValueLocation(value.value.GetInst());
    ASSERT(location);
    if (location->kind == HostLoc::Kind::Fpr && location->index == host) {
        // It is what the register holds
        return;
    }

    if (location->kind == HostLoc::Kind::Gpr) {
        auto Wvalue = ReadW(value);
        Realize(Wvalue);
        MoveOutOfGuestFpRegister(s_index);
        code.FMOV(Shost, *Wvalue);
        return;
    }

    auto Svalue = ReadS(value);
    Realize(Svalue);
    MoveOutOfGuestFpRegister(s_index);
    code.FMOV(Shost, *Svalue);
}

void RegAlloc::MoveOutOfGuestFpRegister(size_t s_index) {
    const int host_index = PINNED_GUEST_FPR_FIRST + static_cast<int>(s_index);
    HostLocInfo& info = fprs[host_index];
    if (info.values.empty()) {
        return;
    }
    ASSERT(!info.locked && !info.realized);

    const int new_location_index = AllocateRegister(fprs, fpr_order);
    SpillFpr(new_location_index);
    code.MOV(oaknut::QReg{new_location_index}.B16(), oaknut::QReg{host_index}.B16());
    fprs[new_location_index] = std::exchange(info, {});
}

void RegAlloc::PlanGuestFpRegisterWrites(IR::Block& block) {
    ASSERT(pins_guest_fp_registers);
    for (auto iter = block.begin(); iter != block.end(); ++iter) {
        if (iter->GetOpcode() != IR::Opcode::A32SetExtendedRegister32) {
            continue;
        }
        const A32::ExtReg reg = iter->GetArg(0).GetA32ExtRegRef();
        const size_t s_index = static_cast<size_t>(reg) - static_cast<size_t>(A32::ExtReg::S0);
        const IR::Value written = iter->GetArg(1);
        if (s_index >= PINNED_GUEST_FPR_COUNT || written.IsImmediate()) {
            continue;
        }
        const IR::Inst* maker = written.GetInst();
        if (maker->GetType() != IR::Type::U32 || maker->GetOpcode() == IR::Opcode::A32GetExtendedRegister32 || guest_fp_write_plans.contains(maker)) {
            continue;
        }

        // As for the core registers: nothing between where the value is made and where the
        // register is written may take the host register for the guest register as it was
        bool found = false;
        for (auto back = iter; back != block.begin();) {
            --back;
            if (&*back == maker) {
                found = true;
                break;
            }
            const IR::Opcode op = back->GetOpcode();
            if (ShowsGuestRegisters(op) || op == IR::Opcode::A32GetVector) {
                break;
            }
            if (op == IR::Opcode::A32GetExtendedRegister32 && back->GetArg(0).GetA32ExtRegRef() == reg) {
                break;
            }
            if (op == IR::Opcode::A32GetExtendedRegister64) {
                const size_t d_index = static_cast<size_t>(back->GetArg(0).GetA32ExtRegRef()) - static_cast<size_t>(A32::ExtReg::D0);
                if (d_index == s_index / 2) {
                    break;
                }
            }
        }
        if (found) {
            guest_fp_write_plans.emplace(maker, GuestWritePlan{PINNED_GUEST_FPR_FIRST + static_cast<int>(s_index), IsOneFpInstruction(maker->GetOpcode())});
        }
    }
}

int RegAlloc::DefineInGuestFpRegister(IR::Inst* inst) {
    const auto plan = guest_fp_write_plans.find(inst);
    if (plan == guest_fp_write_plans.end()) {
        return -1;
    }
    const int host = plan->second.host;
    HostLocInfo& info = fprs[host];
    if (info.realized || info.locked || info.uses_this_inst != 0) {
        return -1;
    }
    MoveOutOfGuestFpRegister(static_cast<size_t>(host - PINNED_GUEST_FPR_FIRST));
    defined_insts.insert(inst);
    info.SetupLocation(inst);
    // Nothing holds on to it the way a register asked for is held on to
    info.realized = false;
    return host;
}

int RegAlloc::TakeGuestFpRegisterFor(const IR::Inst* value) {
    const auto plan = guest_fp_write_plans.find(value);
    if (plan == guest_fp_write_plans.end()) {
        return -1;
    }
    const int host = plan->second.host;
    HostLocInfo& info = fprs[host];
    if (info.realized) {
        return -1;
    }

    if (info.uses_this_inst == 0 && info.locked == 0) {
        MoveOutOfGuestFpRegister(static_cast<size_t>(host - PINNED_GUEST_FPR_FIRST));
        info.SetupLocation(value);
        return host;
    }

    if (plan->second.result_written_last && info.accumulated_uses + info.uses_this_inst == info.expected_uses) {
        info.values.push_back(value);
        info.expected_uses += value->UseCount();
        info.realized = true;
        return host;
    }

    return -1;
}

void RegAlloc::KeepGuestFlagsInHost(size_t nzcv_offset, IR::Block& block) {
    ASSERT(pins_guest_registers);
    guest_flags_mode = true;
    guest_nzcv_offset = nzcv_offset;
    guest_flags_in_host = true;
    guest_flags_in_register = false;

    // What comes after the block needs them
    bool needed = true;
    for (auto iter = block.end(); iter != block.begin();) {
        --iter;
        const IR::Opcode op = iter->GetOpcode();
        if (ReadsGuestFlags(op)) {
            needed = true;
        } else if (SetsAllGuestFlags(op)) {
            needed = false;
        }
        if (!needed) {
            guest_flags_unneeded_from.insert(&*iter);
        }
    }
}

void RegAlloc::GuestFlagsClobbered() {
    if (!guest_flags_mode || !guest_flags_in_host) {
        return;
    }
    if (!guest_flags_in_register && !guest_flags_unneeded_from.contains(current_inst)) {
        code.MRS(Xguestflags, oaknut::SystemReg::NZCV);
        guest_flags_in_register = true;
    }
    guest_flags_in_host = false;
}

void RegAlloc::GuestFlagsToRegister() {
    ASSERT(guest_flags_mode);
    if (guest_flags_in_register) {
        return;
    }
    ASSERT_MSG(guest_flags_in_host, "the guest's flags are looked at where they were taken to be overwritten");
    code.MRS(Xguestflags, oaknut::SystemReg::NZCV);
    guest_flags_in_register = true;
}

void RegAlloc::GuestFlagsToHost() {
    ASSERT(guest_flags_mode);
    if (guest_flags_in_host) {
        return;
    }
    ASSERT_MSG(guest_flags_in_register, "the guest's flags are looked at where they were taken to be overwritten");
    MoveValueOutOfFlags();
    code.MSR(oaknut::SystemReg::NZCV, Xguestflags);
    guest_flags_in_host = true;
}

void RegAlloc::HostFlagsAreGuestFlags() {
    ASSERT(guest_flags_mode);
    guest_flags_in_host = true;
    guest_flags_in_register = false;
}

void RegAlloc::RegisterHoldsGuestFlags() {
    ASSERT(guest_flags_mode);
    guest_flags_in_register = true;
    guest_flags_in_host = false;
}

bool RegAlloc::IsInHostFlags(const Argument& arg) const {
    return !arg.value.IsImmediate() && flags.Contains(arg.value.GetInst());
}

void RegAlloc::UpdateAllUses() {
    for (auto& gpr : gprs) {
        gpr.UpdateUses();
    }
    for (auto& fpr : fprs) {
        fpr.UpdateUses();
    }
    flags.UpdateUses();
    for (auto& spill : spills) {
        spill.UpdateUses();
    }
}

void RegAlloc::AssertAllUnlocked() const {
    const auto is_unlocked = [](const auto& i) { return !i.locked && !i.realized; };
    ASSERT(std::all_of(gprs.begin(), gprs.end(), is_unlocked));
    ASSERT(std::all_of(fprs.begin(), fprs.end(), is_unlocked));
    ASSERT(is_unlocked(flags));
    ASSERT(std::all_of(spills.begin(), spills.end(), is_unlocked));
}

void RegAlloc::AssertNoMoreUses() const {
    const auto is_empty = [](const auto& i) { return i.IsCompletelyEmpty(); };
    ASSERT(std::all_of(gprs.begin(), gprs.end(), is_empty));
    ASSERT(std::all_of(fprs.begin(), fprs.end(), is_empty));
    ASSERT(is_empty(flags));
    ASSERT(std::all_of(spills.begin(), spills.end(), is_empty));
}

void RegAlloc::EmitVerboseDebuggingOutput() {
    code.MOV(X19, mcl::bit_cast<u64>(&PrintVerboseDebuggingOutputLine));  // Non-volatile register

    const auto do_location = [&](HostLocInfo& info, HostLocType type, size_t index) {
        using namespace oaknut::util;
        for (const IR::Inst* value : info.values) {
            code.MOV(X0, SP);
            code.MOV(X1, static_cast<u64>(type));
            code.MOV(X2, index);
            code.MOV(X3, value->GetName());
            code.MOV(X4, static_cast<u64>(value->GetType()));
            code.BLR(X19);
        }
    };

    for (size_t i = 0; i < gprs.size(); i++) {
        do_location(gprs[i], HostLocType::X, i);
    }
    for (size_t i = 0; i < fprs.size(); i++) {
        do_location(fprs[i], HostLocType::Q, i);
    }
    do_location(flags, HostLocType::Nzcv, 0);
    for (size_t i = 0; i < spills.size(); i++) {
        do_location(spills[i], HostLocType::Spill, i);
    }
}

template<HostLoc::Kind kind>
int RegAlloc::GenerateImmediate(const IR::Value& value) {
    ASSERT(value.GetType() != IR::Type::U1);
    if constexpr (kind == HostLoc::Kind::Gpr) {
        const int new_location_index = AllocateRegister(gprs, gpr_order);
        SpillGpr(new_location_index);
        gprs[new_location_index].SetupScratchLocation();

        code.MOV(oaknut::XReg{new_location_index}, value.GetImmediateAsU64());

        return new_location_index;
    } else if constexpr (kind == HostLoc::Kind::Fpr) {
        const int new_location_index = AllocateRegister(fprs, fpr_order);
        SpillFpr(new_location_index);
        fprs[new_location_index].SetupScratchLocation();

        code.MOV(Xscratch0, value.GetImmediateAsU64());
        code.FMOV(oaknut::DReg{new_location_index}, Xscratch0);

        return new_location_index;
    } else if constexpr (kind == HostLoc::Kind::Flags) {
        SpillFlags();
        flags.SetupScratchLocation();

        code.MOV(Xscratch0, value.GetImmediateAsU64());
        code.MSR(oaknut::SystemReg::NZCV, Xscratch0);

        return 0;
    } else {
        static_assert(Common::always_false_v<mcl::mp::lift_value<kind>>);
    }
}

template<HostLoc::Kind required_kind>
int RegAlloc::RealizeReadImpl(const IR::Value& value) {
    if (value.IsImmediate()) {
        return GenerateImmediate<required_kind>(value);
    }

    const auto current_location = ValueLocation(value.GetInst());
    ASSERT(current_location);

    if (current_location->kind == required_kind) {
        ValueInfo(*current_location).realized = true;
        return current_location->index;
    }

    ASSERT(!ValueInfo(*current_location).realized);
    ASSERT(ValueInfo(*current_location).locked);

    if constexpr (required_kind == HostLoc::Kind::Gpr) {
        const int new_location_index = AllocateRegister(gprs, gpr_order);
        SpillGpr(new_location_index);

        switch (current_location->kind) {
        case HostLoc::Kind::Gpr:
            ASSERT_FALSE("Logic error");
            break;
        case HostLoc::Kind::Fpr:
            code.FMOV(oaknut::XReg{new_location_index}, oaknut::DReg{current_location->index});
            // ASSERT size fits
            break;
        case HostLoc::Kind::Spill:
            code.LDR(oaknut::XReg{new_location_index}, SP, spill_offset + current_location->index * spill_slot_size);
            break;
        case HostLoc::Kind::Flags:
            code.MRS(oaknut::XReg{new_location_index}, oaknut::SystemReg::NZCV);
            break;
        }

        gprs[new_location_index] = std::exchange(ValueInfo(*current_location), {});
        gprs[new_location_index].realized = true;
        return new_location_index;
    } else if constexpr (required_kind == HostLoc::Kind::Fpr) {
        const int new_location_index = AllocateRegister(fprs, fpr_order);
        SpillFpr(new_location_index);

        switch (current_location->kind) {
        case HostLoc::Kind::Gpr:
            code.FMOV(oaknut::DReg{new_location_index}, oaknut::XReg{current_location->index});
            break;
        case HostLoc::Kind::Fpr:
            ASSERT_FALSE("Logic error");
            break;
        case HostLoc::Kind::Spill:
            code.LDR(oaknut::QReg{new_location_index}, SP, spill_offset + current_location->index * spill_slot_size);
            break;
        case HostLoc::Kind::Flags:
            ASSERT_FALSE("Moving from flags into fprs is not currently supported");
            break;
        }

        fprs[new_location_index] = std::exchange(ValueInfo(*current_location), {});
        fprs[new_location_index].realized = true;
        return new_location_index;
    } else if constexpr (required_kind == HostLoc::Kind::Flags) {
        ASSERT_FALSE("A simple read from flags is likely a logic error.");
    } else {
        static_assert(Common::always_false_v<mcl::mp::lift_value<required_kind>>);
    }
}

template<HostLoc::Kind kind>
int RegAlloc::RealizeWriteImpl(const IR::Inst* value) {
    defined_insts.insert(value);

    ASSERT(!ValueLocation(value));

    if constexpr (kind == HostLoc::Kind::Gpr) {
        if (!guest_write_plans.empty()) {
            if (const int guest_host = TakeGuestRegisterFor(value); guest_host >= 0) {
                return guest_host;
            }
        }
        const int new_location_index = AllocateRegister(gprs, gpr_order);
        SpillGpr(new_location_index);
        gprs[new_location_index].SetupLocation(value);
        return new_location_index;
    } else if constexpr (kind == HostLoc::Kind::Fpr) {
        if (!guest_fp_write_plans.empty()) {
            if (const int guest_host = TakeGuestFpRegisterFor(value); guest_host >= 0) {
                return guest_host;
            }
        }
        const int new_location_index = AllocateRegister(fprs, fpr_order);
        SpillFpr(new_location_index);
        fprs[new_location_index].SetupLocation(value);
        return new_location_index;
    } else if constexpr (kind == HostLoc::Kind::Flags) {
        SpillFlags();
        flags.SetupLocation(value);
        return 0;
    } else {
        static_assert(Common::always_false_v<mcl::mp::lift_value<kind>>);
    }
}

template<HostLoc::Kind kind>
int RegAlloc::RealizeReadWriteImpl(const IR::Value& read_value, const IR::Inst* write_value) {
    defined_insts.insert(write_value);

    // TODO: Move elimination

    const int write_loc = RealizeWriteImpl<kind>(write_value);

    if constexpr (kind == HostLoc::Kind::Gpr) {
        LoadCopyInto(read_value, oaknut::XReg{write_loc});
        return write_loc;
    } else if constexpr (kind == HostLoc::Kind::Fpr) {
        LoadCopyInto(read_value, oaknut::QReg{write_loc});
        return write_loc;
    } else if constexpr (kind == HostLoc::Kind::Flags) {
        ASSERT_FALSE("Incorrect function for ReadWrite of flags");
    } else {
        static_assert(Common::always_false_v<mcl::mp::lift_value<kind>>);
    }
}

template int RegAlloc::RealizeReadImpl<HostLoc::Kind::Gpr>(const IR::Value& value);
template int RegAlloc::RealizeReadImpl<HostLoc::Kind::Fpr>(const IR::Value& value);
template int RegAlloc::RealizeReadImpl<HostLoc::Kind::Flags>(const IR::Value& value);
template int RegAlloc::RealizeWriteImpl<HostLoc::Kind::Gpr>(const IR::Inst* value);
template int RegAlloc::RealizeWriteImpl<HostLoc::Kind::Fpr>(const IR::Inst* value);
template int RegAlloc::RealizeWriteImpl<HostLoc::Kind::Flags>(const IR::Inst* value);
template int RegAlloc::RealizeReadWriteImpl<HostLoc::Kind::Gpr>(const IR::Value&, const IR::Inst*);
template int RegAlloc::RealizeReadWriteImpl<HostLoc::Kind::Fpr>(const IR::Value&, const IR::Inst*);
template int RegAlloc::RealizeReadWriteImpl<HostLoc::Kind::Flags>(const IR::Value&, const IR::Inst*);

int RegAlloc::AllocateRegister(const std::array<HostLocInfo, 32>& regs, const std::vector<int>& order) const {
    const auto empty = std::find_if(order.begin(), order.end(), [&](int i) { return regs[i].IsCompletelyEmpty(); });
    if (empty != order.end()) {
        return *empty;
    }

    std::vector<int> candidates;
    std::copy_if(order.begin(), order.end(), std::back_inserter(candidates), [&](int i) { return regs[i].MaybeAllocatable(); });

    // TODO: The candidate was chosen randomly before, and a LRU was
    // suggested as an improvement. However, using an incrementing index
    // seems to be close enough. Determine if an LRU is still needed.
    return candidates[alloc_candidate_index++ % candidates.size()];
}

void RegAlloc::SpillGpr(int index) {
    ASSERT(!gprs[index].locked && !gprs[index].realized);
    if (gprs[index].values.empty()) {
        return;
    }
    const int new_location_index = FindFreeSpill();
    code.STR(oaknut::XReg{index}, SP, spill_offset + new_location_index * spill_slot_size);
    spills[new_location_index] = std::exchange(gprs[index], {});
}

void RegAlloc::SpillFpr(int index) {
    ASSERT(!fprs[index].locked && !fprs[index].realized);
    if (fprs[index].values.empty()) {
        return;
    }
    const int new_location_index = FindFreeSpill();
    code.STR(oaknut::QReg{index}, SP, spill_offset + new_location_index * spill_slot_size);
    spills[new_location_index] = std::exchange(fprs[index], {});
}

void RegAlloc::ReadWriteFlags(Argument& read, IR::Inst* write) {
    defined_insts.insert(write);

    const auto current_location = ValueLocation(read.value.GetInst());
    ASSERT(current_location);

    if (current_location->kind == HostLoc::Kind::Flags) {
        if (!flags.IsOneRemainingUse()) {
            MoveValueOutOfFlags();
        }
        if (write) {
            GuestFlagsClobbered();
        }
    } else if (current_location->kind == HostLoc::Kind::Gpr) {
        MoveValueOutOfFlags();
        GuestFlagsClobbered();
        code.MSR(oaknut::SystemReg::NZCV, oaknut::XReg{current_location->index});
    } else if (current_location->kind == HostLoc::Kind::Spill) {
        MoveValueOutOfFlags();
        GuestFlagsClobbered();
        code.LDR(Wscratch0, SP, spill_offset + current_location->index * spill_slot_size);
        code.MSR(oaknut::SystemReg::NZCV, Xscratch0);
    } else {
        ASSERT_FALSE("Invalid current location for flags");
    }

    if (write) {
        flags.SetupLocation(write);
        flags.realized = false;
    }
}

void RegAlloc::SpillFlags() {
    MoveValueOutOfFlags();
    GuestFlagsClobbered();
}

void RegAlloc::MoveValueOutOfFlags() {
    ASSERT(!flags.locked && !flags.realized);
    if (flags.values.empty()) {
        return;
    }
    const int new_location_index = AllocateRegister(gprs, gpr_order);
    SpillGpr(new_location_index);
    code.MRS(oaknut::XReg{new_location_index}, oaknut::SystemReg::NZCV);
    gprs[new_location_index] = std::exchange(flags, {});
}

int RegAlloc::FindFreeSpill() const {
    const auto iter = std::find_if(spills.begin(), spills.end(), [](const HostLocInfo& info) { return info.values.empty(); });
    ASSERT_MSG(iter != spills.end(), "All spill locations are full");
    return static_cast<int>(iter - spills.begin());
}

void RegAlloc::LoadCopyInto(const IR::Value& value, oaknut::XReg reg) {
    if (value.IsImmediate()) {
        code.MOV(reg, value.GetImmediateAsU64());
        return;
    }

    const auto current_location = ValueLocation(value.GetInst());
    ASSERT(current_location);
    switch (current_location->kind) {
    case HostLoc::Kind::Gpr:
        code.MOV(reg, oaknut::XReg{current_location->index});
        break;
    case HostLoc::Kind::Fpr:
        code.FMOV(reg, oaknut::DReg{current_location->index});
        // ASSERT size fits
        break;
    case HostLoc::Kind::Spill:
        code.LDR(reg, SP, spill_offset + current_location->index * spill_slot_size);
        break;
    case HostLoc::Kind::Flags:
        code.MRS(reg, oaknut::SystemReg::NZCV);
        break;
    }
}

void RegAlloc::LoadCopyInto(const IR::Value& value, oaknut::QReg reg) {
    if (value.IsImmediate()) {
        code.MOV(Xscratch0, value.GetImmediateAsU64());
        code.FMOV(reg.toD(), Xscratch0);
        return;
    }

    const auto current_location = ValueLocation(value.GetInst());
    ASSERT(current_location);
    switch (current_location->kind) {
    case HostLoc::Kind::Gpr:
        code.FMOV(reg.toD(), oaknut::XReg{current_location->index});
        break;
    case HostLoc::Kind::Fpr:
        code.MOV(reg.B16(), oaknut::QReg{current_location->index}.B16());
        break;
    case HostLoc::Kind::Spill:
        // TODO: Minimize move size to max value width
        code.LDR(reg, SP, spill_offset + current_location->index * spill_slot_size);
        break;
    case HostLoc::Kind::Flags:
        ASSERT_FALSE("Moving from flags into fprs is not currently supported");
        break;
    }
}

std::optional<HostLoc> RegAlloc::ValueLocation(const IR::Inst* value) const {
    const auto contains_value = [value](const HostLocInfo& info) { return info.Contains(value); };

    if (const auto iter = std::find_if(gprs.begin(), gprs.end(), contains_value); iter != gprs.end()) {
        return HostLoc{HostLoc::Kind::Gpr, static_cast<int>(iter - gprs.begin())};
    }
    if (const auto iter = std::find_if(fprs.begin(), fprs.end(), contains_value); iter != fprs.end()) {
        return HostLoc{HostLoc::Kind::Fpr, static_cast<int>(iter - fprs.begin())};
    }
    if (contains_value(flags)) {
        return HostLoc{HostLoc::Kind::Flags, 0};
    }
    if (const auto iter = std::find_if(spills.begin(), spills.end(), contains_value); iter != spills.end()) {
        return HostLoc{HostLoc::Kind::Spill, static_cast<int>(iter - spills.begin())};
    }
    return std::nullopt;
}

HostLocInfo& RegAlloc::ValueInfo(HostLoc host_loc) {
    switch (host_loc.kind) {
    case HostLoc::Kind::Gpr:
        return gprs[static_cast<size_t>(host_loc.index)];
    case HostLoc::Kind::Fpr:
        return fprs[static_cast<size_t>(host_loc.index)];
    case HostLoc::Kind::Flags:
        return flags;
    case HostLoc::Kind::Spill:
        return spills[static_cast<size_t>(host_loc.index)];
    }
    ASSERT_FALSE("RegAlloc::ValueInfo: Invalid HostLoc::Kind");
}

HostLocInfo& RegAlloc::ValueInfo(const IR::Inst* value) {
    const auto contains_value = [value](const HostLocInfo& info) { return info.Contains(value); };

    if (const auto iter = std::find_if(gprs.begin(), gprs.end(), contains_value); iter != gprs.end()) {
        return *iter;
    }
    if (const auto iter = std::find_if(fprs.begin(), fprs.end(), contains_value); iter != fprs.end()) {
        return *iter;
    }
    if (contains_value(flags)) {
        return flags;
    }
    if (const auto iter = std::find_if(spills.begin(), spills.end(), contains_value); iter != spills.end()) {
        return *iter;
    }
    ASSERT_FALSE("RegAlloc::ValueInfo: Value not found");
}

}  // namespace Dynarmic::Backend::Arm64
