/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/a32_address_space.h"

#include <cstring>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "dynarmic/backend/arm64/a32_jitstate.h"
#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/devirtualize.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/backend/arm64/stack_layout.h"
#include "dynarmic/common/cast_util.h"
#include "dynarmic/common/fp/fpcr.h"
#include "dynarmic/frontend/A32/a32_ir_emitter.h"
#include "dynarmic/frontend/A32/a32_location_descriptor.h"
#include "dynarmic/frontend/A32/translate/a32_translate.h"
#include "dynarmic/interface/A32/config.h"
#include "dynarmic/interface/exclusive_monitor.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::Backend::Arm64 {

template<auto mfp, typename T>
static void* EmitCallTrampoline(oaknut::CodeGenerator& code, T* this_) {
    using namespace oaknut::util;

    const auto info = Devirtualize<mfp>(this_);

    oaknut::Label l_addr, l_this;

    void* target = code.xptr<void*>();
    code.LDR(X0, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BR(Xscratch0);

    code.align(8);
    code.l(l_this);
    code.dx(info.this_ptr);
    code.l(l_addr);
    code.dx(info.fn_ptr);

    return target;
}

/// `bits`: the width of what is read. The code that takes the result treats a byte or a
/// halfword as already extended to the register's width ("zero extend" is another name for
/// its operand there), which a function that returns one need not have done.
template<auto mfp, typename T>
static void* EmitWrappedReadCallTrampoline(oaknut::CodeGenerator& code, T* this_, bool keep_flags, bool keep_fp_status, size_t bits) {
    using namespace oaknut::util;

    const auto info = Devirtualize<mfp>(this_);

    oaknut::Label l_addr, l_this;

    constexpr u64 save_regs = ABI_CALLER_SAVE & ~ToRegList(Xscratch0);

    void* target = code.xptr<void*>();
    ABI_PushRegisters(code, save_regs, 0);
    if (keep_flags || keep_fp_status) {
        // The code that comes here on its slow path has the guest's flags in the host's,
        // and the guest's cumulative floating point flags in the host's
        code.MRS(X2, oaknut::SystemReg::NZCV);
        code.MRS(X3, oaknut::SystemReg::FPSR);
        code.STP(X2, X3, SP, PRE_INDEXED, -16);
    }
    code.LDR(X0, l_this);
    code.MOV(X1, Xscratch0);
    code.LDR(Xscratch0, l_addr);
    code.BLR(Xscratch0);
    if (bits == 8) {
        code.UXTB(Wscratch0, W0);
    } else if (bits == 16) {
        code.UXTH(Wscratch0, W0);
    } else if (bits == 32) {
        code.MOV(Wscratch0, W0);
    } else {
        code.MOV(Xscratch0, X0);
    }
    if (keep_flags || keep_fp_status) {
        code.LDP(X2, X3, SP, POST_INDEXED, 16);
        if (keep_flags) {
            code.MSR(oaknut::SystemReg::NZCV, X2);
        }
        if (keep_fp_status) {
            code.MSR(oaknut::SystemReg::FPSR, X3);
        }
    }
    ABI_PopRegisters(code, save_regs, 0);
    code.RET();

    code.align(8);
    code.l(l_this);
    code.dx(info.this_ptr);
    code.l(l_addr);
    code.dx(info.fn_ptr);

    return target;
}

template<auto callback, typename T>
static void* EmitExclusiveReadCallTrampoline(oaknut::CodeGenerator& code, const A32::UserConfig& conf) {
    using namespace oaknut::util;

    oaknut::Label l_addr, l_this;

    auto fn = [](const A32::UserConfig& conf, A32::VAddr vaddr) -> T {
        return conf.global_monitor->ReadAndMark<T>(conf.processor_id, vaddr, [&]() -> T {
            return (conf.callbacks->*callback)(vaddr);
        });
    };

    void* target = code.xptr<void*>();
    code.LDR(X0, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BR(Xscratch0);

    code.align(8);
    code.l(l_this);
    code.dx(mcl::bit_cast<u64>(&conf));
    code.l(l_addr);
    code.dx(mcl::bit_cast<u64>(Common::FptrCast(fn)));

    return target;
}

template<auto mfp, typename T>
static void* EmitWrappedWriteCallTrampoline(oaknut::CodeGenerator& code, T* this_, bool keep_flags, bool keep_fp_status) {
    using namespace oaknut::util;

    const auto info = Devirtualize<mfp>(this_);

    oaknut::Label l_addr, l_this;

    constexpr u64 save_regs = ABI_CALLER_SAVE;

    void* target = code.xptr<void*>();
    ABI_PushRegisters(code, save_regs, 0);
    if (keep_flags || keep_fp_status) {
        code.MRS(X3, oaknut::SystemReg::NZCV);
        code.MRS(X4, oaknut::SystemReg::FPSR);
        code.STP(X3, X4, SP, PRE_INDEXED, -16);
    }
    code.LDR(X0, l_this);
    code.MOV(X1, Xscratch0);
    code.MOV(X2, Xscratch1);
    code.LDR(Xscratch0, l_addr);
    code.BLR(Xscratch0);
    if (keep_flags || keep_fp_status) {
        code.LDP(X3, X4, SP, POST_INDEXED, 16);
        if (keep_flags) {
            code.MSR(oaknut::SystemReg::NZCV, X3);
        }
        if (keep_fp_status) {
            code.MSR(oaknut::SystemReg::FPSR, X4);
        }
    }
    ABI_PopRegisters(code, save_regs, 0);
    code.RET();

    code.align(8);
    code.l(l_this);
    code.dx(info.this_ptr);
    code.l(l_addr);
    code.dx(info.fn_ptr);

    return target;
}

template<auto callback, typename T>
static void* EmitExclusiveWriteCallTrampoline(oaknut::CodeGenerator& code, const A32::UserConfig& conf) {
    using namespace oaknut::util;

    oaknut::Label l_addr, l_this;

    auto fn = [](const A32::UserConfig& conf, A32::VAddr vaddr, T value) -> u32 {
        return conf.global_monitor->DoExclusiveOperation<T>(conf.processor_id, vaddr,
                                                            [&](T expected) -> bool {
                                                                return (conf.callbacks->*callback)(vaddr, value, expected);
                                                            })
                 ? 0
                 : 1;
    };

    void* target = code.xptr<void*>();
    code.LDR(X0, l_this);
    code.LDR(Xscratch0, l_addr);
    code.BR(Xscratch0);

    code.align(8);
    code.l(l_this);
    code.dx(mcl::bit_cast<u64>(&conf));
    code.l(l_addr);
    code.dx(mcl::bit_cast<u64>(Common::FptrCast(fn)));

    return target;
}

A32AddressSpace::A32AddressSpace(const A32::UserConfig& conf)
        : AddressSpace(conf.code_cache_size)
        , conf(conf) {
    fastmem_manager.SetFaultsBeforeSlowWay(conf.fastmem_faults_before_recompile);
    EmitPrelude();
}

namespace {

/// "The flags of the last floating point comparison into the guest's flags" reads them from
/// the state, where the comparison has just stored them. Where both are in one block, the
/// guest's flags are set from the comparison's own value: on this host that value and the
/// stored word are the same four bits, and with the guest's flags in the host's it is still
/// in the host's flags at that point, so that setting them costs nothing.
void ForwardComparisonFlags(IR::Block& block) {
    A32::IREmitter ir{block, A32::LocationDescriptor{block.Location()}, {}};
    IR::Value stored;
    const IR::Inst* reads_stored = nullptr;
    for (auto iter = block.begin(); iter != block.end(); ++iter) {
        switch (iter->GetOpcode()) {
        case IR::Opcode::A32SetFpscrNZCV:
            stored = iter->GetArg(0);
            reads_stored = nullptr;
            break;
        case IR::Opcode::A32SetFpscr:
        case IR::Opcode::A32CallSupervisor:
        case IR::Opcode::A32ExceptionRaised:
        case IR::Opcode::CallHostFunction:
        // No value is carried over either end of a conditional instruction kept in the block
        case IR::Opcode::A32CondBegin:
        case IR::Opcode::A32CondEnd:
            stored = {};
            reads_stored = nullptr;
            break;
        case IR::Opcode::A32GetFpscrNZCV:
            reads_stored = stored.IsEmpty() || stored.IsImmediate() ? nullptr : &*iter;
            break;
        case IR::Opcode::A32SetCpsrNZCVRaw: {
            const IR::Value from = iter->GetArg(0);
            if (reads_stored && !from.IsImmediate() && from.GetInst() == reads_stored) {
                ir.SetInsertionPointBefore(iter);
                ir.SetCpsrNZCV(IR::NZCV{stored});
                iter->Invalidate();
            }
            break;
        }
        default:
            break;
        }
    }
}

}  // namespace

IR::Block A32AddressSpace::GenerateIR(IR::LocationDescriptor descriptor) const {
    IR::Block ir_block = A32::Translate(A32::LocationDescriptor{descriptor}, conf.callbacks, {conf.arch_version, conf.define_unpredictable_behaviour, conf.hook_hint_instructions, conf.fold_conditional_branches, KeepsConditionalInstructionsInBlocks(), KeepsSideExits(), FollowsJumps()});

    Optimization::PolyfillPass(ir_block, {});
    Optimization::NamingPass(ir_block);
    if (conf.pin_guest_registers && conf.guest_flags_in_host_flags) {
        ForwardComparisonFlags(ir_block);
    }
    if (conf.HasOptimization(OptimizationFlag::GetSetElimination)) {
        Optimization::A32GetSetElimination(ir_block, {.convert_nzc_to_nz = true});
        Optimization::DeadCodeElimination(ir_block);
    }
    if (conf.HasOptimization(OptimizationFlag::ConstProp)) {
        if (conf.fold_read_only_loads) {
            Optimization::A32ConstantMemoryReads(ir_block, conf.callbacks);
        }
        Optimization::ConstantPropagation(ir_block);
        Optimization::DeadCodeElimination(ir_block);
    }
    if (SharesHostAddresses()) {
        // Not for an access that has been found to fault where it is made directly: that one
        // goes by way of the page table, with its guest address
        Optimization::A32ShareHostAddresses(ir_block, [&](const IR::Inst& access) {
            return fastmem_manager.ShouldFastmem(DoNotFastmemMarker{ir_block.Location(), access.GetName()});
        });
        Optimization::DeadCodeElimination(ir_block);
    }
    Optimization::IdentityRemovalPass(ir_block);
    Optimization::VerificationPass(ir_block);

    return ir_block;
}

bool A32AddressSpace::SharesHostAddresses() const {
    // (An access is made at the host address without a look at the guest address: only where
    // every guest address has its place in the host's view of the address space)
    // (as it does for this guest: all 32 bits of an address, see the emit configuration)
    return conf.share_host_addresses && conf.fastmem_pointer.has_value() && fastmem_manager.SupportsFastmem();
}

void A32AddressSpace::InvalidateCacheRanges(const boost::icl::interval_set<u32>& ranges) {
    InvalidateBasicBlocks(block_ranges.Take(ranges));
}

void A32AddressSpace::EmitPrelude() {
    using namespace oaknut::util;

    UnprotectCodeMemory();

    prelude_info.read_memory_8 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead8>(code, conf.callbacks);
    prelude_info.read_memory_16 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead16>(code, conf.callbacks);
    prelude_info.read_memory_32 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead32>(code, conf.callbacks);
    prelude_info.read_memory_64 = EmitCallTrampoline<&A32::UserCallbacks::MemoryRead64>(code, conf.callbacks);
    const bool keep_flags = conf.pin_guest_registers && conf.guest_flags_in_host_flags;
    const bool keep_fp_status = conf.fp_status_in_host;
    prelude_info.wrapped_read_memory_8 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead8>(code, conf.callbacks, keep_flags, keep_fp_status, 8);
    prelude_info.wrapped_read_memory_16 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead16>(code, conf.callbacks, keep_flags, keep_fp_status, 16);
    prelude_info.wrapped_read_memory_32 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead32>(code, conf.callbacks, keep_flags, keep_fp_status, 32);
    prelude_info.wrapped_read_memory_64 = EmitWrappedReadCallTrampoline<&A32::UserCallbacks::MemoryRead64>(code, conf.callbacks, keep_flags, keep_fp_status, 64);
    prelude_info.exclusive_read_memory_8 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead8, u8>(code, conf);
    prelude_info.exclusive_read_memory_16 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead16, u16>(code, conf);
    prelude_info.exclusive_read_memory_32 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead32, u32>(code, conf);
    prelude_info.exclusive_read_memory_64 = EmitExclusiveReadCallTrampoline<&A32::UserCallbacks::MemoryRead64, u64>(code, conf);
    prelude_info.write_memory_8 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite8>(code, conf.callbacks);
    prelude_info.write_memory_16 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite16>(code, conf.callbacks);
    prelude_info.write_memory_32 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite32>(code, conf.callbacks);
    prelude_info.write_memory_64 = EmitCallTrampoline<&A32::UserCallbacks::MemoryWrite64>(code, conf.callbacks);
    prelude_info.wrapped_write_memory_8 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite8>(code, conf.callbacks, keep_flags, keep_fp_status);
    prelude_info.wrapped_write_memory_16 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite16>(code, conf.callbacks, keep_flags, keep_fp_status);
    prelude_info.wrapped_write_memory_32 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite32>(code, conf.callbacks, keep_flags, keep_fp_status);
    prelude_info.wrapped_write_memory_64 = EmitWrappedWriteCallTrampoline<&A32::UserCallbacks::MemoryWrite64>(code, conf.callbacks, keep_flags, keep_fp_status);
    prelude_info.exclusive_write_memory_8 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive8, u8>(code, conf);
    prelude_info.exclusive_write_memory_16 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive16, u16>(code, conf);
    prelude_info.exclusive_write_memory_32 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive32, u32>(code, conf);
    prelude_info.exclusive_write_memory_64 = EmitExclusiveWriteCallTrampoline<&A32::UserCallbacks::MemoryWriteExclusive64, u64>(code, conf);
    prelude_info.call_svc = EmitCallTrampoline<&A32::UserCallbacks::CallSVC>(code, conf.callbacks);
    prelude_info.exception_raised = EmitCallTrampoline<&A32::UserCallbacks::ExceptionRaised>(code, conf.callbacks);
    prelude_info.isb_raised = EmitCallTrampoline<&A32::UserCallbacks::InstructionSynchronizationBarrierRaised>(code, conf.callbacks);
    prelude_info.add_ticks = EmitCallTrampoline<&A32::UserCallbacks::AddTicks>(code, conf.callbacks);
    prelude_info.get_ticks_remaining = EmitCallTrampoline<&A32::UserCallbacks::GetTicksRemaining>(code, conf.callbacks);

    oaknut::Label return_from_run_code, l_return_to_dispatcher;

    prelude_info.run_code = code.xptr<PreludeInfo::RunCodeFuncType>();
    {
        ABI_PushRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));

        code.MOV(X19, X0);
        code.MOV(Xstate, X1);
        code.MOV(Xhalt, X2);
        if (conf.page_table) {
            code.MOV(Xpagetable, mcl::bit_cast<u64>(conf.page_table));
        }
        if (conf.fastmem_pointer) {
            code.MOV(Xfastmem, *conf.fastmem_pointer);
        }

        if (conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
            code.LDR(Xscratch0, l_return_to_dispatcher);
            for (size_t i = 0; i < RSBCount; i++) {
                code.STR(Xscratch0, SP, offsetof(StackLayout, rsb) + offsetof(RSBEntry, code_ptr) + i * sizeof(RSBEntry));
            }
        }
        if (LooksUpBlocksInPlace()) {
            code.MOV(Xscratch0, mcl::bit_cast<u64>(fast_dispatch_table.data()));
            code.STR(Xscratch0, SP, offsetof(StackLayout, fast_dispatch_table));
        }

        if (conf.enable_cycle_counting) {
            code.BL(prelude_info.get_ticks_remaining);
            code.MOV(Xticks, X0);
            code.STR(Xticks, SP, offsetof(StackLayout, cycles_to_run));
            if (conf.pin_guest_registers) {
                // Kept one lower than what is left: "none left" is then the sign of the count,
                // which a block tests without a comparison and without touching the flags
                code.SUB(Xticks, Xticks, 1);
            }
        }

        code.LDR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));
        code.AND(Wscratch0, Wscratch0, 0xffff0000);
        code.MRS(Xscratch1, oaknut::SystemReg::FPCR);
        code.STR(Wscratch1, SP, offsetof(StackLayout, save_host_fpcr));
        code.MSR(oaknut::SystemReg::FPCR, Xscratch0);
        if (keep_fp_status) {
            // The guest's cumulative floating point flags come into the host's register, where
            // its floating point instructions add to them; the way out puts them back
            code.LDR(Wscratch0, Xstate, offsetof(A32JitState, fpsr));
            code.MSR(oaknut::SystemReg::FPSR, Xscratch0);
        }

        if (conf.pin_guest_registers) {
            // The guest's registers come into the host's, where every block expects them; the
            // way out below puts them back
            code.MOV(Xscratch2, X19);
            EmitLoadGuestRegisters(code, offsetof(A32JitState, regs));
            if (conf.pin_guest_fp_registers) {
                EmitLoadGuestFpRegisters(code, offsetof(A32JitState, ext_regs));
            }
            if (keep_flags) {
                code.LDR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
                code.MSR(oaknut::SystemReg::NZCV, Xscratch0);
            }
        }

        code.LDAR(Wscratch0, Xhalt);
        code.CBNZ(Wscratch0, return_from_run_code);

        code.BR(conf.pin_guest_registers ? Xscratch2 : X19);
    }

    prelude_info.step_code = code.xptr<PreludeInfo::RunCodeFuncType>();
    {
        ABI_PushRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));

        code.MOV(X19, X0);
        code.MOV(Xstate, X1);
        code.MOV(Xhalt, X2);
        if (conf.page_table) {
            code.MOV(Xpagetable, mcl::bit_cast<u64>(conf.page_table));
        }
        if (conf.fastmem_pointer) {
            code.MOV(Xfastmem, *conf.fastmem_pointer);
        }

        if (conf.HasOptimization(OptimizationFlag::ReturnStackBuffer)) {
            code.LDR(Xscratch0, l_return_to_dispatcher);
            for (size_t i = 0; i < RSBCount; i++) {
                code.STR(Xscratch0, SP, offsetof(StackLayout, rsb) + offsetof(RSBEntry, code_ptr) + i * sizeof(RSBEntry));
            }
        }
        if (LooksUpBlocksInPlace()) {
            code.MOV(Xscratch0, mcl::bit_cast<u64>(fast_dispatch_table.data()));
            code.STR(Xscratch0, SP, offsetof(StackLayout, fast_dispatch_table));
        }

        if (conf.enable_cycle_counting) {
            code.MOV(Xticks, 1);
            code.STR(Xticks, SP, offsetof(StackLayout, cycles_to_run));
            if (conf.pin_guest_registers) {
                code.SUB(Xticks, Xticks, 1);
            }
        }

        code.LDR(Wscratch0, Xstate, offsetof(A32JitState, upper_location_descriptor));
        code.AND(Wscratch0, Wscratch0, 0xffff0000);
        code.MRS(Xscratch1, oaknut::SystemReg::FPCR);
        code.STR(Wscratch1, SP, offsetof(StackLayout, save_host_fpcr));
        code.MSR(oaknut::SystemReg::FPCR, Xscratch0);
        if (keep_fp_status) {
            // The guest's cumulative floating point flags come into the host's register, where
            // its floating point instructions add to them; the way out puts them back
            code.LDR(Wscratch0, Xstate, offsetof(A32JitState, fpsr));
            code.MSR(oaknut::SystemReg::FPSR, Xscratch0);
        }

        if (conf.pin_guest_registers) {
            code.MOV(Xscratch2, X19);
            EmitLoadGuestRegisters(code, offsetof(A32JitState, regs));
            if (conf.pin_guest_fp_registers) {
                EmitLoadGuestFpRegisters(code, offsetof(A32JitState, ext_regs));
            }
            if (keep_flags) {
                code.LDR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
                code.MSR(oaknut::SystemReg::NZCV, Xscratch0);
            }
        }

        oaknut::Label step_hr_loop;
        code.l(step_hr_loop);
        code.LDAXR(Wscratch0, Xhalt);
        code.CBNZ(Wscratch0, return_from_run_code);
        code.ORR(Wscratch0, Wscratch0, static_cast<u32>(HaltReason::Step));
        code.STLXR(Wscratch1, Wscratch0, Xhalt);
        code.CBNZ(Wscratch1, step_hr_loop);

        code.BR(conf.pin_guest_registers ? Xscratch2 : X19);
    }

    prelude_info.return_to_dispatcher = code.xptr<void*>();
    {
        oaknut::Label l_this, l_addr;

        code.LDAR(Wscratch0, Xhalt);
        code.CBNZ(Wscratch0, return_from_run_code);

        if (conf.enable_cycle_counting) {
            if (conf.pin_guest_registers) {
                code.TBNZ(Xticks, 63, return_from_run_code);
            } else {
                code.CMP(Xticks, 0);
                code.B(LE, return_from_run_code);
            }
        }

        oaknut::Label l_table, l_not_in_table;
        const bool fast_dispatch = conf.HasOptimization(OptimizationFlag::FastDispatch);

        if (fast_dispatch) {
            // The block for where the guest is now, if it is the one this was last asked for
            // with these low bits of the address: found without leaving generated code. The
            // program counter and the upper half of the location are next to each other.
            static_assert(offsetof(A32JitState, regs) + 16 * sizeof(u32) == offsetof(A32JitState, upper_location_descriptor));
            static_assert(sizeof(FastDispatchEntry) == 16 && offsetof(FastDispatchEntry, code_ptr) == 8);
            code.LDUR(X0, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));
            code.LDR(Xscratch0, l_table);
            // FastDispatchSlotOf
            code.EOR(X1, X0, X0, LSL, FastDispatchBits);
            code.UBFX(X1, X1, 2, FastDispatchBits);
            code.ADD(Xscratch0, Xscratch0, X1, LSL, 4);
            code.LDP(X2, X3, Xscratch0, 0);
            if (keep_flags) {
                code.EOR(X2, X2, X0);
                code.CBNZ(X2, l_not_in_table);
            } else {
                code.CMP(X2, X0);
                code.B(NE, l_not_in_table);
            }
            code.BR(X3);
            code.l(l_not_in_table);
        }

        if (conf.pin_guest_registers) {
            // The call keeps only some of the host registers the guest's are in
            EmitStoreGuestRegisters(code, offsetof(A32JitState, regs));
            if (conf.pin_guest_fp_registers) {
                EmitStoreGuestFpRegisters(code, offsetof(A32JitState, ext_regs));
            }
            if (keep_flags) {
                code.MRS(Xscratch0, oaknut::SystemReg::NZCV);
                code.STR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
            }
        }
        if (keep_fp_status) {
            code.MRS(Xscratch0, oaknut::SystemReg::FPSR);
            code.STR(Wscratch0, Xstate, offsetof(A32JitState, fpsr));
        }
        code.LDR(X0, l_this);
        code.MOV(X1, Xstate);
        code.LDR(Xscratch0, l_addr);
        code.BLR(Xscratch0);
        if (keep_fp_status) {
            code.LDR(Wscratch0, Xstate, offsetof(A32JitState, fpsr));
            code.MSR(oaknut::SystemReg::FPSR, Xscratch0);
        }
        if (conf.pin_guest_registers) {
            EmitLoadGuestRegisters(code, offsetof(A32JitState, regs));
            if (conf.pin_guest_fp_registers) {
                EmitLoadGuestFpRegisters(code, offsetof(A32JitState, ext_regs));
            }
            if (keep_flags) {
                code.LDR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
                code.MSR(oaknut::SystemReg::NZCV, Xscratch0);
            }
        }
        code.BR(X0);

        const auto fn = [](A32AddressSpace& self, A32JitState& context) -> CodePtr {
            const IR::LocationDescriptor descriptor = context.GetLocationDescriptor();
            const CodePtr entry_point = self.GetOrEmit(descriptor);
            // Making room for a new block may have emptied the table: this goes in after
            self.NoteForFastDispatch(descriptor, entry_point);
            return entry_point;
        };

        code.align(8);
        code.l(l_this);
        code.dx(mcl::bit_cast<u64>(this));
        code.l(l_addr);
        code.dx(mcl::bit_cast<u64>(Common::FptrCast(fn)));
        if (fast_dispatch) {
            code.l(l_table);
            code.dx(mcl::bit_cast<u64>(fast_dispatch_table.data()));
        }
    }

    prelude_info.return_from_run_code = code.xptr<void*>();
    {
        code.l(return_from_run_code);

        if (conf.pin_guest_registers) {
            EmitStoreGuestRegisters(code, offsetof(A32JitState, regs));
            if (conf.pin_guest_fp_registers) {
                EmitStoreGuestFpRegisters(code, offsetof(A32JitState, ext_regs));
            }
            if (keep_flags) {
                code.MRS(Xscratch0, oaknut::SystemReg::NZCV);
                code.STR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
            }
        }

        if (keep_fp_status) {
            code.MRS(Xscratch0, oaknut::SystemReg::FPSR);
            code.STR(Wscratch0, Xstate, offsetof(A32JitState, fpsr));
        }

        if (conf.enable_cycle_counting) {
            code.LDR(X1, SP, offsetof(StackLayout, cycles_to_run));
            code.SUB(X1, X1, Xticks);
            if (conf.pin_guest_registers) {
                code.SUB(X1, X1, 1);
            }
            code.BL(prelude_info.add_ticks);
        }

        code.LDR(Wscratch0, SP, offsetof(StackLayout, save_host_fpcr));
        code.MSR(oaknut::SystemReg::FPCR, Xscratch0);

        oaknut::Label exit_hr_loop;
        code.l(exit_hr_loop);
        code.LDAXR(W0, Xhalt);
        code.STLXR(Wscratch0, WZR, Xhalt);
        code.CBNZ(Wscratch0, exit_hr_loop);

        ABI_PopRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));
        code.RET();
    }

    code.align(8);
    code.l(l_return_to_dispatcher);
    code.dx(mcl::bit_cast<u64>(prelude_info.return_to_dispatcher));

    prelude_info.end_of_prelude = code.offset();

    mem.invalidate_all();
    ProtectCodeMemory();
}

bool A32AddressSpace::KeepsConditionalInstructionsInBlocks() const {
    return conf.conditional_instructions_in_blocks && conf.pin_guest_registers && conf.guest_flags_in_host_flags;
}

bool A32AddressSpace::FollowsJumps() const {
    // (Where the time is looked at on every way out of a block, as without the guest's
    // registers in the host's, nothing rests on which way a jump goes: kept to the one case
    // all the same, so that the code as it was stays as it was)
    return conf.follow_jumps && conf.pin_guest_registers;
}

bool A32AddressSpace::KeepsSideExits() const {
    // The way out tests the host's flags and leaves with the guest's registers where they are
    return conf.side_exits && conf.pin_guest_registers && conf.guest_flags_in_host_flags;
}

bool A32AddressSpace::LooksUpBlocksInPlace() const {
    // The time is looked at the way pinned registers have it counted, and the table is the
    // dispatcher's
    return conf.look_up_blocks_in_place && conf.pin_guest_registers && conf.enable_cycle_counting && conf.HasOptimization(OptimizationFlag::FastDispatch);
}

EmitConfig A32AddressSpace::GetEmitConfig() {
    return EmitConfig{
        .optimizations = conf.unsafe_optimizations ? conf.optimizations : conf.optimizations & all_safe_optimizations,

        .hook_isb = conf.hook_isb,

        .cntfreq_el0{},
        .ctr_el0{},
        .dczid_el0{},
        .tpidrro_el0{},
        .tpidr_el0{},

        .check_halt_on_memory_access = conf.check_halt_on_memory_access,

        .page_table_pointer = mcl::bit_cast<u64>(conf.page_table),
        .page_table_address_space_bits = 32,
        .page_table_pointer_mask_bits = conf.page_table_pointer_mask_bits,
        .silently_mirror_page_table = true,
        .absolute_offset_page_table = conf.absolute_offset_page_table,
        .detect_misaligned_access_via_page_table = conf.detect_misaligned_access_via_page_table,
        .only_detect_misalignment_via_page_table_on_page_boundary = conf.only_detect_misalignment_via_page_table_on_page_boundary,

        .fastmem_pointer = conf.fastmem_pointer,
        .recompile_on_fastmem_failure = conf.recompile_on_fastmem_failure,
        .fastmem_address_space_bits = 32,
        .silently_mirror_fastmem = true,

        .wall_clock_cntpct = conf.wall_clock_cntpct,
        .enable_cycle_counting = conf.enable_cycle_counting,

        .always_little_endian = conf.always_little_endian,

        .descriptor_to_fpcr = [](const IR::LocationDescriptor& location) { return FP::FPCR{A32::LocationDescriptor{location}.FPSCR().Value()}; },
        .emit_cond = EmitA32Cond,
        .emit_condition_failed_terminal = EmitA32ConditionFailedTerminal,
        .emit_terminal = EmitA32Terminal,
        .emit_check_memory_abort = EmitA32CheckMemoryAbort,

        .state_nzcv_offset = offsetof(A32JitState, cpsr_nzcv),
        .state_fpsr_offset = offsetof(A32JitState, fpsr),
        .state_exclusive_state_offset = offsetof(A32JitState, exclusive_state),

        .coprocessors = conf.coprocessors,

        .very_verbose_debugging_output = conf.very_verbose_debugging_output,

        .pin_guest_registers = conf.pin_guest_registers,
        .state_regs_offset = offsetof(A32JitState, regs),
        .write_into_guest_registers = conf.pin_guest_registers && conf.write_into_guest_registers,
        .guest_flags_in_host = conf.pin_guest_registers && conf.guest_flags_in_host_flags,
        .guest_fp_status_in_host = conf.fp_status_in_host,
        .fp_registers_through_general = conf.fp_registers_through_general,
        .look_up_blocks_in_place = LooksUpBlocksInPlace(),
        .pin_guest_fp_registers = conf.pin_guest_registers && conf.pin_guest_fp_registers,
        .state_ext_regs_offset = offsetof(A32JitState, ext_regs),
    };
}

namespace {

// A stored block: this header, then the guest code it was translated from (num_guest_words
// 32-bit words), the relocations (offset and target), the block relocations (for each of
// num_block_targets locations: the location, a count, and that many pairs of offset and type),
// the absolute relocations (offset and identifier of the pointer), the fastmem patches (offset
// of the access, number of its instruction in the block's IR, offset of its fallback code and
// whether a fault has the block made anew) and the host code.
struct StoredBlockHeader {
    u32 magic;
    u32 start_pc;
    u32 end_pc;
    u32 num_guest_words;
    u32 num_relocations;
    u32 num_block_targets;
    u32 num_absolute_relocations;
    u32 code_size;
    u32 num_fastmem_patches;
    u32 reserved;
    /// The stretches of guest code it was translated from, where there are several: that many
    /// pairs of first address and end follow the header, and the guest code is that of all of
    /// them, one after the other. Zero for a block of one stretch (start_pc to end_pc).
    u32 num_stretches;
    /// The words of guest memory the code holds as constants (IR::Block::ConstantWords): that
    /// many addresses follow the stretches, and the words themselves follow the guest code
    /// (and are counted in num_guest_words). Checked against memory like the code.
    u32 num_constant_words;
};

// Changes with what a stored block looks like and with what the code of a block relies on
constexpr u32 STORED_BLOCK_MAGIC = 0x35424A44;  // "DJB5"
/// More of them in one block than this and the block is not stored
constexpr u32 MOST_STORED_CONSTANT_WORDS = 64;

/// And with where the code expects the guest's state: a block made for one way of keeping it
/// is of no use to a recompiler set up for another. A block says which it was made for.
u32 StoredBlockKind(const A32::UserConfig& conf) {
    u32 kind = 0;
    if (conf.pin_guest_registers) {
        kind |= 1;
    }
    if (conf.pin_guest_registers && conf.write_into_guest_registers) {
        kind |= 2;
    }
    if (conf.fold_conditional_branches) {
        kind |= 4;
    }
    if (conf.pin_guest_registers && conf.guest_flags_in_host_flags) {
        kind |= 8;
    }
    if (conf.fp_status_in_host) {
        kind |= 16;
    }
    if (conf.fp_registers_through_general) {
        kind |= 32;
    }
    if (conf.look_up_blocks_in_place && conf.pin_guest_registers && conf.enable_cycle_counting && conf.HasOptimization(OptimizationFlag::FastDispatch)) {
        kind |= 64;
    }
    if (conf.pin_guest_registers && conf.pin_guest_fp_registers) {
        kind |= 128;
    }
    if (conf.conditional_instructions_in_blocks && conf.pin_guest_registers && conf.guest_flags_in_host_flags) {
        kind |= 256;
    }
    if (conf.side_exits && conf.pin_guest_registers && conf.guest_flags_in_host_flags) {
        kind |= 512;
    }
    if (conf.follow_jumps && conf.pin_guest_registers) {
        kind |= 1024;
    }
    // (A block made with constants in place of loads is as right without the setting, and one
    // made without is as right with it: but only blocks of the setting in force show what the
    // setting does)
    if (conf.fold_read_only_loads) {
        kind |= 2048;
    }
    if (conf.share_host_addresses) {
        kind |= 4096;
    }
    return kind;
}

class BlockWriter {
public:
    template<typename T>
    void Write(const T& value) {
        const auto* bytes = reinterpret_cast<const std::byte*>(&value);
        data.insert(data.end(), bytes, bytes + sizeof(T));
    }

    void WriteBytes(const void* bytes, size_t size) {
        const auto* begin = static_cast<const std::byte*>(bytes);
        data.insert(data.end(), begin, begin + size);
    }

    std::vector<std::byte> data;
};

class BlockReader {
public:
    explicit BlockReader(std::span<const std::byte> data)
            : data(data) {}

    template<typename T>
    bool Read(T& value) {
        if (data.size() - position < sizeof(T)) {
            return false;
        }
        std::memcpy(&value, data.data() + position, sizeof(T));
        position += sizeof(T);
        return true;
    }

    std::span<const std::byte> ReadBytes(size_t size) {
        if (data.size() - position < size) {
            return {};
        }
        const auto bytes = data.subspan(position, size);
        position += size;
        return bytes;
    }

private:
    std::span<const std::byte> data;
    size_t position = 0;
};

}  // namespace

bool A32AddressSpace::ReadGuestCode(u32 start_pc, u32 end_pc, std::vector<u32>& words) const {
    words.clear();
    if (end_pc <= start_pc) {
        return false;
    }
    for (u64 address = start_pc & ~u32(3); address < end_pc; address += 4) {
        const std::optional<u32> word = conf.callbacks->MemoryReadCode(static_cast<u32>(address));
        if (!word) {
            return false;
        }
        words.push_back(*word);
    }
    return true;
}

void A32AddressSpace::StoreInCodeCache(const IR::Block& block, const EmittedBlockInfo& block_info) {
    if (!conf.code_cache || block_info.position_dependent || block_info.demoted_access) {
        return;
    }

    const A32::LocationDescriptor descriptor{block.Location()};
    const A32::LocationDescriptor end_location{block.EndLocation()};
    std::vector<std::pair<u32, u32>> stretches;
    for (const auto& stretch : block.Stretches()) {
        if (stretch.second > stretch.first) {
            stretches.push_back(stretch);
        }
    }
    std::vector<u32> guest_words;
    if (stretches.empty()) {
        if (!ReadGuestCode(descriptor.PC(), end_location.PC(), guest_words)) {
            return;
        }
    } else {
        std::vector<u32> part;
        for (const auto& [first, end] : stretches) {
            if (!ReadGuestCode(first, end, part)) {
                return;
            }
            guest_words.insert(guest_words.end(), part.begin(), part.end());
        }
    }
    // And the words it holds as constants, as they are now (they were read a moment ago)
    const std::vector<u32>& constant_words = block.ConstantWords();
    if (constant_words.size() > MOST_STORED_CONSTANT_WORDS) {
        return;
    }
    for (const u32 address : constant_words) {
        const std::optional<u32> word = conf.callbacks->MemoryReadCode(address);
        if (!word) {
            return;
        }
        guest_words.push_back(*word);
    }

    std::vector<std::pair<s32, u64>> absolute_relocations;
    for (const AbsoluteRelocation& relocation : block_info.absolute_relocations) {
        const std::optional<u64> id = conf.code_cache->PointerToId(relocation.pointer);
        if (!id) {
            return;
        }
        absolute_relocations.emplace_back(static_cast<s32>(relocation.code_offset), *id);
    }

    BlockWriter writer;
    writer.Write(StoredBlockHeader{
        .magic = STORED_BLOCK_MAGIC,
        .start_pc = descriptor.PC(),
        .end_pc = end_location.PC(),
        .num_guest_words = static_cast<u32>(guest_words.size()),
        .num_relocations = static_cast<u32>(block_info.relocations.size()),
        .num_block_targets = static_cast<u32>(block_info.block_relocations.size()),
        .num_absolute_relocations = static_cast<u32>(absolute_relocations.size()),
        .code_size = static_cast<u32>(block_info.size),
        .num_fastmem_patches = static_cast<u32>(block_info.fastmem_patch_info.size()),
        .reserved = StoredBlockKind(conf),
        .num_stretches = static_cast<u32>(stretches.size()),
        .num_constant_words = static_cast<u32>(constant_words.size()),
    });
    for (const auto& [first, end] : stretches) {
        writer.Write(first);
        writer.Write(end);
    }
    for (const u32 address : constant_words) {
        writer.Write(address);
    }
    writer.WriteBytes(guest_words.data(), guest_words.size() * sizeof(u32));
    for (const Relocation& relocation : block_info.relocations) {
        writer.Write(static_cast<s32>(relocation.code_offset));
        writer.Write(static_cast<u32>(relocation.target));
    }
    for (const auto& [target, list] : block_info.block_relocations) {
        writer.Write(target.Value());
        writer.Write(static_cast<u32>(list.size()));
        for (const BlockRelocation& relocation : list) {
            writer.Write(static_cast<s32>(relocation.code_offset));
            writer.Write(static_cast<u32>(relocation.type));
        }
    }
    for (const auto& [offset, id] : absolute_relocations) {
        writer.Write(offset);
        writer.Write(id);
    }
    // An access through the host's MMU: where it is, which instruction of the block it belongs to
    // (a fault there marks that instruction), and where its fallback code starts
    for (const auto& [offset, patch] : block_info.fastmem_patch_info) {
        writer.Write(static_cast<s32>(offset));
        writer.Write(static_cast<u32>(std::get<1>(patch.marker)));
        writer.Write(static_cast<s32>(patch.fc.call_pc - mcl::bit_cast<u64>(block_info.entry_point)));
        writer.Write(static_cast<u32>(patch.recompile ? 1 : 0));
    }
    writer.WriteBytes(block_info.entry_point, block_info.size);

    conf.code_cache->Store(block.Location().Value(), writer.data);
}

CodePtr A32AddressSpace::EmitFromCodeCache(IR::LocationDescriptor descriptor) {
    if (!conf.code_cache) {
        return nullptr;
    }

    std::vector<u32> guest_words;
    for (size_t index = 0;; index++) {
        const std::span<const std::byte> stored = conf.code_cache->Lookup(descriptor.Value(), index);
        if (stored.empty()) {
            return nullptr;
        }

        BlockReader reader{stored};
        StoredBlockHeader header;
        if (!reader.Read(header) || header.magic != STORED_BLOCK_MAGIC || header.reserved != StoredBlockKind(conf) || header.start_pc != A32::LocationDescriptor{descriptor}.PC()) {
            continue;
        }

        std::vector<std::pair<u32, u32>> stretches;
        bool stretches_read = header.num_stretches <= 16;
        for (u32 i = 0; i < header.num_stretches && stretches_read; i++) {
            u32 first;
            u32 end;
            stretches_read = reader.Read(first) && reader.Read(end) && end > first;
            stretches.emplace_back(first, end);
        }
        if (!stretches_read) {
            continue;
        }
        std::vector<u32> constant_words;
        bool constants_read = header.num_constant_words <= MOST_STORED_CONSTANT_WORDS;
        for (u32 i = 0; i < header.num_constant_words && constants_read; i++) {
            u32 address;
            constants_read = reader.Read(address) && (address & 3) == 0;
            constant_words.push_back(address);
        }
        if (!constants_read) {
            continue;
        }

        // Only code made from what is in guest memory now is of use
        const auto stored_words = reader.ReadBytes(header.num_guest_words * sizeof(u32));
        if (stored_words.empty()) {
            continue;
        }
        if (stretches.empty()) {
            if (!ReadGuestCode(header.start_pc, header.end_pc, guest_words)) {
                continue;
            }
        } else {
            std::vector<u32> part;
            bool readable = true;
            guest_words.clear();
            for (const auto& [first, end] : stretches) {
                readable = readable && ReadGuestCode(first, end, part);
                guest_words.insert(guest_words.end(), part.begin(), part.end());
            }
            if (!readable) {
                continue;
            }
        }
        // (And the words it holds as constants)
        bool constants_readable = true;
        for (const u32 address : constant_words) {
            const std::optional<u32> word = conf.callbacks->MemoryReadCode(address);
            if (!word) {
                constants_readable = false;
                break;
            }
            guest_words.push_back(*word);
        }
        if (!constants_readable) {
            continue;
        }
        if (guest_words.size() != header.num_guest_words || std::memcmp(guest_words.data(), stored_words.data(), stored_words.size()) != 0) {
            continue;
        }

        EmittedBlockInfo block_info{};
        bool valid = true;
        for (u32 i = 0; i < header.num_relocations && valid; i++) {
            s32 offset;
            u32 target;
            valid = reader.Read(offset) && reader.Read(target) && offset >= 0 && static_cast<u32>(offset) + 4 <= header.code_size && target <= static_cast<u32>(LinkTarget::GetTicksRemaining);
            block_info.relocations.emplace_back(Relocation{offset, static_cast<LinkTarget>(target)});
        }
        for (u32 i = 0; i < header.num_block_targets && valid; i++) {
            u64 target;
            u32 count;
            valid = reader.Read(target) && reader.Read(count);
            std::vector<BlockRelocation>& list = block_info.block_relocations[IR::LocationDescriptor{target}];
            for (u32 j = 0; j < count && valid; j++) {
                s32 offset;
                u32 type;
                valid = reader.Read(offset) && reader.Read(type) && offset >= 0 && static_cast<u32>(offset) + 8 <= header.code_size && type <= static_cast<u32>(BlockRelocationType::MoveToScratch1);
                list.emplace_back(BlockRelocation{offset, static_cast<BlockRelocationType>(type)});
            }
        }
        for (u32 i = 0; i < header.num_absolute_relocations && valid; i++) {
            s32 offset;
            u64 id;
            valid = reader.Read(offset) && reader.Read(id) && offset >= 0 && static_cast<u32>(offset) + 16 <= header.code_size;
            const std::optional<u64> pointer = valid ? conf.code_cache->IdToPointer(id) : std::nullopt;
            valid = valid && pointer.has_value();
            block_info.absolute_relocations.emplace_back(AbsoluteRelocation{offset, pointer.value_or(0)});
        }
        for (u32 i = 0; i < header.num_fastmem_patches && valid; i++) {
            s32 offset;
            u32 inst;
            s32 fallback;
            u32 recompile;
            valid = reader.Read(offset) && reader.Read(inst) && reader.Read(fallback) && reader.Read(recompile) && offset >= 0 && static_cast<u32>(offset) + 4 <= header.code_size && fallback >= 0 && static_cast<u32>(fallback) + 4 <= header.code_size;
            // Of use only with host MMU access set up now as it was then, and not if one of the
            // accesses has faulted since: the block is then made anew without it
            const DoNotFastmemMarker marker{descriptor, inst};
            valid = valid && conf.fastmem_pointer.has_value() && fastmem_manager.SupportsFastmem() && fastmem_manager.ShouldFastmem(marker);
            // The fallback's address is filled in where the code is placed, see EmitStoredBlock
            block_info.fastmem_patch_info.emplace(offset, FastmemPatchInfo{marker, FakeCall{static_cast<u64>(fallback)}, recompile != 0});
        }
        const auto stored_code = reader.ReadBytes(header.code_size);
        if (!valid || stored_code.empty() || header.code_size % 4 != 0) {
            continue;
        }

        const CodePtr entry_point = EmitStoredBlock(descriptor, stored_code, std::move(block_info));
        if (stretches.empty()) {
            block_ranges.Add(header.start_pc, header.end_pc - 1, descriptor);
        } else {
            for (const auto& [first, end] : stretches) {
                block_ranges.Add(first, end - 1, descriptor);
            }
        }
        for (const u32 address : constant_words) {
            block_ranges.Add(address, address + 3, descriptor);
        }
        return entry_point;
    }
}

void A32AddressSpace::RegisterNewBasicBlock(const IR::Block& block, const EmittedBlockInfo&) {
    const A32::LocationDescriptor descriptor{block.Location()};
    // A change of a word the block holds as a constant throws the block away like a change of
    // its code
    for (const u32 address : block.ConstantWords()) {
        block_ranges.Add(address, address + 3, descriptor);
    }
    if (!block.Stretches().empty()) {
        for (const auto& [first, end] : block.Stretches()) {
            if (end > first) {
                block_ranges.Add(first, end - 1, descriptor);
            }
        }
        return;
    }
    const A32::LocationDescriptor end_location{block.EndLocation()};
    // (A block that runs over the top of the address space, its end below its start, was an
    // empty interval to the map this replaces: no memory is written there)
    if (end_location.PC() > descriptor.PC()) {
        block_ranges.Add(descriptor.PC(), end_location.PC() - 1, descriptor);
    }
}

}  // namespace Dynarmic::Backend::Arm64
