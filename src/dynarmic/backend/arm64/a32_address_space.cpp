/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/a32_address_space.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

#include <fmt/format.h>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "dynarmic/backend/arm64/a32_jitstate.h"
#include "dynarmic/backend/arm64/a32_translated_ahead.h"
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
        : AddressSpace(conf.code_cache_size, conf.translate_directly)
        , conf(conf) {
    fastmem_manager.SetFaultsBeforeSlowWay(conf.fastmem_faults_before_recompile);
    if (TranslatesDirectly() && conf.tables_of_code_by_address && mem.IsLow()) {
        auto table = std::make_unique<EntryTable>();
        if (table->IsValid()) {
            first_entry_table = std::move(table);
            has_entry_tables = true;
        }
    }
    PrepareDirectTranslator();
    EmitPrelude();
    if (has_entry_tables) {
        watchdog = std::make_unique<RunWatchdog>([this] {
            std::scoped_lock lock{entry_tables_mutex};
            for (auto& [mode, table] : entry_tables) {
                table->Close();
            }
            if (shared_entry_table) {
                shared_entry_table->Close();
            }
        });
    }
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
    A32::TranslationOptions options{conf.arch_version, conf.define_unpredictable_behaviour, conf.hook_hint_instructions, conf.fold_conditional_branches, KeepsConditionalInstructionsInBlocks()};
    if (direct_translator && !A32::LocationDescriptor{descriptor}.TFlag()) {
        // This is for what the direct translator has no code for: up to where it has
        options.stop_before = [this, location = A32::LocationDescriptor{descriptor}](u32 pc, u32 instruction) {
            return direct_translator->Supports(location, pc, instruction);
        };
    }
    IR::Block ir_block = A32::Translate(A32::LocationDescriptor{descriptor}, conf.callbacks, options);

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
    if (!direct_translator) {
        return;
    }

    // What is made directly is in much larger pieces, and there are far fewer of them: all of them
    // are looked at, if anything of theirs is in pages that have changed
    const bool any = std::any_of(ranges.begin(), ranges.end(), [this](const auto& range) {
        for (u64 page = boost::icl::first(range) >> 12; page <= boost::icl::last(range) >> 12; page++) {
            if (direct_pages[page / 64] >> (page % 64) & 1) {
                return true;
            }
        }
        return false;
    });
    if (!any) {
        return;
    }
    tsl::robin_set<IR::LocationDescriptor> gone;
    for (const PlacedCode& placed : placed_code) {
        const Direct::KeptRegion* const region = placed.info->region;
        if (!region) {
            continue;
        }
        const bool changed = std::any_of(region->guest_ranges.begin(), region->guest_ranges.end(), [&](const auto& part) {
            return boost::icl::intersects(ranges, boost::icl::discrete_interval<u32>::closed(part.first, part.second));
        });
        const CodePtr current = changed ? Get(placed.location) : nullptr;
        if (current && placed.info->Holds(current)) {
            gone.insert(placed.location);
        }
    }
    InvalidateBasicBlocks(gone);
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

    if (TranslatesDirectly()) {
        EmitDirectAccessTrampolines();
        EmitDirectExits();
        prelude_info.address_half = static_cast<u32>(static_cast<u64>(*conf.fastmem_pointer) >> 32);
    }
    // The stack pointer as host address, see Direct::Translator
    const auto tag_stack_pointer = [&] {
        if (TranslatesDirectly()) {
            const oaknut::XReg Xsp{PINNED_GUEST_GPR[13]};
            code.ADD(Xsp, Xfastmem, Xsp.toW(), oaknut::AddSubExt::UXTW);
        }
    };
    // Whether to stop: the register for where to look is another one's where there are tables
    // of code
    const auto load_halt_address = [&]() -> oaknut::XReg {
        if (HasEntryTables()) {
            code.LDR(Xscratch1, SP, offsetof(StackLayout, halt_reason));
            return Xscratch1;
        }
        return Xhalt;
    };

    // The table of code by guest address for the guest's floating point mode as it is
    oaknut::Label l_entry_table;
    const auto load_entry_table = [&] {
        code.LDR(Xpagetable, l_entry_table);
        code.LDR(Xpagetable, Xpagetable);
    };

    oaknut::Label return_from_run_code, l_return_to_dispatcher;

    prelude_info.run_code = code.xptr<PreludeInfo::RunCodeFuncType>();
    {
        ABI_PushRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));

        code.MOV(X19, X0);
        code.MOV(Xstate, X1);
        code.MOV(Xhalt, X2);
        if (HasEntryTables()) {
            code.MOV(Xscratch0, mcl::bit_cast<u64>(conf.page_table));
            code.STR(Xscratch0, SP, offsetof(StackLayout, page_table));
            code.STR(Xhalt, SP, offsetof(StackLayout, halt_reason));
            if (conf.page_access) {
                code.MOV(Xscratch0, mcl::bit_cast<u64>(conf.page_access));
                code.STR(Xscratch0, SP, offsetof(StackLayout, page_access));
            }
            load_entry_table();
        } else if (conf.page_table) {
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
            tag_stack_pointer();
            if (conf.pin_guest_fp_registers) {
                EmitLoadGuestFpRegisters(code, offsetof(A32JitState, ext_regs), PinnedFpRegisters());
            }
            if (keep_flags) {
                code.LDR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
                code.MSR(oaknut::SystemReg::NZCV, Xscratch0);
            }
        }

        code.LDAR(Wscratch0, load_halt_address());
        code.CBNZ(Wscratch0, return_from_run_code);

        if (HasEntryTables()) {
            EmitDirectBases(code);
        }
        code.BR(conf.pin_guest_registers ? Xscratch2 : X19);
    }

    prelude_info.step_code = code.xptr<PreludeInfo::RunCodeFuncType>();
    {
        ABI_PushRegisters(code, ABI_CALLEE_SAVE | (1 << 30), sizeof(StackLayout));

        code.MOV(X19, X0);
        code.MOV(Xstate, X1);
        code.MOV(Xhalt, X2);
        if (HasEntryTables()) {
            code.MOV(Xscratch0, mcl::bit_cast<u64>(conf.page_table));
            code.STR(Xscratch0, SP, offsetof(StackLayout, page_table));
            code.STR(Xhalt, SP, offsetof(StackLayout, halt_reason));
            if (conf.page_access) {
                code.MOV(Xscratch0, mcl::bit_cast<u64>(conf.page_access));
                code.STR(Xscratch0, SP, offsetof(StackLayout, page_access));
            }
            load_entry_table();
        } else if (conf.page_table) {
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
            tag_stack_pointer();
            if (conf.pin_guest_fp_registers) {
                EmitLoadGuestFpRegisters(code, offsetof(A32JitState, ext_regs), PinnedFpRegisters());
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

        if (HasEntryTables()) {
            EmitDirectBases(code);
        }
        code.BR(conf.pin_guest_registers ? Xscratch2 : X19);
    }

    prelude_info.return_to_dispatcher = code.xptr<void*>();
    {
        oaknut::Label l_this, l_addr;

        code.LDAR(Wscratch0, load_halt_address());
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
            if (HasEntryTables()) {
                code.MOV(Xscratch0, X3);
                EmitDirectBases(code);
                code.BR(Xscratch0);
            } else {
                code.BR(X3);
            }
            code.l(l_not_in_table);
        }

        if (conf.pin_guest_registers) {
            // The call keeps only some of the host registers the guest's are in
            EmitStoreGuestRegisters(code, offsetof(A32JitState, regs));
            if (conf.pin_guest_fp_registers) {
                EmitStoreGuestFpRegisters(code, offsetof(A32JitState, ext_regs), PinnedFpRegisters());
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
        if (HasEntryTables()) {
            load_entry_table();
        }
        if (keep_fp_status) {
            code.LDR(Wscratch0, Xstate, offsetof(A32JitState, fpsr));
            code.MSR(oaknut::SystemReg::FPSR, Xscratch0);
        }
        if (conf.pin_guest_registers) {
            EmitLoadGuestRegisters(code, offsetof(A32JitState, regs));
            tag_stack_pointer();
            if (conf.pin_guest_fp_registers) {
                EmitLoadGuestFpRegisters(code, offsetof(A32JitState, ext_regs), PinnedFpRegisters());
            }
            if (keep_flags) {
                code.LDR(Wscratch0, Xstate, offsetof(A32JitState, cpsr_nzcv));
                code.MSR(oaknut::SystemReg::NZCV, Xscratch0);
            }
        }
        if (HasEntryTables()) {
            code.MOV(Xscratch0, X0);
            EmitDirectBases(code);
            code.BR(Xscratch0);
        } else {
            code.BR(X0);
        }

        const auto fn = [](A32AddressSpace& self, A32JitState& context) -> CodePtr {
            const IR::LocationDescriptor descriptor = context.GetLocationDescriptor();
            self.ChooseEntryTable(context);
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
                EmitStoreGuestFpRegisters(code, offsetof(A32JitState, ext_regs), PinnedFpRegisters());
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

        if (HasEntryTables()) {
            code.LDR(Xhalt, SP, offsetof(StackLayout, halt_reason));
        }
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
    code.l(l_entry_table);
    code.dx(mcl::bit_cast<u64>(&entry_table));
    if (TranslatesDirectly()) {
        code.l(direct_exit_dispatcher);
        code.dx(mcl::bit_cast<u64>(prelude_info.return_to_dispatcher));
    }

    prelude_info.end_of_prelude = code.offset();

    mem.invalidate_all();
    ProtectCodeMemory();
}

bool A32AddressSpace::TranslatesDirectly() const {
    constexpr u64 NEEDED_GUARD = 1024 * 1024;
    return conf.translate_directly
        && conf.pin_guest_registers && conf.guest_flags_in_host_flags && conf.fp_status_in_host && conf.pin_guest_fp_registers
        && LooksUpBlocksInPlace()
        && conf.fastmem_pointer.has_value() && (static_cast<u64>(*conf.fastmem_pointer) & 0xFFFFFFFF) == 0
        && conf.fastmem_guard_size >= NEEDED_GUARD && fastmem_manager.SupportsFastmem()
        && !conf.check_halt_on_memory_access;
}

size_t A32AddressSpace::PinnedFpRegisters() const {
    return TranslatesDirectly() ? PINNED_GUEST_FPR_COUNT_MORE : PINNED_GUEST_FPR_COUNT;
}

bool A32AddressSpace::HasEntryTables() const {
    return has_entry_tables;
}

namespace {
constexpr u32 FPSCR_MODE = A32::LocationDescriptor::FPSCR_MODE_MASK;
}

EntryTable* A32AddressSpace::EntryTableFor(u32 upper, bool make) {
    const u32 mode = upper & FPSCR_MODE;
    for (auto& [its_mode, table] : entry_tables) {
        if (its_mode == mode) {
            return table.get();
        }
    }
    if (!make) {
        return nullptr;
    }
    const u32 missing = static_cast<u32>(mcl::bit_cast<u64>(prelude_info.direct_miss));
    // A program has one or two modes, and perhaps one for a loop with vectors of the old kind. Those
    // it has besides share a table that nothing is put into: a jump goes by way of JumpTarget then.
    // (A table that is the one's and then the other's had
    // to be emptied every time, which is tens of megabytes, and a program that went from one to
    // the other and back a few times a frame did little else.)
    constexpr size_t MOST_TABLES = 3;
    auto table = first_entry_table                       ? std::move(first_entry_table)
               : entry_tables.size() < MOST_TABLES ? std::make_unique<EntryTable>()
                                                   : nullptr;
    if (!table || !table->IsValid()) {
        if (!shared_entry_table) {
            auto shared = std::make_unique<EntryTable>();
            ASSERT_MSG(shared->IsValid(), "No room for a table of code by guest address");
            shared->SetMissing(missing);
            std::scoped_lock lock{entry_tables_mutex};
            shared_entry_table = std::move(shared);
        }
        return shared_entry_table.get();
    }
    table->SetMissing(missing);
    std::scoped_lock lock{entry_tables_mutex};
    entry_tables.emplace_back(mode, std::move(table));
    return entry_tables.back().second.get();
}

void A32AddressSpace::ChooseEntryTable(const A32JitState& context) {
    if (HasEntryTables()) {
        entry_table = EntryTableFor(context.upper_location_descriptor, true)->Base();
    }
}

void A32AddressSpace::ForgetEntry(IR::LocationDescriptor descriptor) {
    const A32::LocationDescriptor location{descriptor};
    if (location.TFlag()) {
        return;
    }
    if (EntryTable* const table = EntryTableFor(static_cast<u32>(descriptor.Value() >> 32), false)) {
        table->Reset(location.PC());
    }
}

void A32AddressSpace::ForgetAllEntries() {
    jumps_to_thumb.clear();
    for (auto& [mode, table] : entry_tables) {
        table->Clear();
    }
}

void A32AddressSpace::PrepareDirectTranslator() {
    if (!TranslatesDirectly()) {
        return;
    }
    static_assert(offsetof(A32JitState, regs) + 16 * sizeof(u32) == offsetof(A32JitState, upper_location_descriptor));

    direct_config.callbacks = conf.callbacks;
    A32JitState state{};
    SetThreadWords(state);
    for (size_t i = 0; i < state.thread_words.size(); i++) {
        direct_config.thread_words |= state.thread_words[i] ? 1 << i : 0;
    }
    direct_config.arch_version = conf.arch_version;
    direct_config.always_little_endian = conf.always_little_endian;
    direct_config.hook_hint_instructions = conf.hook_hint_instructions;
    direct_config.fold_read_only_loads = conf.fold_read_only_loads;
    direct_config.count_cycles = conf.enable_cycle_counting;
    direct_config.link_blocks = conf.HasOptimization(OptimizationFlag::BlockLinking);
    direct_config.guard_size = conf.fastmem_guard_size;
    direct_config.pinned_fp_registers = PinnedFpRegisters();
    direct_config.entry_table = HasEntryTables();
    direct_config.fixed_bases = HasEntryTables();
    direct_config.unlooked_returns = HasEntryTables();
    direct_config.host_returns = HasEntryTables() && (conf.direct_translation_without & 1) == 0;
    direct_config.literal_constants = (conf.direct_translation_without & 2) == 0;
    direct_config.literal_addresses = (conf.direct_translation_without & 4) == 0;
    direct_config.merge_time = (conf.direct_translation_without & 8) == 0;
    direct_config.cold_apart = (conf.direct_translation_without & 16) == 0;
    // (The register the flags are put aside in says where to look for whether to stop where that
    // is not on the stack)
    direct_config.lazy_flags = HasEntryTables();
    direct_config.state_pc_offset = offsetof(A32JitState, regs) + 15 * sizeof(u32);
    direct_config.state_upper_offset = offsetof(A32JitState, upper_location_descriptor);
    direct_config.state_ext_regs_offset = offsetof(A32JitState, ext_regs);
    direct_config.state_fpsr_nzcv_offset = offsetof(A32JitState, fpsr_nzcv);
    direct_config.stack_dispatch_table_offset = offsetof(StackLayout, fast_dispatch_table);
    direct_config.stack_page_access_offset = offsetof(StackLayout, page_access);
    direct_config.state_thread_words_offset = offsetof(A32JitState, thread_words);
    direct_config.is_known = [this](IR::LocationDescriptor descriptor) { return Get(descriptor) != nullptr; };
    direct_config.is_checked = [this](u32 pc) { return !direct_checked.empty() && direct_checked.contains(pc); };
    direct_translator = std::make_unique<Direct::Translator>(direct_config);
    direct_pages.resize((size_t{1} << 20) / 64);
    if (conf.translated_ahead) {
        ahead_kind = conf.translated_ahead->GetImpl().Configure(direct_config);
    }
}

void A32AddressSpace::SetThreadWords(A32JitState& state) const {
    const auto& coprocessor = conf.coprocessors[15];
    if (!coprocessor) {
        return;
    }
    for (size_t i = 0; i < state.thread_words.size(); i++) {
        const auto action = coprocessor->CompileGetOneWord(false, 0, static_cast<A32::CoprocReg>(13), static_cast<A32::CoprocReg>(0), static_cast<u32>(i));
        if (const auto* const word = std::get_if<u32*>(&action)) {
            state.thread_words[i] = *word;
        }
    }
}

CodePtr A32AddressSpace::EmitDirect(IR::LocationDescriptor descriptor) {
    if (!direct_translator) {
        return nullptr;
    }
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto read = [this](u32 address) { return conf.callbacks->MemoryReadCode(address); };
    const auto is_checked = [this](const Direct::KeptRegion& region) {
        return !direct_checked.empty() && std::any_of(direct_checked.begin(), direct_checked.end(), [&](u32 pc) {
            return std::any_of(region.guest_ranges.begin(), region.guest_ranges.end(), [&](const auto& range) { return pc >= range.first && pc <= range.second; });
        });
    };
    const auto start = now();

    auto* const ahead = conf.translated_ahead ? &conf.translated_ahead->GetImpl() : nullptr;
    // What is kept of a location, if it is what is in memory
    const auto find = [&](IR::LocationDescriptor location) -> std::shared_ptr<const Direct::KeptRegion> {
        const u32 pc = A32::LocationDescriptor{location}.PC();
        if (pc < conf.ahead_take_first || pc > conf.ahead_take_last) {
            return nullptr;
        }
        std::shared_ptr<const Direct::KeptRegion> found = ahead->Find(location, ahead_kind);
        if (!found) {
            return nullptr;
        }
        const bool holds = found->Matches(*conf.callbacks)
                        && std::all_of(found->read_only_words.begin(), found->read_only_words.end(), [this](u32 address) { return conf.callbacks->IsReadOnlyMemory(address); });
        if (!holds) {
            ahead->stale++;
            ahead->Drop(found);
            return nullptr;
        }
        if (is_checked(*found)) {
            return nullptr;
        }
        if (conf.ahead_verify) {
            VerifyTaken(location, *found);
        }
        return found;
    };

    std::shared_ptr<const Direct::KeptRegion> region = ahead ? find(descriptor) : nullptr;
    auto translated = start;
    if (region) {
        ahead->taken++;
    } else {
        std::optional<Direct::Region> made = direct_translator->Translate(A32::LocationDescriptor{descriptor});
        if (!made) {
            if (ahead) {
                ahead->refused++;
            }
            return nullptr;
        }
        region = std::make_shared<const Direct::KeptRegion>(std::move(*made), read);
        translated = now();
        if (ahead) {
            ahead->missed++;
            ahead->translating_ns += static_cast<u64>(std::chrono::nanoseconds{translated - start}.count());
            if (!is_checked(*region)) {
                ahead->Keep(region, ahead_kind);
            }
            conf.callbacks->TranslatedOnDemand(descriptor.Value());
        }
    }

    BeginPlacing();
    PlaceDirect(descriptor, region);
    if (ahead && !conf.ahead_take_alone) {
        // And what it leads to, as far as there is code for that, and what that leads to: the same
        // pieces one by one would cost a way out of the program's code each, and the processor
        // would have to be told of new code each time
        constexpr size_t MOST_TOGETHER = 24;
        std::array<std::shared_ptr<const Direct::KeptRegion>, MOST_TOGETHER> together;
        size_t count = 0;
        together[count++] = region;
        for (size_t i = 0; i < count; i++) {
            const std::shared_ptr<const Direct::KeptRegion> from = together[i];
            from->links.ForEachTarget([&](IR::LocationDescriptor target, const BlockLinks::Link*, const BlockLinks::Link*) {
                if (count == MOST_TOGETHER || Get(target) || !HasRoomForMore()) {
                    return;
                }
                if (std::shared_ptr<const Direct::KeptRegion> next = find(target)) {
                    PlaceDirect(target, next);
                    together[count++] = std::move(next);
                }
            });
        }
        ahead->along += count - 1;
    }
    EndPlacing();
    if (ahead) {
        ahead->placing_ns += static_cast<u64>(std::chrono::nanoseconds{now() - translated}.count());
    }
    return Get(descriptor);
}

void A32AddressSpace::VerifyTaken(IR::LocationDescriptor descriptor, const Direct::KeptRegion& taken) {
    auto* const ahead = &conf.translated_ahead->GetImpl();
    Direct::TranslatorConfig config = direct_config;
    config.is_known = [&](IR::LocationDescriptor other) { return ahead->Find(other, ahead_kind) != nullptr; };
    config.is_checked = [](u32) { return false; };
    Direct::Translator translator{config};
    const std::optional<Direct::Region> again = translator.Translate(A32::LocationDescriptor{descriptor});
    const u32 pc = A32::LocationDescriptor{descriptor}.PC();
    std::string what;
    if (!again) {
        what = "not translated now";
    } else {
        std::vector<u32> pcs_taken, pcs_now;
        for (const auto& [offset, at] : taken.instruction_offsets) {
            pcs_taken.push_back(at);
        }
        for (const auto& [offset, at] : again->instruction_offsets) {
            pcs_now.push_back(at);
        }
        if (pcs_taken != pcs_now) {
            what = fmt::format("other instructions ({} against {})", pcs_taken.size(), pcs_now.size());
        } else if (taken.code != again->code) {
            size_t i = 0;
            while (i < taken.code.size() && i < again->code.size() && taken.code[i] == again->code[i]) {
                i++;
            }
            u32 guest = 0;
            for (const auto& [offset, at] : taken.instruction_offsets) {
                if (offset <= i * 4) {
                    guest = at;
                }
            }
            what = fmt::format("code differs at word {} of {}/{} (near guest {:08x}): {:08x} against {:08x}", i, taken.code.size(), again->code.size(), guest,
                               i < taken.code.size() ? taken.code[i] : 0, i < again->code.size() ? again->code[i] : 0);
        } else if (taken.relocations.size() != again->relocations.size()) {
            what = "other relocations";
        } else if (taken.entries != again->entries) {
            what = "other entries";
        }
    }
    conf.callbacks->TakenAheadCompared(pc, what.c_str());
}

void A32AddressSpace::PlaceDirect(IR::LocationDescriptor handle, const std::shared_ptr<const Direct::KeptRegion>& region) {
    EmittedBlockInfo block_info{};
    block_info.region_links = std::shared_ptr<const BlockLinks>{region, &region->links};
    block_info.region = region.get();
    block_info.entries = region->entries;
    block_info.instruction_offsets = region->instruction_offsets;
    PlaceRegion(handle, region->code, region->relocations, region->cold_start, region->across, std::move(block_info));
    for (const auto& [first, last] : region->guest_ranges) {
        for (u64 page = first >> 12; page <= last >> 12; page++) {
            direct_pages[page / 64] |= u64{1} << (page % 64);
        }
    }
}

/// The registers of the host as direct_slow_access stores them
struct A32AddressSpace::HostRegisters {
    std::array<u64, 31> x;
    u64 padding;
    u64 nzcv;
    u64 fpsr;
    std::array<std::array<u64, 2>, 32> q;
};

FakeCall A32AddressSpace::DirectFault(const EmittedBlockInfo& block_info, u64 host_pc) {
    direct_fault_pc = host_pc;

    u32 word;
    std::memcpy(&word, mcl::bit_cast<const void*>(host_pc), sizeof(word));
    const bool in_entry_table = HasEntryTables() && ((word >> 5) & 31) == static_cast<u32>(Xpagetable.index());

    if (conf.recompile_on_fastmem_failure && conf.page_access && HasEntryTables() && !in_entry_table) {
        const u32 offset = static_cast<u32>(host_pc - mcl::bit_cast<u64>(block_info.entry_point));
        const auto offsets = block_info.instruction_offsets;
        auto instruction = std::upper_bound(offsets.begin(), offsets.end(), offset, [](u32 value, const std::pair<u32, u32>& entry) { return value < entry.first; });
        ASSERT(instruction != offsets.begin());
        --instruction;
        const u32 pc = instruction->second & ~u32{3};
        constexpr std::chrono::milliseconds WINDOW{1000};
        Faults& faults = direct_faults[pc];
        const auto at = std::chrono::steady_clock::now();
        if (at - faults.since > WINDOW) {
            faults = {at, 0};
        }
        if (conf.translated_ahead) {
            conf.translated_ahead->GetImpl().faults++;
        }
        if (++faults.count >= conf.direct_faults_before_check && direct_checked.insert(pc).second) {
            if (conf.translated_ahead) {
                conf.translated_ahead->GetImpl().checked++;
            }
            const PlacedCode& placed = *FindPlaced(block_info.entry_point);
            const CodePtr current = Get(placed.location);
            if (current && block_info.Holds(current)) {
                InvalidateBasicBlocks({placed.location});
            }
        }
    }

    return FakeCall{
        .call_pc = mcl::bit_cast<u64>(prelude_info.direct_slow_access),
    };
}

u64 A32AddressSpace::SlowAccess(HostRegisters& registers) {
    const auto word_at = [](u64 host_pc) {
        u32 word;
        std::memcpy(&word, mcl::bit_cast<const void*>(host_pc), sizeof(word));
        return word;
    };
    Direct::statistics.slow_accesses++;

    const u32 first = word_at(direct_fault_pc);
    const u32 base = (first >> 5) & 31;
    if (HasEntryTables() && base == static_cast<u32>(Xpagetable.index())) {
        return SlowJump(registers);
    }
    EmulateAccess(registers, first);

    // What is next to it and by the same register is of the same instruction, as a rule (of one
    // that moves several registers), and would fault too
    u64 resume = direct_fault_pc + 4;
    constexpr u64 MOST = 16;
    constexpr u32 LOAD = 1 << 22;
    const bool is_kept = base == Direct::ACCESS_BASE_SCRATCH
                      || std::find(PINNED_GUEST_GPR.begin(), PINNED_GUEST_GPR.end(), static_cast<int>(base)) != PINNED_GUEST_GPR.end();
    for (u64 i = 1; is_kept && i < MOST; i++) {
        const u32 word = word_at(resume);
        if (((word >> 5) & 31) != base || ((word ^ first) & LOAD) != 0 || !IsDirectAccess(word)) {
            break;
        }
        EmulateAccess(registers, word);
        resume += 4;
    }
    return resume;
}

/// A jump by the table of code, to where nothing was looked for before: again, with something
/// there
u64 A32AddressSpace::SlowJump(HostRegisters& registers) {
    u32 word;
    std::memcpy(&word, mcl::bit_cast<const void*>(direct_fault_pc), sizeof(word));
    const u64 base = registers.x[Xpagetable.index()];
    const u32 target = static_cast<u32>(registers.x[(word >> 16) & 31]);
    const auto look_up = [&](EntryTable* table) -> std::optional<u64> {
        if (table && mcl::bit_cast<u64>(table->Base()) == base) {
            const bool was_closed = table->Open();
            if (was_closed && static_cast<s64>(registers.x[Xticks.index()]) < 0) {
                // The program has run on and on without coming to a place where it looks at
                // its time, see RunWatchdog: out of it here
                forced_out++;
                A32JitState& context = *mcl::bit_cast<A32JitState*>(registers.x[Xstate.index()]);
                context.regs[15] = target & ~((target & 1) != 0 ? 1u : 3u);
                context.upper_location_descriptor |= target & 1;
                return mcl::bit_cast<u64>(prelude_info.return_to_dispatcher);
            }
            table->Populate(target);
            return direct_fault_pc;
        }
        return std::nullopt;
    };
    for (auto& [mode, table] : entry_tables) {
        if (const std::optional<u64> there = look_up(table.get())) {
            return *there;
        }
    }
    if (const std::optional<u64> there = look_up(shared_entry_table.get())) {
        return *there;
    }
    ASSERT_FALSE("A table of code that is not there");
}

/// Whether it is one of the accesses to the guest's memory that the direct translator makes of
/// one host register by another
bool A32AddressSpace::IsDirectAccess(u32 word) {
    if ((word & 0x3A000000) == 0x28000000) {
        return (word >> 30) == 0 && ((word >> 23) & 3) != 0;
    }
    if ((word & 0x3A000000) != 0x38000000 || (word >> 30) == 3 || ((word >> 22) & 3) == 2) {
        return false;
    }
    const bool is_unsigned = (word & 0x01000000) != 0;
    const u32 mode = (word >> 10) & 3;
    return is_unsigned || ((word & 0x00200000) == 0 ? mode != 2 : mode == 2);
}

void A32AddressSpace::EmulateAccess(HostRegisters& registers, u32 word) {
    ASSERT(IsDirectAccess(word));

    // What the instruction is: one of those the direct translator's assembler makes
    const u32 rt = word & 31, rn = (word >> 5) & 31;
    const bool fp = (word >> 26) & 1;
    const bool pair = (word & 0x3A000000) == 0x28000000;
    bool load, sign = false, writeback = false, post = false;
    /// The base is the guest's address space, perhaps with a distance, and the index a guest
    /// address; otherwise the base is a register of the guest as a host address
    bool from_guest_address = false;
    u32 size = 2, rt2 = 0;
    const u64 base = rn == 31 ? 0 : registers.x[rn];
    u64 address = base;
    s64 moved = 0;

    const auto sign_extend = [](u32 value, u32 bits) {
        return static_cast<s64>(static_cast<s32>(value << (32 - bits)) >> (32 - bits));
    };

    if (pair) {
        load = (word >> 22) & 1;
        rt2 = (word >> 10) & 31;
        const u32 mode = (word >> 23) & 3;
        moved = sign_extend((word >> 15) & 0x7F, 7) * 4;
        writeback = mode == 1 || mode == 3;
        post = mode == 1;
        if (!post) {
            address += static_cast<u64>(moved);
        }
    } else {
        size = word >> 30;
        const u32 opc = (word >> 22) & 3;
        load = opc != 0;
        sign = opc == 3;
        if ((word & 0x01000000) != 0) {
            address += static_cast<u64>((word >> 10) & 0xFFF) << size;
        } else if ((word & 0x00200000) == 0) {
            const u32 mode = (word >> 10) & 3;
            moved = sign_extend((word >> 12) & 0x1FF, 9);
            writeback = mode != 0;
            post = mode == 1;
            if (!post) {
                address += static_cast<u64>(moved);
            }
        } else {
            const u32 index = static_cast<u32>(registers.x[(word >> 16) & 31]);
            const u32 extend = (word >> 13) & 7;
            const u32 shift = (word >> 12) & 1 ? size : 0;
            ASSERT(extend == 2 || extend == 6);
            from_guest_address = extend == 2;
            const u64 offset = extend == 2 ? u64{index} : static_cast<u64>(static_cast<s64>(static_cast<s32>(index)));
            address += offset << shift;
        }
    }

    // The guest's address space is at a multiple of 4 GiB
    const u32 vaddr = static_cast<u32>(address);
    if (!from_guest_address) {
        // Moved out of the guest's address space it is not a host address of it any more, and
        // is made one again
        const u64 fastmem = static_cast<u64>(*conf.fastmem_pointer);
        registers.x[rn] = fastmem + static_cast<u32>(writeback ? base + static_cast<u64>(moved) : base);
    }

    const auto loaded = [&](u32 reg, u32 value) {
        if (fp) {
            registers.q[reg] = {value, 0};
        } else if (reg != 31) {
            registers.x[reg] = value;
        }
    };
    const auto stored = [&](u32 reg) -> u32 {
        return fp ? static_cast<u32>(registers.q[reg][0]) : reg == 31 ? 0 : static_cast<u32>(registers.x[reg]);
    };

    if (pair) {
        // (Within a page, whoever is asked has one thing to say about both)
        if ((vaddr & 0xFFF) <= 0xFF8 && vaddr < 0x80000000) {
            if (load) {
                const u64 value = conf.callbacks->MemoryRead64(vaddr);
                loaded(rt, static_cast<u32>(value));
                loaded(rt2, static_cast<u32>(value >> 32));
            } else {
                conf.callbacks->MemoryWrite64(vaddr, u64{stored(rt)} | u64{stored(rt2)} << 32);
            }
            return;
        }
        for (const auto& [at, reg] : {std::pair{vaddr, rt}, std::pair{vaddr + 4, rt2}}) {
            if (load) {
                loaded(reg, conf.callbacks->MemoryRead32(at));
            } else {
                conf.callbacks->MemoryWrite32(at, stored(reg));
            }
        }
        return;
    }
    if (load) {
        switch (size) {
        case 0: {
            const u8 value = conf.callbacks->MemoryRead8(vaddr);
            loaded(rt, sign ? static_cast<u32>(static_cast<s32>(static_cast<s8>(value))) : value);
            break;
        }
        case 1: {
            const u16 value = conf.callbacks->MemoryRead16(vaddr);
            loaded(rt, sign ? static_cast<u32>(static_cast<s32>(static_cast<s16>(value))) : value);
            break;
        }
        default:
            loaded(rt, conf.callbacks->MemoryRead32(vaddr));
            break;
        }
        return;
    }
    switch (size) {
    case 0:
        conf.callbacks->MemoryWrite8(vaddr, static_cast<u8>(stored(rt)));
        break;
    case 1:
        conf.callbacks->MemoryWrite16(vaddr, static_cast<u16>(stored(rt)));
        break;
    default:
        conf.callbacks->MemoryWrite32(vaddr, stored(rt));
        break;
    }
}

CodePtr A32AddressSpace::EmitJumpToThumb(u32 pc, u32 upper) {
    if (GetRemainingSize() < 1024 * 1024) {
        ClearCache();
    }
    UnprotectCodeMemory();
    const CodePtr entry_point = code.xptr<CodePtr>();
    code.MOV(Wscratch0, pc);
    code.MOV(Wscratch1, upper);
    code.STP(Wscratch0, Wscratch1, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));
    code.B(prelude_info.return_to_dispatcher);
    mem.invalidate(reinterpret_cast<u32*>(entry_point), static_cast<size_t>(code.xptr<CodePtr>() - entry_point));
    ProtectCodeMemory();
    return entry_point;
}

u64 A32AddressSpace::JumpTarget(HostRegisters& registers) {
    u32 target;
    if (direct_config.host_returns) {
        // See Direct::Translator::EmitIndirect
        const u64 here = mcl::bit_cast<u64>(prelude_info.direct_miss);
        if (registers.x[30] == here) {
            target = static_cast<u32>(registers.x[PINNED_GUEST_GPR[14]]);
        } else if (registers.x[Xscratch0.index()] == here) {
            target = static_cast<u32>(registers.x[Direct::JUMP_TARGET]);
            registers.x[Xscratch0.index()] = 0;
        } else {
            u32 load;
            std::memcpy(&load, mcl::bit_cast<const void*>(registers.x[30] - 8), sizeof(load));
            target = static_cast<u32>(registers.x[(load >> 16) & 31]);
        }
    } else {
        // Where the jump was made (LDR, BLR): the register in the load is the target's
        u32 load;
        std::memcpy(&load, mcl::bit_cast<const void*>(registers.x[30] - 8), sizeof(load));
        target = static_cast<u32>(registers.x[(load >> 16) & 31]);
    }
    const A32JitState& context = *mcl::bit_cast<const A32JitState*>(registers.x[Xstate.index()]);
    const u32 upper = context.upper_location_descriptor;
    EntryTable& table = *EntryTableFor(upper, true);
    if ((target & 1) != 0) {
        // Thumb code, for which the state says where it is: a piece of code of its own that
        // writes it there
        const u64 location = u64{target & ~u32{1}} | u64{upper | 1} << 32;
        const auto [made, is_new] = jumps_to_thumb.try_emplace(location, nullptr);
        if (is_new) {
            made.value() = EmitJumpToThumb(target & ~u32{1}, upper | 1);
        }
        const CodePtr entry_point = made->second;
        if (&table != shared_entry_table.get()) {
            table.Set(target, static_cast<u32>(mcl::bit_cast<u64>(entry_point)));
        }
        return mcl::bit_cast<u64>(entry_point);
    }
    const IR::LocationDescriptor descriptor{u64{target & ~u32{3}} | u64{upper} << 32};
    const CodePtr entry_point = GetOrEmit(descriptor);
    if ((target & 2) == 0 && &table != shared_entry_table.get()) {
        table.Set(target, static_cast<u32>(mcl::bit_cast<u64>(entry_point)));
    }
    return mcl::bit_cast<u64>(entry_point);
}

/// What the ways out of directly translated code have in common. (They jump to the dispatcher,
/// which is made later: by its place in the prelude.)
void A32AddressSpace::EmitDirectExits() {
    using namespace oaknut::util;

    oaknut::Label l_exit, l_thumb;
    const auto to_dispatcher = [&] {
        code.LDR(Xscratch0, direct_exit_dispatcher);
        code.BR(Xscratch0);
    };
    prelude_info.direct_exit_flags_aside = code.xptr<void*>();
    code.MRS(Xscratch1, oaknut::SystemReg::NZCV);
    code.BFXIL(Wscratch1, oaknut::WReg{Direct::FLAGS_ASIDE}, 0, 30);
    code.MSR(oaknut::SystemReg::NZCV, Xscratch1);
    prelude_info.direct_exit = code.xptr<void*>();
    code.STR(Wscratch0, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));
    to_dispatcher();

    prelude_info.direct_exit_to_target = code.xptr<void*>();
    const oaknut::WReg target{Direct::JUMP_TARGET};
    code.TBNZ(target, 0, l_thumb);
    code.AND(Wscratch0, target, 0xFFFFFFFC);
    code.STR(Wscratch0, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));
    to_dispatcher();
    code.l(l_thumb);
    code.AND(Wscratch0, target, 0xFFFFFFFE);
    code.LDR(Wscratch1, Xstate, offsetof(A32JitState, upper_location_descriptor));
    code.ORR(Wscratch1, Wscratch1, 1);
    code.STP(Wscratch0, Wscratch1, Xstate, offsetof(A32JitState, regs) + 15 * sizeof(u32));
    to_dispatcher();
}

void A32AddressSpace::EmitDirectAccessTrampolines() {
    using namespace oaknut::util;

    // Every register is put where the function finds it and taken from there again, but for
    // X30, which code of the direct translator keeps nothing in. Goes on where the function
    // says.
    static_assert(sizeof(HostRegisters) % 16 == 0);
    static_assert(offsetof(HostRegisters, nzcv) == 256 && offsetof(HostRegisters, q) == 272);
    const auto emit_with_registers = [&](u64 fn, bool returns) {
        oaknut::Label l_this, l_fn;
        void* const entry = code.xptr<void*>();
        code.SUB(SP, SP, sizeof(HostRegisters));
        for (int i = 0; i < 30; i += 2) {
            code.STP(oaknut::XReg{i}, oaknut::XReg{i + 1}, SP, i * 8);
        }
        code.STR(X30, SP, 30 * 8);
        code.MRS(X0, oaknut::SystemReg::NZCV);
        code.MRS(X1, oaknut::SystemReg::FPSR);
        code.STP(X0, X1, SP, offsetof(HostRegisters, nzcv));
        for (int i = 0; i < 32; i += 2) {
            code.STP(oaknut::QReg{i}, oaknut::QReg{i + 1}, SP, static_cast<int>(offsetof(HostRegisters, q)) + i * 16);
        }
        code.LDR(X0, l_this);
        code.MOV(X1, SP);
        code.LDR(Xscratch0, l_fn);
        code.BLR(Xscratch0);
        if (returns) {
            code.LDR(X30, SP, 30 * 8);
        } else {
            code.MOV(X30, X0);
        }
        for (int i = 0; i < 32; i += 2) {
            code.LDP(oaknut::QReg{i}, oaknut::QReg{i + 1}, SP, static_cast<int>(offsetof(HostRegisters, q)) + i * 16);
        }
        code.LDP(X0, X1, SP, offsetof(HostRegisters, nzcv));
        code.MSR(oaknut::SystemReg::NZCV, X0);
        code.MSR(oaknut::SystemReg::FPSR, X1);
        for (int i = 0; i < 30; i += 2) {
            code.LDP(oaknut::XReg{i}, oaknut::XReg{i + 1}, SP, i * 8);
        }
        code.ADD(SP, SP, sizeof(HostRegisters));
        code.BR(X30);

        code.align(8);
        code.l(l_this);
        code.dx(mcl::bit_cast<u64>(this));
        code.l(l_fn);
        code.dx(fn);
        return entry;
    };

    // Where code goes on whose access has faulted, see DirectFault
    const auto slow_access = [](A32AddressSpace& self, HostRegisters& registers) -> u64 {
        return self.SlowAccess(registers);
    };
    prelude_info.direct_slow_access = emit_with_registers(mcl::bit_cast<u64>(Common::FptrCast(slow_access)), false);

    // Where code goes whose access has not been made as it would have faulted: X30 says which
    const auto soft_access = [](A32AddressSpace& self, HostRegisters& registers) -> u64 {
        if (self.conf.translated_ahead) {
            self.conf.translated_ahead->GetImpl().not_open++;
        }
        self.direct_fault_pc = registers.x[30];
        return self.SlowAccess(registers);
    };
    prelude_info.direct_soft_access = emit_with_registers(mcl::bit_cast<u64>(Common::FptrCast(soft_access)), false);

    if (HasEntryTables()) {
        // Where a jump goes to whose target has no entry in the table
        const auto miss = [](A32AddressSpace& self, HostRegisters& registers) -> u64 {
            return self.JumpTarget(registers);
        };
        prelude_info.direct_miss = emit_with_registers(mcl::bit_cast<u64>(Common::FptrCast(miss)), false);

        const auto refresh = [](A32AddressSpace& self, HostRegisters& registers) -> u64 {
            self.ChooseEntryTable(*mcl::bit_cast<const A32JitState*>(registers.x[Xstate.index()]));
            registers.x[Xpagetable.index()] = mcl::bit_cast<u64>(self.entry_table);
            return 0;
        };
        prelude_info.refresh_entry_table = emit_with_registers(mcl::bit_cast<u64>(Common::FptrCast(refresh)), true);
    }
}

bool A32AddressSpace::KeepsConditionalInstructionsInBlocks() const {
    return conf.conditional_instructions_in_blocks && conf.pin_guest_registers && conf.guest_flags_in_host_flags;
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
        .tagged_registers = TranslatesDirectly(),
        .pinned_guest_fp_count = PinnedFpRegisters(),
        .page_table_on_stack = HasEntryTables(),
        .direct_bases = HasEntryTables(),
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
    /// The words of guest memory the code holds as constants (IR::Block::ConstantWords): that
    /// many addresses follow the header, and the words themselves follow the guest code (and
    /// are counted in num_guest_words). Checked against memory like the code.
    u32 num_constant_words;
};

// Changes with what a stored block looks like and with what the code of a block relies on
constexpr u32 STORED_BLOCK_MAGIC = 0x37424A44;  // "DJB7"
/// More of them in one block than this and the block is not stored
constexpr u32 MOST_STORED_CONSTANT_WORDS = 64;

/// And with where the code expects the guest's state: a block made for one way of keeping it
/// is of no use to a recompiler set up for another. A block says which it was made for.
u32 StoredBlockKind(const A32::UserConfig& conf, bool translates_directly, bool has_entry_tables) {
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
    // (A block made with constants in place of loads is as right without the setting, and one
    // made without is as right with it: but only blocks of the setting in force show what the
    // setting does)
    if (conf.fold_read_only_loads) {
        kind |= 2048;
    }
    if (conf.share_host_addresses) {
        kind |= 4096;
    }
    // The effective direct mode changes how guest registers are held. Entry tables also
    // change the prelude's stack layout and may fail to allocate independently.
    if (translates_directly) {
        kind |= 8192;
    }
    if (has_entry_tables) {
        kind |= 16384;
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
    std::vector<u32> guest_words;
    if (!ReadGuestCode(descriptor.PC(), end_location.PC(), guest_words)) {
        return;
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
        .num_block_targets = static_cast<u32>(block_info.block_relocations.CountTargets()),
        .num_absolute_relocations = static_cast<u32>(absolute_relocations.size()),
        .code_size = static_cast<u32>(block_info.size),
        .num_fastmem_patches = static_cast<u32>(block_info.fastmem_patch_info.size()),
        .reserved = StoredBlockKind(conf, TranslatesDirectly(), HasEntryTables()),
        .num_constant_words = static_cast<u32>(constant_words.size()),
    });
    for (const u32 address : constant_words) {
        writer.Write(address);
    }
    writer.WriteBytes(guest_words.data(), guest_words.size() * sizeof(u32));
    for (const Relocation& relocation : block_info.relocations) {
        writer.Write(static_cast<s32>(relocation.code_offset));
        writer.Write(static_cast<u32>(relocation.target));
    }
    block_info.block_relocations.ForEachTarget([&](IR::LocationDescriptor target, const BlockLinks::Link* first, const BlockLinks::Link* last) {
        writer.Write(target.Value());
        writer.Write(static_cast<u32>(last - first));
        for (const BlockLinks::Link* link = first; link != last; link++) {
            writer.Write(link->second.code_offset);
            writer.Write(static_cast<u32>(link->second.type));
        }
    });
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

    const u32 block_kind = StoredBlockKind(conf, TranslatesDirectly(), HasEntryTables());
    std::vector<u32> guest_words;
    for (size_t index = 0;; index++) {
        const std::span<const std::byte> stored = conf.code_cache->Lookup(descriptor.Value(), index);
        if (stored.empty()) {
            return nullptr;
        }

        BlockReader reader{stored};
        StoredBlockHeader header;
        if (!reader.Read(header) || header.magic != STORED_BLOCK_MAGIC || header.reserved != block_kind || header.start_pc != A32::LocationDescriptor{descriptor}.PC()) {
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
        if (!ReadGuestCode(header.start_pc, header.end_pc, guest_words)) {
            continue;
        }
        // A folded load is valid only while its address remains read-only.
        bool constants_valid = true;
        for (const u32 address : constant_words) {
            const std::optional<u32> word = conf.callbacks->MemoryReadCode(address);
            if (!word || !conf.callbacks->IsReadOnlyMemory(address)) {
                constants_valid = false;
                break;
            }
            guest_words.push_back(*word);
        }
        if (!constants_valid) {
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
            valid = reader.Read(offset) && reader.Read(target) && offset >= 0 && static_cast<u32>(offset) + 4 <= header.code_size && target <= static_cast<u32>(LinkTarget::RefreshEntryTable);
            block_info.relocations.emplace_back(Relocation{offset, static_cast<LinkTarget>(target)});
        }
        for (u32 i = 0; i < header.num_block_targets && valid; i++) {
            u64 target;
            u32 count;
            valid = reader.Read(target) && reader.Read(count);
            for (u32 j = 0; j < count && valid; j++) {
                s32 offset;
                u32 type;
                valid = reader.Read(offset) && reader.Read(type) && offset >= 0 && static_cast<u32>(offset) + 8 <= header.code_size && type <= static_cast<u32>(BlockRelocationType::MoveToScratch1);
                if (valid) {
                    block_info.block_relocations.Add(IR::LocationDescriptor{target}, BlockRelocation{offset, static_cast<BlockRelocationType>(type)});
                }
            }
        }
        block_info.block_relocations.Finish();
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
        block_ranges.Add(header.start_pc, header.end_pc - 1, descriptor);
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
    const A32::LocationDescriptor end_location{block.EndLocation()};
    // (A block that runs over the top of the address space, its end below its start, was an
    // empty interval to the map this replaces: no memory is written there)
    if (end_location.PC() > descriptor.PC()) {
        block_ranges.Add(descriptor.PC(), end_location.PC() - 1, descriptor);
    }
}

}  // namespace Dynarmic::Backend::Arm64
