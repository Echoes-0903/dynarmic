/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include <atomic>
#include <functional>
#include <utility>
#include <vector>

#include <mcl/stdint.hpp>
#include <tsl/robin_set.h>

#include "dynarmic/ir/acc_type.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"
#include "dynarmic/ir/value.h"

namespace Dynarmic::Optimization {

namespace {

/// The bytes a load or store of whole bytes, halves or words reads or writes, the place of
/// its access type among its arguments; nothing for anything else
struct Access {
    u32 bytes = 0;
    size_t acc_type_arg = 0;
    bool read = false;
};

Access AccessOf(IR::Opcode op) {
    switch (op) {
    case IR::Opcode::A32ReadMemory8:
        return {1, 2, true};
    case IR::Opcode::A32ReadMemory16:
        return {2, 2, true};
    case IR::Opcode::A32ReadMemory32:
        return {4, 2, true};
    case IR::Opcode::A32WriteMemory8:
        return {1, 3, false};
    case IR::Opcode::A32WriteMemory16:
        return {2, 3, false};
    case IR::Opcode::A32WriteMemory32:
        return {4, 3, false};
    default:
        return {};
    }
}

/// How many accesses have been given a shared host address, in all blocks made so far
std::atomic<u64> accesses_shared{0};

bool IsOrdered(IR::AccType acc_type) {
    return acc_type == IR::AccType::ORDERED || acc_type == IR::AccType::ORDEREDRW || acc_type == IR::AccType::LIMITEDORDERED;
}

}  // namespace

/// An access at a fixed distance from a register (a field of a structure, a slot of the stack)
/// is two instructions of the host: the sum, then the access by way of where guest memory
/// begins. Where several accesses of a block go by the same value of a register, the place the
/// host has that value's memory at is worked out once (A32HostAddress) and each access is one
/// instruction at its distance from there (its address becomes an A32AddressAt): about seven of
/// a hundred guest instructions that run are such accesses after the first.
///
/// Only with the whole of the guest's address space laid out in the host's (the access is made
/// there without a look at the address), and only forward by less than a page: an address that
/// wraps around the end of the guest's address space then lands in the page that is kept
/// empty behind it and faults, and the fault's way out works the guest address out as it has
/// to be. `may_share` says whether an access may be made this way at all (not one that has
/// been found to fault, which is then made by way of the page table).
void A32ShareHostAddresses(IR::Block& block, const std::function<bool(const IR::Inst&)>& may_share) {
    /// The farthest an access may reach from its base: with its own length, short of the
    /// 4096 bytes kept empty behind the address space
    constexpr u32 FARTHEST = 4088;

    // Loads whose word goes into a floating point register and stores of one are made in a
    // way of their own (straight into or out of that register): left as they are
    tsl::robin_set<const IR::Inst*> feeds_fp;
    for (const auto& inst : block) {
        if (inst.GetOpcode() == IR::Opcode::A32SetExtendedRegister32 && !inst.GetArg(1).IsImmediate()) {
            feeds_fp.insert(inst.GetArg(1).GetInst());
        }
    }

    struct Use {
        IR::Block::iterator access;
        u32 offset;
    };
    std::vector<std::pair<IR::Inst*, std::vector<Use>>> groups;

    for (auto iter = block.begin(); iter != block.end(); ++iter) {
        IR::Inst& inst = *iter;
        const Access access = AccessOf(inst.GetOpcode());
        if (access.bytes == 0 || IsOrdered(inst.GetArg(access.acc_type_arg).GetAccType())) {
            continue;
        }
        const IR::Value address = inst.GetArg(1);
        if (address.IsImmediate()) {
            continue;
        }
        IR::Inst* const sum = address.GetInst();
        if (sum->GetOpcode() != IR::Opcode::Add32 || !sum->GetArg(2).IsImmediate() || sum->GetArg(2).GetU1()) {
            continue;
        }
        const IR::Value a = sum->GetArg(0);
        const IR::Value b = sum->GetArg(1);
        if (a.IsImmediate() == b.IsImmediate()) {
            continue;
        }
        const u32 offset = (a.IsImmediate() ? a : b).GetU32();
        IR::Inst* const base = (a.IsImmediate() ? b : a).GetInst();
        // What the host can address in one instruction: a multiple of the access's length,
        // or anything up to 255
        if (offset == 0 || offset > FARTHEST || (offset % access.bytes != 0 && offset > 255)) {
            continue;
        }
        if (access.read && feeds_fp.contains(&inst)) {
            continue;
        }
        if (!access.read && !inst.GetArg(2).IsImmediate() && inst.GetArg(2).GetInst()->GetOpcode() == IR::Opcode::A32GetExtendedRegister32) {
            continue;
        }
        if (!may_share(inst)) {
            continue;
        }
        auto group = groups.begin();
        while (group != groups.end() && group->first != base) {
            ++group;
        }
        if (group == groups.end()) {
            groups.emplace_back(base, std::vector<Use>{});
            group = groups.end() - 1;
        }
        group->second.push_back(Use{iter, offset});
    }

    for (auto& [base, uses] : groups) {
        // (One access alone gains nothing: its sum and its access are two instructions as the
        // host address and the access would be)
        if (uses.size() < 2) {
            continue;
        }
        IR::Inst* const host = &*block.PrependNewInst(uses.front().access, IR::Opcode::A32HostAddress, {IR::Value{base}});
        for (const Use& use : uses) {
            IR::Inst* const at = &*block.PrependNewInst(use.access, IR::Opcode::A32AddressAt, {IR::Value{host}, IR::Value{use.offset}});
            use.access->SetArg(1, IR::Value{at});
        }
        accesses_shared.fetch_add(uses.size(), std::memory_order_relaxed);
    }
}

u64 A32SharedHostAddressAccesses() {
    return accesses_shared.load(std::memory_order_relaxed);
}

}  // namespace Dynarmic::Optimization
