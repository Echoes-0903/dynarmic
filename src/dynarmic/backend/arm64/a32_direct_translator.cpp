/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/a32_direct_translator.h"

#include <algorithm>
#include <bit>

#include <mcl/assert.hpp>

#include "dynarmic/backend/arm64/abi.h"

namespace Dynarmic::Backend::Arm64::Direct {

namespace {

// Host registers by number
constexpr int HOST_STATE = 28;
constexpr int HOST_TICKS = 26;
constexpr int HOST_FASTMEM = 25;
constexpr int HOST_ENTRY_TABLE = 24;
constexpr int HOST_CARRY = FLAGS_ASIDE;
constexpr int HOST_SP = 31;
constexpr int HOST_TARGET = JUMP_TARGET;
// Scratch. T3 only where no access to memory comes in between: it is where such code goes on by
// that has faulted.
constexpr int T0 = 16, T1 = 17, T2 = 2, T3 = 30, T4 = ACCESS_BASE_SCRATCH;

constexpr u8 COND_CC = 3;

constexpr u8 FlagsCV = FlagC | FlagV;

constexpr u32 NOP = 0xD503201F;

constexpr u16 RegBit(u8 reg) {
    return static_cast<u16>(1u << reg);
}

/// CS, CC, VS, VC
constexpr bool IsBranchOnOneOfCV(const Inst& inst) {
    return inst.op == Op::B && (inst.cond >> 1 == 1 || inst.cond >> 1 == 3);
}

constexpr bool IsCompare(const Inst& inst) {
    return inst.op == Op::DataProc && inst.sub >= TST && inst.sub <= CMN;
}

constexpr int HostShiftOf(Shift shift) {
    return static_cast<int>(shift);
}

}  // namespace

int Translator::G(u8 guest) {
    return PINNED_GUEST_GPR[guest];
}

Translator::Tags Translator::NoTags() {
    Tags result;
    result.displacement.fill(Untagged);
    result.displacement[13] = 0;
    return result;
}

Translator::Tags Translator::Meet(const Tags& a, const Tags& b) {
    Tags result;
    for (size_t i = 0; i < result.displacement.size(); i++) {
        const s32 x = a.displacement[i], y = b.displacement[i];
        result.displacement[i] = x == Untagged || y == Untagged ? Untagged : std::max(x, y);
    }
    result.displacement[13] = 0;
    return result;
}

std::optional<u32> Translator::ReadCode(u32 pc) {
    return config.callbacks->MemoryReadCode(pc);
}

Translator::VectorMode Translator::VectorModeOf(A32::FPSCR fpscr) {
    return {static_cast<u32>(fpscr.Len()), static_cast<u32>(fpscr.Stride().value_or(0))};
}

bool Translator::IsUsable(const Inst& inst, const VectorMode& mode, const TranslatorConfig& config) {
    switch (inst.op) {
    case Op::Unsupported:
    case Op::Stop:
        return false;
    case Op::Nop:
        return !config.hook_hint_instructions;
    case Op::DataProc:
        // (Before ARMv7 an ALU operation that writes the program counter does not change to
        // Thumb)
        return !inst.IsBranch() || config.arch_version >= A32::ArchVersion::v7;
    case Op::MrcWord:
        return (config.thread_words >> inst.sub & 1) != 0;
    case Op::VArith:
    case Op::VUnary:
        // Vectors that do not fit into a bank of registers are for the recompiler proper to
        // complain about, as is a distance without a length
        return mode.stride != 0 && mode.length * mode.stride <= (inst.is_double ? 4u : 8u)
            && (mode.length != 1 || mode.stride == 1);
    default:
        return true;
    }
}

bool Translator::Supports(A32::LocationDescriptor at, u32 pc, u32 word) const {
    return IsUsable(Decode(pc, word), VectorModeOf(at.FPSCR()), config);
}

// Finding the code
// ------------------------------------------------------------------------------------------

bool Translator::Discover(u32 entry_pc) {
    constexpr u32 FARTHEST = 0x20000;

    // What is next is at the end of the list, what comes later was put there before: not by
    // moving the list, but by going through `later` when there is nothing next
    size_t later = 0;
    std::vector<u32>& next = work;
    next.clear();
    work_later.clear();
    next.push_back(entry_pc);
    leaders[entry_pc] = 3;

    const auto descriptor = [&](u32 pc) { return IR::LocationDescriptor{location.SetPC(pc).UniqueHash()}; };
    const auto add_leader = [&](u32 pc, bool from_outside, bool is_next) {
        leaders[pc] |= from_outside ? 3 : 1;
        if (is_next) {
            next.push_back(pc);
        } else {
            work_later.push_back(pc);
        }
    };

    while (!next.empty() || later < work_later.size()) {
        u32 pc;
        if (!next.empty()) {
            pc = next.back();
            next.pop_back();
        } else {
            pc = work_later[later++];
        }
        while (true) {
            if (decoded.Find(pc)) {
                break;
            }
            if (insts.size() >= instruction_limit) {
                break;
            }
            if (pc != entry_pc && config.is_known(descriptor(pc))) {
                break;
            }
            const std::optional<u32> word = ReadCode(pc);
            if (!word) {
                break;
            }
            Inst inst = Decode(pc, *word);
            if (!IsUsable(inst)) {
                if (pc == entry_pc) {
                    return false;
                }
                if (inst.op != Op::Stop && pc + 4 > pc) {
                    // The recompiler proper takes this one, and comes back behind it
                    add_leader(pc + 4, true, true);
                }
                break;
            }
            decoded[pc] = 1;
            insts.push_back(inst);
            if (inst.IsBranch()) {
                if (pc + 4 > pc) {
                    if (inst.op == Op::Bl || inst.op == Op::BlxReg || inst.op == Op::VmsrFpscr) {
                        add_leader(pc + 4, true, true);
                    } else if (inst.IsConditional()) {
                        add_leader(pc + 4, false, true);
                    }
                }
                if (inst.op == Op::B && inst.target - (entry_pc - FARTHEST) <= 2 * FARTHEST && !config.is_known(descriptor(inst.target))) {
                    add_leader(inst.target, false, false);
                }
                break;
            }
            pc += 4;
            if (pc == 0) {
                break;
            }
        }
    }
    return true;
}

void Translator::MakeBlocks() {
    std::sort(insts.begin(), insts.end(), [](const Inst& a, const Inst& b) { return a.pc < b.pc; });
    const auto is_leader = [&](u32 pc) { return leaders.Find(pc) != nullptr; };

    for (size_t i = 0; i < insts.size();) {
        Block block;
        block.first = i;
        block.pc = insts[i].pc;
        size_t j = i;
        while (true) {
            block.ticks += static_cast<u32>(config.callbacks->GetTicksForCode(false, insts[j].pc, insts[j].word));
            j++;
            if (insts[j - 1].IsBranch() || j == insts.size() || insts[j].pc != insts[j - 1].pc + 4 || is_leader(insts[j].pc)) {
                break;
            }
        }
        block.last = j;
        block.end_pc = insts[j - 1].pc + 4;
        const u32* const leader = leaders.Find(block.pc);
        block.entered_from_outside = leader && (*leader & 2) != 0;
        for (size_t k = j; k-- > i;) {
            block.flags_needed = static_cast<u8>((block.flags_needed & ~insts[k].flags_set_always) | insts[k].flags_used);
            block.flags_made |= insts[k].flags_set_always;
        }
        block_at[block.pc] = static_cast<u32>(blocks.size());
        blocks.push_back(block);
        i = j;
    }

    const auto successor_at = [&](u32 pc) {
        Successor successor;
        successor.pc = pc;
        if (const u32* const found = block_at.Find(pc)) {
            successor.block = static_cast<int>(*found);
        }
        return successor;
    };
    for (size_t b = 0; b < blocks.size(); b++) {
        Block& block = blocks[b];
        const Inst& last = insts[block.last - 1];
        if (!last.IsBranch()) {
            block.successors.push_back(successor_at(block.end_pc));
        } else {
            if (last.op == Op::B) {
                block.successors.push_back(successor_at(last.target));
            } else if (last.op == Op::Bl) {
                // Always by way of the entry other code has: nothing is known there
                Successor callee;
                callee.pc = last.target;
                block.successors.push_back(callee);
            } else {
                Successor anywhere;
                anywhere.unknown = true;
                block.successors.push_back(anywhere);
            }
            if (last.IsConditional() || last.op == Op::VmsrFpscr) {
                block.successors.push_back(successor_at(block.end_pc));
            }
        }
        for (const Successor& successor : block.successors) {
            if (successor.block >= 0) {
                blocks[static_cast<size_t>(successor.block)].num_predecessors++;
            }
        }
    }
    u32 total = 0;
    for (Block& block : blocks) {
        block.first_predecessor = total;
        total += block.num_predecessors;
        block.num_predecessors = 0;
    }
    predecessor_list.resize(total);
    for (size_t b = 0; b < blocks.size(); b++) {
        for (const Successor& successor : blocks[b].successors) {
            if (successor.block >= 0) {
                Block& after = blocks[static_cast<size_t>(successor.block)];
                predecessor_list[after.first_predecessor + after.num_predecessors++] = static_cast<int>(b);
                after.loop_header |= b >= static_cast<size_t>(successor.block);
            }
        }
    }
}

// Which flags are needed
// ------------------------------------------------------------------------------------------

u8 Translator::FlagsNeededAt(u32 pc) {
    if (const u32* const found = needed_at.Find(pc)) {
        return static_cast<u8>(*found);
    }
    u8 needed = 0;
    u8 open = FlagsAll;
    u32 at = pc, run_start = pc;
    const auto note = [&](u32 end) {
        if (end > run_start) {
            region.guest_ranges.emplace_back(run_start, end - 1);
        }
    };
    for (int n = 0; n < 10 && open != 0; n++) {
        const std::optional<u32> word = ReadCode(at);
        if (!word) {
            break;
        }
        Inst inst = Decode(at, *word);
        if (!IsUsable(inst)) {
            at += 4;
            break;
        }
        needed |= inst.flags_used & open;
        open &= static_cast<u8>(~inst.flags_set_always);
        at += 4;
        if (inst.IsBranch()) {
            if (inst.op != Op::B || inst.IsConditional()) {
                break;
            }
            note(at);
            at = run_start = inst.target;
        }
    }
    note(at);
    needed |= open;
    needed_at[pc] = needed;
    return needed;
}

void Translator::FindLiveAfter(const Block& block, std::vector<u8>& live_after) const {
    live_after.resize(block.last - block.first);
    u8 live = block.live_out;
    for (size_t i = block.last; i-- > block.first;) {
        live_after[i - block.first] = live;
        live = static_cast<u8>((live & ~insts[i].flags_set_always) | insts[i].flags_used);
    }
}

void Translator::FindFlagLiveness() {
    for (Block& block : blocks) {
        block.live_in = 0;
        block.live_out = 0;
    }
    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t b = blocks.size(); b-- > 0;) {
            Block& block = blocks[b];
            u8 live = 0;
            for (const Successor& successor : block.successors) {
                if (successor.unknown) {
                    live = FlagsAll;
                } else if (successor.block >= 0) {
                    live |= blocks[static_cast<size_t>(successor.block)].live_in;
                } else {
                    live |= FlagsNeededAt(successor.pc);
                }
            }
            const u8 live_in = static_cast<u8>((live & ~block.flags_made) | block.flags_needed);
            if (live != block.live_out || live_in != block.live_in) {
                block.live_out = live;
                block.live_in = live_in;
                changed = true;
            }
        }
    }
}

// Which registers hold host addresses
// ------------------------------------------------------------------------------------------

int Translator::FixedBase(const Inst& inst) const {
    if (inst.rn == 15 || !inst.has_imm || inst.writeback || (inst.imm != 0 && !inst.add)) {
        return -1;
    }
    if (inst.imm == 0) {
        return HOST_FASTMEM;
    }
    if (config.fixed_bases) {
        for (const DirectBase& base : DIRECT_BASES) {
            if (static_cast<u32>(base.distance) == inst.imm) {
                return base.host;
            }
        }
    }
    return -1;
}

/// Whether the access is at a register times the size of it, or at a register: that is taken as
/// a signed number of elements then
bool Translator::IsIndexOfElements(const Inst& inst) const {
    if (inst.has_imm || inst.shift != Shift::LSL || !inst.add || inst.rm == 15) {
        return false;
    }
    return inst.shift_amount == 0 ? config.guard_size >= u64{1} << 31
                                  : inst.shift_amount == inst.size && config.guard_size >= u64{1} << (31 + inst.size);
}

/// Whether the access is made through the base register as a host address, whatever the
/// register held before
bool Translator::AccessTagsBase(const Inst& inst) const {
    const size_t index = static_cast<size_t>(&inst - insts.data());
    if (index < paired.size() && (paired[index] == 2 || (index > 0 && paired[index - 1] == 2))) {
        return true;
    }
    switch (inst.op) {
    case Op::Load:
    case Op::Store:
        if (inst.rn == 15) {
            return false;
        }
        if (inst.has_imm) {
            return inst.imm != 0 && FixedBase(inst) < 0;
        }
        return !inst.writeback && IsIndexOfElements(inst);
    case Op::LoadDual:
    case Op::StoreDual:
        return inst.has_imm && inst.rn != 15;
    case Op::LoadMulti:
    case Op::StoreMulti:
        return true;
    case Op::VLoad:
    case Op::VStore:
        return inst.rn != 15 && (FixedBase(inst) < 0 || inst.count != 1);
    case Op::VLoadMulti:
    case Op::VStoreMulti:
        return true;
    default:
        return false;
    }
}

/// Whether an access that can do without makes use of a base register that is a host address
bool Translator::AccessUsesTag(const Inst& inst) const {
    switch (inst.op) {
    case Op::Load:
    case Op::Store:
        return inst.rn != 15 && inst.has_imm && (inst.imm == 0 || FixedBase(inst) >= 0);
    case Op::VLoad:
    case Op::VStore:
        return inst.rn != 15 && FixedBase(inst) >= 0 && inst.count == 1;
    default:
        return false;
    }
}

int Translator::TagSource(const Inst& inst, s32& displacement) const {
    displacement = 0;
    if (inst.op != Op::DataProc || inst.sets_flags || inst.rd == 15) {
        return -1;
    }
    if (inst.sub == MOV && !inst.has_imm && !inst.shift_by_register && inst.shift == Shift::LSL && inst.shift_amount == 0 && inst.rm != 15) {
        return inst.rm;
    }
    if ((inst.sub == ADD || inst.sub == SUB) && inst.has_imm && inst.imm < 4096 && inst.rn != 15) {
        displacement = static_cast<s32>(inst.imm);
        return inst.rn;
    }
    return -1;
}

void Translator::FindTagInfos() {
    tag_infos.resize(insts.size());
    for (size_t i = 0; i < insts.size(); i++) {
        const Inst& inst = insts[i];
        TagInfo& info = tag_infos[i];
        info.source = static_cast<s8>(TagSource(inst, info.displacement));
        info.written = inst.WrittenRegisters();
        info.tags_base = AccessTagsBase(inst);
        info.uses_tag = AccessUsesTag(inst);
        info.makes_address = false;
        switch (inst.op) {
        case Op::Load:
        case Op::Store:
        case Op::LoadDual:
        case Op::StoreDual:
        case Op::LoadMulti:
        case Op::StoreMulti:
        case Op::VLoad:
        case Op::VStore:
        case Op::VLoadMulti:
        case Op::VStoreMulti:
            info.has_base = inst.rn != 15;
            break;
        default:
            info.has_base = false;
            break;
        }
    }
}

void Translator::Transfer(const Inst& inst, Tags& t, bool carried_out) const {
    const bool in_doubt = inst.IsConditional() && !carried_out;
    Tags before;
    if (in_doubt) {
        before = t;
    }

    const TagInfo& info = TagInfoOf(inst);
    const s32 displacement = info.displacement;
    const int source = info.source;
    if (source >= 0) {
        const s32 from = t.displacement[static_cast<size_t>(source)];
        const bool keeps = from != Untagged && from + displacement <= MostDisplacement;
        t.displacement[inst.rd] = keeps ? from + displacement : Untagged;
    } else {
        const bool tags_base = info.tags_base;
        s32 base = Untagged;
        const bool has_base = info.has_base;
        if (has_base) {
            base = t.displacement[inst.rn];
            if (tags_base || (info.uses_tag && base != Untagged)) {
                base = 0;
            }
        }
        const u16 written = info.written;
        for (u32 left = written; left != 0; left &= left - 1) {
            t.displacement[static_cast<size_t>(std::countr_zero(left))] = Untagged;
        }
        if (has_base) {
            const bool overwritten = (written & RegBit(inst.rn)) != 0;
            if (!overwritten) {
                t.displacement[inst.rn] = base;
            } else if (inst.writeback && tags_base) {
                // Moved on as a host address by what it was moved
                switch (inst.op) {
                case Op::LoadMulti:
                case Op::StoreMulti:
                    t.displacement[inst.rn] = std::popcount(inst.list) * 4;
                    break;
                default:
                    t.displacement[inst.rn] = static_cast<s32>(inst.imm);
                    break;
                }
            }
        }
    }
    if (info.makes_address) {
        t.displacement[inst.rd] = 0;
    }
    t.displacement[13] = 0;

    if (in_doubt) {
        t = Meet(before, t);
    }
}

u16 Translator::WantedBefore(const Inst& inst, u16 wanted) const {
    const u16 after = wanted;
    const TagInfo& info = TagInfoOf(inst);
    const int source = info.source;
    if (source >= 0) {
        const bool wants = wanted & RegBit(inst.rd);
        wanted &= static_cast<u16>(~RegBit(inst.rd));
        if (wants) {
            wanted |= RegBit(static_cast<u8>(source));
        }
    } else {
        wanted &= static_cast<u16>(~info.written);
        if (info.tags_base) {
            wanted |= RegBit(inst.rn);
        }
    }
    return inst.IsConditional() ? static_cast<u16>(wanted | after) : wanted;
}

void Translator::FindTags() {
    // Which registers are used as addresses from a block on
    bool changed = true;
    while (changed) {
        changed = false;
        for (size_t b = blocks.size(); b-- > 0;) {
            Block& block = blocks[b];
            u16 wanted = 0;
            for (const Successor& successor : block.successors) {
                if (successor.block >= 0 && !blocks[static_cast<size_t>(successor.block)].entered_from_outside) {
                    wanted |= blocks[static_cast<size_t>(successor.block)].wanted_in;
                }
            }
            if (block.wanted_out == wanted) {
                continue;
            }
            block.wanted_out = wanted;
            for (size_t i = block.last; i-- > block.first;) {
                wanted = WantedBefore(insts[i], wanted);
            }
            if (wanted != block.wanted_in) {
                block.wanted_in = wanted;
                changed = true;
            }
        }
    }

    // Which constants are used as addresses
    if (config.literal_addresses) {
        for (const Block& block : blocks) {
            u16 wanted = block.wanted_out;
            for (size_t i = block.last; i-- > block.first;) {
                const Inst& inst = insts[i];
                if (inst.op == Op::Load && inst.rn == 15 && inst.rd < 13 && (wanted & RegBit(inst.rd)) != 0 && !inst.IsConditional() && LoadsConstant(inst)) {
                    tag_infos[i].makes_address = true;
                }
                wanted = WantedBefore(inst, wanted);
            }
        }
    }

    // Which hold a host address at the start of each block. At the head of a loop the registers
    // the loop uses as addresses are taken to hold one if they do at the end of the loop: what
    // comes into the loop sees to it (see below).
    given_up.assign(blocks.size(), 0);
    for (int pass = 0;; pass++) {
        if (pass == 24) {
            for (Block& block : blocks) {
                block.in = NoTags();
                block.out = NoTags();
            }
            return;
        }
        changed = false;
        for (size_t b = 0; b < blocks.size(); b++) {
            Block& block = blocks[b];
            Tags in = NoTags();
            if (!block.entered_from_outside) {
                bool any = false;
                for (const int p : Predecessors(block)) {
                    const Block& predecessor = blocks[static_cast<size_t>(p)];
                    if (!predecessor.visited) {
                        continue;
                    }
                    in = any ? Meet(in, predecessor.out) : predecessor.out;
                    any = true;
                }
                if (!any) {
                    continue;
                }
                if (block.loop_header) {
                    for (u8 reg = 0; reg < 13; reg++) {
                        if (!(block.wanted_in & RegBit(reg)) || in.displacement[reg] != Untagged) {
                            continue;
                        }
                        bool at_the_end = true;
                        s32 displacement = 0;
                        for (const int p : Predecessors(block)) {
                            const Block& predecessor = blocks[static_cast<size_t>(p)];
                            if (p < static_cast<int>(b) || !predecessor.visited) {
                                continue;
                            }
                            const s32 there = predecessor.out.displacement[reg];
                            at_the_end &= there != Untagged;
                            displacement = std::max(displacement, there);
                        }
                        if (at_the_end) {
                            in.displacement[reg] = displacement;
                        }
                    }
                }
            }
            for (u8 reg = 0; reg < 13; reg++) {
                if (block.visited && pass > 6 && in.displacement[reg] != block.in.displacement[reg]) {
                    given_up[b] |= RegBit(reg);
                }
                if (given_up[b] & RegBit(reg)) {
                    in.displacement[reg] = Untagged;
                }
            }
            if (block.visited && in == block.in) {
                continue;
            }
            block.visited = true;
            block.in = in;
            block.out = in;
            for (size_t i = block.first; i < block.last; i++) {
                Transfer(insts[i], block.out, false);
            }
            changed = true;
        }
        if (!changed) {
            break;
        }
    }

    for (Block& block : blocks) {
        if (!block.visited) {
            block.in = NoTags();
            block.out = NoTags();
            block.entered_from_outside = true;
        }
    }
    for (Block& block : blocks) {
        for (const int p : Predecessors(block)) {
            Block& predecessor = blocks[static_cast<size_t>(p)];
            for (u8 reg = 0; reg < 15; reg++) {
                if (block.in.displacement[reg] != Untagged && predecessor.out.displacement[reg] == Untagged) {
                    predecessor.tag_at_end |= RegBit(reg);
                }
            }
        }
    }
}

// Which accesses are made two at once
// ------------------------------------------------------------------------------------------

bool Translator::IsPairable(const Inst& a, const Inst& b) const {
    if (!config.pair_accesses || a.IsConditional() || b.IsConditional() || a.op != b.op || a.rn != b.rn || a.rn == 15) {
        return false;
    }
    if (config.is_checked(a.pc) || config.is_checked(b.pc)) {
        return false;
    }
    const auto offset = [](const Inst& inst) { return inst.add ? static_cast<s32>(inst.imm) : -static_cast<s32>(inst.imm); };
    const s32 low = std::min(offset(a), offset(b));
    if (std::max(offset(a), offset(b)) != low + 4 || low % 4 != 0 || low < -256 || low > 252) {
        return false;
    }
    switch (a.op) {
    case Op::Load:
    case Op::Store:
        if (a.size != 2 || b.size != 2 || !a.has_imm || !b.has_imm || a.writeback || b.writeback || a.rd == 15 || b.rd == 15) {
            return false;
        }
        // (A register loaded twice, or that the second address is made from)
        return a.op == Op::Store || (a.rd != b.rd && a.rd != a.rn);
    case Op::VLoad:
    case Op::VStore:
        return a.count == 1 && b.count == 1 && FpRegister(a.vd) >= 0 && FpRegister(b.vd) >= 0 && (a.op == Op::VStore || a.vd != b.vd);
    default:
        return false;
    }
}

bool Translator::PairTagsBase(const Inst& a, const Inst& b) const {
    return FixedBase(a) < 0 || FixedBase(b) < 0;
}

void Translator::FindPairs() {
    paired.assign(insts.size(), 0);
    for (const Block& block : blocks) {
        for (size_t i = block.first; i + 1 < block.last; i++) {
            if (IsPairable(insts[i], insts[i + 1])) {
                paired[i] = PairTagsBase(insts[i], insts[i + 1]) ? 2 : 1;
                i++;
            }
        }
    }
}

// What the blocks cost in time
// ------------------------------------------------------------------------------------------

/// The time a block takes is taken off the count where it ends. What a block that comes after it
/// takes can be taken off with it, and that one has nothing left to take off: the sum along every
/// way through the region is what it was. All the blocks that can come after it then begin with the
/// same already paid, whichever they are (those it does not all belong to take off the rest, or
/// put something back). Where the region is left instead it is put back on the way out, and where
/// other code comes in it is taken off on the way in.
void Translator::FindCharges() {
    for (Block& block : blocks) {
        block.prepaid = 0;
        block.charge = static_cast<s32>(block.ticks);
    }
    if (!config.merge_time || !config.count_cycles) {
        return;
    }

    // How often a block is run, roughly: by which ways it can be come by
    constexpr u32 LOOP = 8;
    frequency.assign(blocks.size(), 0);
    depth.assign(blocks.size(), 1);
    for (size_t b = 0; b < blocks.size(); b++) {
        for (const Successor& successor : blocks[b].successors) {
            if (successor.block >= 0 && successor.block <= static_cast<int>(b)) {
                for (size_t in_loop = static_cast<size_t>(successor.block); in_loop <= b; in_loop++) {
                    depth[in_loop] = std::min<u32>(depth[in_loop] * LOOP, LOOP * LOOP * LOOP);
                }
            }
        }
    }
    const auto weight = [&](size_t b) { return frequency[b] * static_cast<float>(depth[b]); };
    for (size_t b = 0; b < blocks.size(); b++) {
        if (blocks[b].entered_from_outside) {
            // (After a call: as often as that)
            frequency[b] += b > 0 && blocks[b - 1].end_pc == blocks[b].pc && !FallsThrough(blocks[b - 1]) ? frequency[b - 1] : 1.0f;
        }
        float forward = 0;
        for (const Successor& successor : blocks[b].successors) {
            forward += successor.block > static_cast<int>(b) || successor.block < 0 ? 1.0f : 0.0f;
        }
        for (const Successor& successor : blocks[b].successors) {
            if (successor.block > static_cast<int>(b)) {
                frequency[static_cast<size_t>(successor.block)] += frequency[b] / forward;
            }
        }
    }

    // Blocks that come after the same block are paid for together, all the same before them
    group.resize(blocks.size());
    for (size_t b = 0; b < blocks.size(); b++) {
        group[b] = b;
    }
    const auto find = [&](size_t b) {
        while (group[b] != b) {
            group[b] = group[group[b]];
            b = group[b];
        }
        return b;
    };
    for (const Block& block : blocks) {
        int first = -1;
        for (const Successor& successor : block.successors) {
            if (successor.block < 0) {
                continue;
            }
            if (first < 0) {
                first = successor.block;
            } else {
                group[find(static_cast<size_t>(successor.block))] = find(static_cast<size_t>(first));
            }
        }
    }
    successor_group.assign(blocks.size(), -1);
    first_member.assign(blocks.size(), -1);
    next_member.assign(blocks.size(), blocks.size());
    // What it costs to have anything paid before a group: where the program leaves the region
    // instead it is given back
    back.assign(blocks.size(), 0);
    for (size_t b = blocks.size(); b-- > 0;) {
        int& first = first_member[find(b)];
        next_member[b] = first >= 0 ? static_cast<size_t>(first) : blocks.size();
        first = static_cast<int>(b);
        float outside = 0;
        for (const Successor& successor : blocks[b].successors) {
            if (successor.block >= 0) {
                successor_group[b] = static_cast<int>(find(static_cast<size_t>(successor.block)));
            } else {
                outside += 0.5f;
            }
        }
        if (successor_group[b] >= 0) {
            back[static_cast<size_t>(successor_group[b])] += outside * weight(b);
            // A loop's conditional branch back pays it only once the time has been looked at (see
            // EmitTerminator): two instructions more in every turn of the loop, the payment and a
            // branch of its own back to the loop's head; one, the payment behind the branch, where
            // the branch is seldom taken
            const Inst& last = insts[blocks[b].last - 1];
            if (last.op == Op::B && last.IsConditional() && last.target <= last.pc && blocks[b].successors.front().block >= 0) {
                const float more = LeavesLoop(b, blocks[b].successors.front().block) ? 1.0f : 2.0f;
                back[static_cast<size_t>(successor_group[b])] += more * weight(b);
            }
        }
    }

    // One member of a group has all of its time paid before it: the one that is come to most, of
    // those where it is known what comes after. From the end of the code on.
    constexpr s64 MOST = 1000;
    amount.assign(blocks.size(), -1);
    constexpr s64 UNKNOWN = -1, UNDER_WAY = -2;
    const auto consider = [&](const auto& consider, size_t g) -> void {
        s64 chosen = 0;
        float best = 0;
        amount[g] = UNDER_WAY;
        for (size_t member = static_cast<size_t>(first_member[g]); member < blocks.size(); member = next_member[member]) {
            const int after = successor_group[member];
            if (after >= 0 && amount[static_cast<size_t>(after)] == UNKNOWN) {
                consider(consider, static_cast<size_t>(after));
            }
            if (after >= 0 && amount[static_cast<size_t>(after)] == UNDER_WAY) {
                // (Round a loop)
                continue;
            }
            const s64 whole = static_cast<s64>(blocks[member].ticks) + (after >= 0 ? amount[static_cast<size_t>(after)] : 0);
            if (whole > MOST) {
                continue;
            }
            float gain = -back[g];
            for (size_t other = static_cast<size_t>(first_member[g]); other < blocks.size(); other = next_member[other]) {
                const float outside = !blocks[other].entered_from_outside ? 0.0f : other > 0 && blocks[other - 1].end_pc == blocks[other].pc ? weight(other - 1) : 1.0f;
                if (other == member) {
                    gain += weight(other) - std::min(outside, weight(other));
                } else {
                    gain -= outside;
                }
            }
            if (gain > best) {
                best = gain;
                chosen = whole;
            }
        }
        amount[g] = chosen;
    };
    for (size_t b = 0; b < blocks.size(); b++) {
        if (amount[find(b)] == UNKNOWN) {
            consider(consider, find(b));
        }
    }
    for (size_t b = 0; b < blocks.size(); b++) {
        const s64 before = amount[find(b)];
        const s64 after = successor_group[b] >= 0 ? amount[static_cast<size_t>(successor_group[b])] : 0;
        blocks[b].prepaid = static_cast<u32>(before);
        blocks[b].charge = static_cast<s32>(static_cast<s64>(blocks[b].ticks) - before + after);
        blocks[b].paid_after = static_cast<u32>(after);
    }
}

/// Whether the code of a block goes on into the one behind it
bool Translator::FallsThrough(const Block& block) const {
    const Inst& last = insts[block.last - 1];
    return !last.IsBranch() || last.IsConditional() || last.op == Op::VmsrFpscr;
}

/// Whether a branch back from a block to another (-1: out of the region) leaves a loop the block is
/// in: one whose own way back comes from further on and goes less far back. Such a branch is taken
/// once for all the turns of that loop, and what lies behind it is what mostly runs.
bool Translator::LeavesLoop(size_t block, int target) const {
    for (size_t later = block + 1; later < blocks.size(); later++) {
        for (const Successor& successor : blocks[later].successors) {
            if (successor.block > target && successor.block <= static_cast<int>(block)) {
                return true;
            }
        }
    }
    return false;
}

// Where C and V are put aside
// ------------------------------------------------------------------------------------------

/// Whether they are aside where the block ends, if they are (or are not) where it begins
bool Translator::FlagsAsideAfter(const Block& block, bool aside) {
    u8 all_set = 0;
    for (size_t i = block.first; i < block.last; i++) {
        all_set |= insts[i].flags_set;
    }
    if (all_set == 0 && (block.flags_needed & FlagsCV) == 0) {
        return aside;
    }
    std::vector<u8>& live_after = aside_scratch;
    FindLiveAfter(block, live_after);
    for (size_t i = block.first; i < block.last; i++) {
        const Inst& inst = insts[i];
        const u8 after = live_after[i - block.first];
        if ((inst.flags_used & FlagsCV) != 0 && !IsBranchOnOneOfCV(inst)) {
            aside = false;
        }
        const u8 needed = static_cast<u8>(inst.flags_set & after);
        if (needed == 0) {
            continue;
        }
        if (inst.flags_set == FlagsAll) {
            aside = false;
        } else if ((inst.flags_set & after & FlagC) != 0) {
            // With a carry of its own, that goes aside unless it is as the host has it
            aside = !inst.IsConditional() && !CarryComesOut(inst, after);
        } else if ((after & ~inst.flags_set) != 0 && !inst.IsConditional()) {
            aside = true;
        } else if ((after & ~inst.flags_set) == 0) {
            aside = false;
        }
    }
    return aside;
}

void Translator::FindFlagsAside() {
    for (Block& block : blocks) {
        block.flags_aside_in = false;
        block.flags_aside_out = false;
    }
    if (!config.lazy_flags) {
        return;
    }
    // To begin with everywhere where something comes after that looks at them, and then taken
    // back where a block before does not have them aside
    for (Block& block : blocks) {
        block.flags_aside_in = !block.entered_from_outside && (block.live_in & FlagsCV) != 0 && !(block.num_predecessors == 0);
    }
    bool changed = true;
    while (changed) {
        changed = false;
        for (Block& block : blocks) {
            block.flags_aside_out = FlagsAsideAfter(block, block.flags_aside_in);
        }
        for (Block& block : blocks) {
            if (!block.flags_aside_in) {
                continue;
            }
            for (const int p : Predecessors(block)) {
                if (!blocks[static_cast<size_t>(p)].flags_aside_out) {
                    block.flags_aside_in = false;
                    changed = true;
                    break;
                }
            }
        }
    }
}

// Emission: the small things
// ------------------------------------------------------------------------------------------

void Translator::PutFlagsAside() {
    if (!flags_aside) {
        code.MrsNzcv(HOST_CARRY);
        flags_aside = true;
        carry_valid = true;
    }
}

void Translator::FlagsRedefined() {
    flags_aside = false;
    carry_valid = false;
}

/// The program goes on in this code as long as the mode stays what it is, which is when this sets
/// the flags or puts back what another function has left as it was
void Translator::EmitVmsr(const Inst& inst) {
    constexpr u32 MODE_BITS = A32::LocationDescriptor::FPSCR_MODE_MASK;
    constexpr u32 STATUS_BITS = 0x0800009F;
    const int rm = G(inst.rm);
    code.LogicImm(Assembler::Logic::And, T0, rm, *Assembler::BitImm(0xF0000000));
    code.StrW(T0, HOST_STATE, static_cast<u32>(config.state_fpsr_nzcv_offset));
    code.MovImm(T1, STATUS_BITS);
    code.LogicReg(Assembler::Logic::And, false, T1, rm, T1);
    code.MsrFpsr(T1);
    code.MovImm(T1, MODE_BITS);
    code.LogicReg(Assembler::Logic::And, false, T0, rm, T1);
    code.MovImm(T1, static_cast<u32>(location.UniqueHash() >> 32) & MODE_BITS);
    code.LogicReg(Assembler::Logic::Eor, false, T1, T0, T1);
    mode_stubs.push_back({inst.pc, 0, code.NewLabel()});
    code.Cbz(true, T1, mode_stubs.back().label);
    fp_flags_in_host = false;
}

bool Translator::NeedsCarryAt(const Successor& successor) {
    if (successor.unknown) {
        return true;
    }
    if (successor.block >= 0) {
        return (blocks[static_cast<size_t>(successor.block)].live_in & FlagsCV) != 0;
    }
    return (FlagsNeededAt(successor.pc) & FlagsCV) != 0;
}

void Translator::EmitFlagsBack() {
    code.MrsNzcv(T0);
    code.Bfxil(T0, HOST_CARRY, 0, 30);
    code.MsrNzcv(T0);
}

void Translator::BringFlagsBack() {
    if (flags_aside) {
        EmitFlagsBack();
        flags_aside = false;
    }
}

void Translator::EmitReturnAddress(u32 pc) {
    if (config.literal_return_addresses && !Assembler::IsOneInstructionImm(pc)) {
        code.LdrLiteralW(G(14), pc);
    } else {
        code.MovImm(G(14), pc);
    }
}

void Translator::EmitConstant(int host, u32 value) {
    if (config.literal_constants && !Assembler::IsOneInstructionImm(value)) {
        code.LdrLiteralW(host, value);
    } else {
        code.MovImm(host, value);
    }
}

bool Translator::LoadsConstant(const Inst& inst) const {
    const u32 address = inst.add ? inst.pc + 8 + inst.imm : inst.pc + 8 - inst.imm;
    return inst.op == Op::Load && inst.rn == 15 && inst.has_imm && inst.size == 2 && config.fold_read_only_loads && (address & 3) == 0 && config.callbacks->IsReadOnlyMemory(address);
}

void Translator::EnsureTagged(u8 guest) {
    if (!IsTagged(guest)) {
        code.AddSubExt(true, false, G(guest), HOST_FASTMEM, G(guest), HUXTW);
        tags.displacement[guest] = 0;
    }
}

void Translator::RetagStackPointer() {
    code.AddSubExt(true, false, G(13), HOST_FASTMEM, G(13), HUXTW);
}

int Translator::FpRegister(u8 s_index) const {
    return s_index < config.pinned_fp_registers ? PinnedGuestFpr(s_index) : -1;
}

int Translator::ReadS(u8 s_index, int temp) {
    if (const int host = FpRegister(s_index); host >= 0) {
        return host;
    }
    code.LdrS(temp, HOST_STATE, static_cast<u32>(config.state_ext_regs_offset) + s_index * 4u);
    return temp;
}

int Translator::DestinationS(u8 s_index, int temp) const {
    const int host = FpRegister(s_index);
    return host >= 0 ? host : temp;
}

void Translator::FinishS(u8 s_index, int host) {
    if (FpRegister(s_index) < 0) {
        code.StrS(host, HOST_STATE, static_cast<u32>(config.state_ext_regs_offset) + s_index * 4u);
    }
}

int Translator::ReadD(u8 s_index, int temp) {
    const int low = FpRegister(s_index);
    if (low < 0) {
        code.LdrD(temp, HOST_STATE, static_cast<u32>(config.state_ext_regs_offset) + s_index * 4u);
    } else {
        code.Fmov(false, temp, low);
        code.InsLane1(temp, FpRegister(static_cast<u8>(s_index + 1)));
    }
    return temp;
}

void Translator::WriteD(u8 s_index, int host, int) {
    const int low = FpRegister(s_index);
    if (low < 0) {
        code.StrD(host, HOST_STATE, static_cast<u32>(config.state_ext_regs_offset) + s_index * 4u);
    } else {
        code.Fmov(false, low, host);
        code.DupLane1(FpRegister(static_cast<u8>(s_index + 1)), host);
    }
}

void Translator::EmitTicks(s32 ticks) {
    if (!config.count_cycles || ticks == 0) {
        return;
    }
    const u32 distance = static_cast<u32>(ticks < 0 ? -ticks : ticks);
    if (Assembler::IsAddSubImm(distance)) {
        code.AddSubImm(true, ticks > 0, false, HOST_TICKS, HOST_TICKS, distance);
    } else {
        code.MovImm(T0, distance);
        code.AddSubReg(true, ticks > 0, false, HOST_TICKS, HOST_TICKS, T0);
    }
}

Assembler::Label Translator::ExitStub(u32 pc, bool aside, u32 ticks_back) {
    for (const Stub& stub : stubs) {
        if (stub.pc == pc && stub.flags_aside == aside && stub.ticks_back == ticks_back) {
            return stub.label;
        }
    }
    stubs.push_back({pc, aside, ticks_back, code.NewLabel()});
    return stubs.back().label;
}

void Translator::EmitLinkedJump(u32 pc, bool is_call) {
    is_call &= config.host_returns && config.entry_table;
    if (config.link_blocks) {
        pending_links.push_back({code.Offset(), pc, is_call});
    }
    if (is_call) {
        code.Bl(ExitStub(pc));
    } else {
        code.B(ExitStub(pc));
    }
}

void Translator::EmitJump(const Successor& successor) {
    if (successor.block >= 0) {
        code.B(blocks[static_cast<size_t>(successor.block)].label);
    } else {
        EmitLinkedJump(successor.pc);
    }
}

void Translator::EmitRelocation(LinkTarget target) {
    region.relocations.emplace_back(Relocation{code.Offset(), target});
    code.Emit(NOP);
}

void Translator::NoteReadOnlyWord(u32 address) {
    region.guest_ranges.emplace_back(address, address + 3);
    region.read_only_words.push_back(address);
}

/// To the code for an address in a register: the table of blocks by address, as in the
/// recompiler proper (EmitBlockLookup), but with the location put together in a register, not
/// stored to the state and read back.
/// Whether the instruction is what a function returns with
bool Translator::IsReturn(const Inst& inst) {
    switch (inst.op) {
    case Op::Bx:
        return inst.rm == 14;
    case Op::DataProc:
        return inst.sub == MOV && !inst.has_imm && !inst.shift_by_register && inst.shift == Shift::LSL && inst.shift_amount == 0 && inst.rm == 14 && inst.rd == 15;
    case Op::Load:
        return inst.rd == 15 && inst.rn == 13 && inst.writeback;
    case Op::LoadMulti:
        return inst.rn == 13 && inst.writeback && (inst.list & 0x8000) != 0;
    default:
        return false;
    }
}

void Translator::EmitIndirect(int target, Jump jump) {
    IndirectStub* stub = nullptr;
    for (IndirectStub& other : indirect_stubs) {
        if (other.target == target) {
            stub = &other;
        }
    }
    if (!stub) {
        indirect_stubs.push_back({target, code.NewLabel(), code.NewLabel()});
        stub = &indirect_stubs.back();
    }
    const Assembler::Label miss = stub->miss, thumb = stub->thumb;

    if (!config.entry_table) {
        code.Tbz(true, target, 0, thumb);
    }
    if (config.count_cycles && !(config.unlooked_returns && jump != Jump::Plain)) {
        code.Tbz(true, HOST_TICKS, 63, miss);
    }
    if (config.entry_table && config.host_returns) {
        // As long as there is no code of the guest's where it goes, the code that is there instead
        // (JumpTarget) has to find out which register the target is in. It knows it by which of
        // these it was come by: that is in X30, or looked at by X30.
        if (jump == Jump::Call) {
            code.MemRegister(true, 2, false, false, T3, HOST_ENTRY_TABLE, target, HUXTW, true);
            code.Blr(T3);
            return;
        }
        const bool by_link_register = jump == Jump::Return && target == G(14);
        if (!by_link_register && target != HOST_TARGET) {
            code.Mov(HOST_TARGET, target);
            target = HOST_TARGET;
        }
        const int entry = by_link_register ? T3 : T0;
        code.MemRegister(true, 2, false, false, entry, HOST_ENTRY_TABLE, target, HUXTW, true);
        if (jump == Jump::Return) {
            code.Ret(entry);
        } else {
            code.Br(entry);
        }
        return;
    }
    if (config.entry_table) {
        // (Noting where it came from, for the code that is there as long as there is none of
        // the guest's: it finds the target's register in the first of these two)
        code.MemRegister(true, 2, false, false, T0, HOST_ENTRY_TABLE, target, HUXTW, true);
        code.Blr(T0);
        return;
    }
    code.Mov(0, target);
    const u32 upper = static_cast<u32>(location.UniqueHash() >> 32);
    if (upper != 0) {
        code.MovkTop(0, upper >> 16);
    }
    code.LdrX(T0, HOST_SP, static_cast<u32>(config.stack_dispatch_table_offset));
    code.Ubfx(1, 0, 2, FastDispatchTableBits);
    code.AddSubReg(true, false, false, T0, T0, 1, HLSL, 4);
    // (Not T2: the target may be in it, and is still looked at where nothing was found)
    static_assert(T4 != HOST_TARGET && T3 != HOST_TARGET);
    code.LdpX(T4, T3, T0);
    code.Emit(0xCA000000 | 0u << 16 | static_cast<u32>(T4) << 5 | static_cast<u32>(T4));  // eor x4, x4, x0
    code.CbzX(true, T4, miss);
    code.Br(T3);
}

// Emission: operands
// ------------------------------------------------------------------------------------------

int Translator::RegisterOf(const Inst& inst, u8 guest, int temp) {
    if (guest == 15) {
        code.MovImm(temp, inst.pc + 8);
        return temp;
    }
    return G(guest);
}

Translator::Operand Translator::GetOperand(const Inst& inst, bool allow_shift, bool allow_rotate, int temp) {
    Operand operand;
    if (inst.has_imm) {
        operand.is_imm = true;
        operand.imm = inst.imm;
        return operand;
    }

    if (inst.shift_by_register) {
        const int rm = G(inst.rm), rs = G(inst.rs);
        operand.reg = temp;
        if (inst.shift == Shift::ROR) {
            code.ShiftReg(false, temp, rm, rs, HROR);
            return operand;
        }
        // On 64 bits, where an amount up to 63 gives what the guest's does; the byte of the
        // amount can be more than that
        const Assembler::Label done = code.NewLabel();
        const int amount = T1;
        ASSERT(temp != amount);
        if (inst.shift == Shift::ASR) {
            code.Sbfm(true, temp, rm, 0, 31);
        } else {
            code.Mov(temp, rm);
        }
        code.Ubfx(amount, rs, 0, 8);
        code.ShiftReg(true, temp, temp, amount, HostShiftOf(inst.shift));
        code.ShiftImm(amount, amount, HLSR, 6);
        code.Cbz(false, amount, done);
        if (inst.shift == Shift::ASR) {
            code.ShiftImm(temp, rm, HASR, 31);
        } else {
            code.MovImm(temp, 0);
        }
        code.Bind(done);
        return operand;
    }

    if (inst.rm == 15) {
        const u32 pc = inst.pc + 8;
        switch (inst.shift) {
        case Shift::LSL:
            operand.is_imm = true;
            operand.imm = pc << inst.shift_amount;
            return operand;
        case Shift::LSR:
            operand.is_imm = true;
            operand.imm = inst.shift_amount == 32 ? 0 : pc >> inst.shift_amount;
            return operand;
        case Shift::ASR:
            operand.is_imm = true;
            operand.imm = static_cast<u32>(static_cast<s32>(pc) >> std::min<int>(inst.shift_amount, 31));
            return operand;
        case Shift::ROR:
            operand.is_imm = true;
            operand.imm = std::rotr(pc, inst.shift_amount);
            return operand;
        case Shift::RRX:
            code.MovImm(temp, pc);
            code.Csinc(T1, ZR, ZR, COND_CC);
            code.Extr(temp, T1, temp, 1);
            operand.reg = temp;
            return operand;
        }
    }

    operand.reg = G(inst.rm);
    switch (inst.shift) {
    case Shift::LSL:
        operand.shift = HLSL;
        operand.amount = inst.shift_amount;
        break;
    case Shift::LSR:
        if (inst.shift_amount == 32) {
            operand.is_imm = true;
            operand.imm = 0;
            return operand;
        }
        operand.shift = HLSR;
        operand.amount = inst.shift_amount;
        break;
    case Shift::ASR:
        operand.shift = HASR;
        operand.amount = std::min<int>(inst.shift_amount, 31);
        break;
    case Shift::ROR:
        operand.shift = HROR;
        operand.amount = inst.shift_amount;
        break;
    case Shift::RRX:
        code.Csinc(temp, ZR, ZR, COND_CC);
        code.Extr(temp, temp, G(inst.rm), 1);
        operand.reg = temp;
        return operand;
    }
    if (operand.amount != 0 && (!allow_shift || (operand.shift == HROR && !allow_rotate))) {
        code.ShiftImm(temp, operand.reg, operand.shift, static_cast<u32>(operand.amount));
        operand.reg = temp;
        operand.shift = HLSL;
        operand.amount = 0;
    }
    return operand;
}

void Translator::EmitOperandToRegister(int rd, const Operand& operand) {
    if (operand.is_imm) {
        code.MovImm(rd, operand.imm);
    } else if (operand.amount != 0) {
        code.ShiftImm(rd, operand.reg, operand.shift, static_cast<u32>(operand.amount));
    } else if (rd != operand.reg) {
        code.Mov(rd, operand.reg);
    }
}

void Translator::EmitAdd(bool sub, bool s, int rd, int rn, const Operand& operand, int temp) {
    if (!operand.is_imm) {
        code.AddSubReg(false, sub, s, rd, rn, operand.reg, operand.shift, operand.amount);
        return;
    }
    const u32 imm = operand.imm;
    if (Assembler::IsAddSubImm(imm)) {
        if (imm == 0 && !s) {
            if (rd != rn) {
                code.Mov(rd, rn);
            }
            return;
        }
        code.AddSubImm(false, sub, s, rd, rn, imm);
    } else if (Assembler::IsAddSubImm(0u - imm)) {
        code.AddSubImm(false, !sub, s, rd, rn, 0u - imm);
    } else if (!s && imm < (1u << 24)) {
        code.AddSubImm(false, sub, false, rd, rn, imm & 0xFFF000);
        code.AddSubImm(false, sub, false, rd, rd, imm & 0xFFF);
    } else {
        code.MovImm(temp, imm);
        code.AddSubReg(false, sub, s, rd, rn, temp);
    }
}

void Translator::EmitLogic(Assembler::Logic op, bool invert, int rd, int rn, const Operand& operand, int temp) {
    using Logic = Assembler::Logic;
    if (!operand.is_imm) {
        if (op == Logic::Orr && rn == ZR && !invert) {
            EmitOperandToRegister(rd, operand);
        } else {
            code.LogicReg(op, invert, rd, rn, operand.reg, operand.shift, operand.amount);
        }
        return;
    }
    const u32 imm = invert ? ~operand.imm : operand.imm;
    if (op == Logic::Orr && rn == ZR) {
        code.MovImm(rd, imm);
        return;
    }
    if (const auto encoded = Assembler::BitImm(imm)) {
        code.LogicImm(op, rd, rn, *encoded);
        return;
    }
    if (imm == 0) {
        switch (op) {
        case Logic::And:
            code.MovImm(rd, 0);
            return;
        case Logic::Ands:
            code.LogicReg(Logic::Ands, false, rd, ZR, ZR);
            return;
        default:
            if (rd != rn) {
                code.Mov(rd, rn);
            }
            return;
        }
    }
    if (imm == 0xFFFFFFFF) {
        switch (op) {
        case Logic::And:
            if (rd != rn) {
                code.Mov(rd, rn);
            }
            return;
        case Logic::Ands:
            code.LogicReg(Logic::Ands, false, rd, rn, rn);
            return;
        case Logic::Orr:
            code.MovImm(rd, imm);
            return;
        case Logic::Eor:
            code.LogicReg(Logic::Orr, true, rd, ZR, rn);
            return;
        }
    }
    code.MovImm(temp, imm);
    code.LogicReg(op, false, rd, rn, temp);
}

// Emission: data processing
// ------------------------------------------------------------------------------------------

int Translator::ShifterCarry(const Inst& inst, u32& bit) const {
    if (inst.has_imm) {
        return inst.imm_carry;
    }
    switch (inst.shift) {
    case Shift::LSL:
        bit = 32u - inst.shift_amount;
        break;
    case Shift::LSR:
    case Shift::ASR:
    case Shift::ROR:
        bit = inst.shift_amount - 1u;
        break;
    case Shift::RRX:
        bit = 0;
        break;
    }
    return inst.rm == 15 ? static_cast<int>(((inst.pc + 8) >> bit) & 1) : -1;
}

bool Translator::IsMoveShiftedLeft(const Inst& inst) {
    return inst.op == Op::DataProc && inst.sub == MOV && !inst.has_imm && !inst.shift_by_register && inst.rm != 15 && inst.shift == Shift::LSL && inst.shift_amount != 0;
}

bool Translator::CarryComesOut(const Inst& inst, u8 live_after) {
    const u8 preserved = static_cast<u8>(live_after & ~inst.flags_set);
    return preserved == 0 && (IsMoveShiftedLeft(inst) || (inst.has_imm && inst.imm_carry == 0));
}

/// The carry of a logic operation goes where the program's C and V are kept while the host's are
/// something else, and V with it if that is to be preserved
void Translator::PutCarryAside(const Inst& inst, u8 preserved) {
    u32 bit = 0;
    const int known = ShifterCarry(inst, bit);
    if ((preserved & FlagV) != 0) {
        PutFlagsAside();
        if (known == 0) {
            code.LogicImm(Assembler::Logic::And, HOST_CARRY, HOST_CARRY, *Assembler::BitImm(0xDFFFFFFF));
        } else if (known == 1) {
            code.LogicImm(Assembler::Logic::Orr, HOST_CARRY, HOST_CARRY, *Assembler::BitImm(0x20000000));
        } else {
            code.Ubfx(T3, G(inst.rm), bit, 1);
            code.Bfi(false, HOST_CARRY, T3, 29, 1);
        }
        return;
    }
    if (known >= 0) {
        code.MovImm(HOST_CARRY, known == 1 ? 0x20000000 : 0);
    } else if (bit == 29) {
        code.Mov(HOST_CARRY, G(inst.rm));
    } else {
        code.ShiftImm(HOST_CARRY, G(inst.rm), HROR, (bit + 3) % 32);
    }
    flags_aside = true;
    carry_valid = true;
}

void Translator::EmitLogicFlags(const Inst& inst, u8 live_after, const std::function<int()>& emit_result) {
    const u8 preserved = static_cast<u8>(live_after & ~inst.flags_set);
    const bool carry_needed = (inst.flags_set & live_after & FlagC) != 0;
    fp_flags_in_host = false;

    if (preserved != 0) {
        if (flags_aside) {
            code.Mov(T2, HOST_CARRY);
        } else {
            code.MrsNzcv(T2);
        }
    }
    FlagsRedefined();
    int known_carry = -1;
    if (carry_needed) {
        u32 bit = 0;
        known_carry = ShifterCarry(inst, bit);
        if (known_carry < 0) {
            code.Ubfx(T3, G(inst.rm), bit, 1);
        }
    }
    const int result = emit_result();
    code.LogicReg(Assembler::Logic::Ands, false, ZR, result, result);
    code.MrsNzcv(T4);
    if (preserved != 0) {
        const u32 bits = static_cast<u32>(preserved) << 28;
        if (const auto encoded = Assembler::BitImm(bits)) {
            code.LogicImm(Assembler::Logic::And, T2, T2, *encoded);
        } else {
            code.MovImm(T0, bits);
            code.LogicReg(Assembler::Logic::And, false, T2, T2, T0);
        }
        code.LogicReg(Assembler::Logic::Orr, false, T4, T4, T2);
    }
    if (carry_needed) {
        if (known_carry == 1) {
            code.LogicImm(Assembler::Logic::Orr, T4, T4, *Assembler::BitImm(0x20000000));
        } else if (known_carry < 0) {
            code.Bfi(false, T4, T3, 29, 1);
        }
    }
    code.MsrNzcv(T4);
}

/// Whether an instruction that sets N and Z and leaves what else is needed as it is can be made
/// with one of the host that overwrites C and V
bool Translator::LeavesFlagsAside(const Inst& inst, u8 live_after) const {
    if (!config.lazy_flags || (inst.flags_set & live_after & FlagC) != 0) {
        return false;
    }
    // (On the way round a conditional run they stay where they are)
    return !in_conditional_run || flags_aside;
}

void Translator::EmitDataProcessing(const Inst& inst, u8 live_after) {
    using Logic = Assembler::Logic;
    const bool compares = IsCompare(inst);
    const u8 needed = inst.sets_flags ? static_cast<u8>(inst.flags_set & live_after) : 0;
    if (compares && needed == 0) {
        return;
    }
    const int rd = compares ? ZR : inst.rd == 15 ? HOST_TARGET : G(inst.rd);

    s32 displacement;
    if (const int source = TagSource(inst, displacement); source >= 0) {
        const s32 from = tags.displacement[static_cast<size_t>(source)];
        if (from != Untagged && from + displacement <= MostDisplacement) {
            // An address stays one
            const int rs = G(static_cast<u8>(source));
            if (displacement == 0) {
                if (rd != rs) {
                    code.MovX(rd, rs);
                }
            } else {
                code.AddSubImm(true, inst.sub == SUB, false, rd, rs, static_cast<u32>(displacement));
            }
            sp_written_as_word = false;
            return;
        }
    }

    const bool s = needed != 0;
    switch (inst.sub) {
    case ADD:
    case SUB:
    case CMP:
    case CMN: {
        if (s) {
            FlagsRedefined();
        }
        const bool sub = inst.sub == SUB || inst.sub == CMP;
        if (inst.rn == 15 && inst.has_imm && !s) {
            code.MovImm(rd, sub ? inst.pc + 8 - inst.imm : inst.pc + 8 + inst.imm);
            return;
        }
        const int rn = RegisterOf(inst, inst.rn, T1);
        const Operand operand = GetOperand(inst, true, false, T0);
        EmitAdd(sub, s, rd, rn, operand, T0);
        if (s) {
            fp_flags_in_host = false;
        }
        return;
    }
    case RSB: {
        if (s) {
            FlagsRedefined();
        }
        const int rn = RegisterOf(inst, inst.rn, T1);
        Operand operand = GetOperand(inst, false, false, T0);
        int rm = operand.reg;
        if (operand.is_imm) {
            rm = ZR;
            if (operand.imm != 0) {
                code.MovImm(T0, operand.imm);
                rm = T0;
            }
        }
        code.AddSubReg(false, true, s, rd, rm, rn);
        if (s) {
            fp_flags_in_host = false;
        }
        return;
    }
    case ADC:
    case SBC:
    case RSC: {
        if (s) {
            FlagsRedefined();
        }
        const int rn = RegisterOf(inst, inst.rn, T1);
        Operand operand = GetOperand(inst, false, false, T0);
        int rm = operand.reg;
        if (operand.is_imm) {
            rm = ZR;
            if (operand.imm != 0) {
                code.MovImm(T0, operand.imm);
                rm = T0;
            }
        }
        if (inst.sub == RSC) {
            code.AdcSbc(true, s, rd, rm, rn);
        } else {
            code.AdcSbc(inst.sub == SBC, s, rd, rn, rm);
        }
        if (s) {
            fp_flags_in_host = false;
        }
        return;
    }
    default:
        break;
    }

    // Logic
    Logic op = Logic::Orr;
    bool invert = false;
    bool one_operand = false;
    switch (inst.sub) {
    case AND:
    case TST:
        op = Logic::And;
        break;
    case EOR:
    case TEQ:
        op = Logic::Eor;
        break;
    case ORR:
        break;
    case MOV:
        one_operand = true;
        break;
    case BIC:
        op = Logic::And;
        invert = true;
        break;
    case MVN:
        one_operand = true;
        invert = true;
        break;
    default:
        UNREACHABLE();
    }
    const int result_to = compares ? T0 : rd;
    const auto emit_result = [&]() -> int {
        const int rn = one_operand ? ZR : RegisterOf(inst, inst.rn, T1);
        const Operand operand = GetOperand(inst, true, true, T0);
        EmitLogic(op, invert, result_to, rn, operand, T0);
        return result_to;
    };

    if (!s) {
        emit_result();
        return;
    }

    const u8 preserved = static_cast<u8>(live_after & ~inst.flags_set);
    const bool carry_needed = (needed & FlagC) != 0;
    const bool carry_aside = carry_needed && !CarryComesOut(inst, live_after);
    if (carry_aside ? !config.lazy_flags || in_conditional_run : preserved != 0 && !LeavesFlagsAside(inst, live_after)) {
        EmitLogicFlags(inst, live_after, emit_result);
        return;
    }
    if (carry_aside) {
        PutCarryAside(inst, preserved);
    } else if (preserved != 0) {
        PutFlagsAside();
    } else {
        FlagsRedefined();
    }
    const bool plain_shift = !inst.has_imm && !inst.shift_by_register && inst.rm != 15 && (inst.shift == Shift::LSL || ((inst.shift == Shift::LSR || inst.shift == Shift::ASR) && inst.shift_amount < 32));
    if (carry_needed && !carry_aside && IsMoveShiftedLeft(inst)) {
        // The last bit shifted out is the carry of the addition
        int rm = G(inst.rm);
        if (inst.shift_amount > 1) {
            code.ShiftImm(T0, rm, HLSL, inst.shift_amount - 1u);
            rm = T0;
        }
        code.AddSubReg(false, false, true, rd, rm, rm);
        fp_flags_in_host = false;
        return;
    }

    // N and Z, and nobody looks at the other two
    fp_flags_in_host = false;
    if (op == Logic::And) {
        const int rn = RegisterOf(inst, inst.rn, T1);
        const Operand operand = GetOperand(inst, true, true, T0);
        EmitLogic(Logic::Ands, invert, rd, rn, operand, T0);
        return;
    }
    if (inst.sub == MOV && plain_shift) {
        if (inst.shift_amount == 0) {
            code.LogicReg(Logic::Ands, false, rd, G(inst.rm), G(inst.rm));
        } else {
            code.AddSubReg(false, false, true, rd, ZR, G(inst.rm), HostShiftOf(inst.shift), inst.shift_amount);
        }
        return;
    }
    const int result = emit_result();
    code.LogicReg(Logic::Ands, false, ZR, result, result);
}

void Translator::EmitMultiply(const Inst& inst, u8 live_after) {
    switch (inst.op) {
    case Op::Mul:
    case Op::Mla: {
        const auto emit_result = [&]() -> int {
            code.Madd(G(inst.rd), G(inst.rm), G(inst.rs), inst.op == Op::Mla ? G(inst.rn) : ZR);
            return G(inst.rd);
        };
        const u8 needed = inst.sets_flags ? static_cast<u8>(inst.flags_set & live_after) : 0;
        if (needed == 0) {
            emit_result();
        } else if ((live_after & ~inst.flags_set) != 0 && !LeavesFlagsAside(inst, live_after)) {
            EmitLogicFlags(inst, live_after, emit_result);
        } else {
            if ((live_after & ~inst.flags_set) != 0) {
                PutFlagsAside();
            } else {
                FlagsRedefined();
            }
            emit_result();
            code.LogicReg(Assembler::Logic::Ands, false, ZR, G(inst.rd), G(inst.rd));
            fp_flags_in_host = false;
        }
        return;
    }
    case Op::Umull:
    case Op::Smull:
    case Op::Umlal:
    case Op::Smlal: {
        // rd: the upper word, rn: the lower. All 64 bits go where the lower word is: what is
        // above a word in a register is of no meaning.
        int accumulator = ZR;
        if (inst.op == Op::Umlal || inst.op == Op::Smlal) {
            code.Mov(T0, G(inst.rn));
            code.Bfi(true, T0, G(inst.rd), 32, 32);
            accumulator = T0;
        }
        if (inst.op == Op::Umull || inst.op == Op::Umlal) {
            code.Umaddl(G(inst.rn), G(inst.rm), G(inst.rs), accumulator);
        } else {
            code.Smaddl(G(inst.rn), G(inst.rm), G(inst.rs), accumulator);
        }
        code.LsrX(G(inst.rd), G(inst.rn), 32);
        return;
    }
    case Op::Smulxy:
        code.Sbfx(T0, G(inst.rn), (inst.sub & 1) ? 16 : 0, 16);
        code.Sbfx(T1, G(inst.rm), (inst.sub & 2) ? 16 : 0, 16);
        code.Madd(G(inst.rd), T0, T1, ZR);
        return;
    case Op::Smulwy:
        code.Sbfx(T1, G(inst.rm), (inst.sub & 2) ? 16 : 0, 16);
        code.Smaddl(T0, G(inst.rn), T1, ZR);
        code.AsrX(G(inst.rd), T0, 16);
        return;
    case Op::Smmul:
        code.Smaddl(T0, G(inst.rn), G(inst.rm), ZR);
        if (inst.sub & 1) {
            code.MovImm(T1, 0x80000000);
            code.AddSubReg(true, false, false, T0, T0, T1);
        }
        code.LsrX(G(inst.rd), T0, 32);
        return;
    default:
        UNREACHABLE();
    }
}

void Translator::EmitMedia(const Inst& inst) {
    const int rd = G(inst.rd), rm = G(inst.rm);
    switch (inst.op) {
    case Op::Extend: {
        const bool half = inst.sub & 1, is_unsigned = inst.sub & 2;
        const u32 width = half ? 16 : 8;
        const u32 rotation = inst.shift_amount;
        if (inst.rn != 15 && rotation == 0) {
            code.AddSubExt(false, false, rd, G(inst.rn), rm, (is_unsigned ? 0 : 4) + (half ? 1 : 0));
            return;
        }
        const int to = inst.rn == 15 ? rd : T0;
        int from = rm;
        u32 lsb = rotation;
        if (lsb + width > 32) {
            code.ShiftImm(T0, rm, HROR, rotation);
            from = T0;
            lsb = 0;
        }
        if (is_unsigned) {
            code.Ubfx(to, from, lsb, width);
        } else {
            code.Sbfx(to, from, lsb, width);
        }
        if (inst.rn != 15) {
            code.AddSubReg(false, false, false, rd, G(inst.rn), T0);
        }
        return;
    }
    case Op::Clz:
        code.Clz(rd, rm);
        return;
    case Op::Rev:
        code.Rev(rd, rm);
        return;
    case Op::Rev16:
        code.Rev16(rd, rm);
        return;
    case Op::Revsh:
        code.Rev16(rd, rm);
        code.Sbfx(rd, rd, 0, 16);
        return;
    case Op::Pkhbt:
        // The lower half of rn, the upper half of rm shifted
        if (inst.shift_amount != 0) {
            code.ShiftImm(T0, rm, HLSL, inst.shift_amount);
        } else {
            code.Mov(T0, rm);
        }
        code.Bfxil(T0, G(inst.rn), 0, 16);
        code.Mov(rd, T0);
        return;
    case Op::Pkhtb: {
        // The upper half of rn, the lower half of rm shifted
        int from = rm;
        if (inst.shift_amount != 0) {
            code.ShiftImm(T0, rm, HASR, std::min<u32>(inst.shift_amount, 31));
            from = T0;
        }
        code.Mov(T1, G(inst.rn));
        code.Bfxil(T1, from, 0, 16);
        code.Mov(rd, T1);
        return;
    }
    case Op::MrcWord:
        code.LdrX(T0, HOST_STATE, static_cast<u32>(config.state_thread_words_offset + inst.sub * sizeof(u64)));
        code.LdrW(rd, T0, 0);
        return;
    default:
        UNREACHABLE();
    }
}

// Emission: memory
// ------------------------------------------------------------------------------------------

/// An access at a distance from a register that holds a host address
void Translator::EmitAccess(bool load, int size, bool sign, bool fp, int rt, int rn, s32 offset) {
    const s32 bytes = 1 << size;
    if (offset >= 0 && offset % bytes == 0 && offset / bytes < 4096) {
        EmitCheck(load, rn, offset);
        code.MemUnsigned(load, size, sign, fp, rt, rn, static_cast<u32>(offset / bytes));
    } else if (offset >= -256 && offset <= 255) {
        EmitCheck(load, rn, offset);
        code.MemUnscaled(load, size, sign, fp, rt, rn, offset);
    } else {
        code.AddSubImm(true, offset < 0, false, T1, rn, static_cast<u32>(offset < 0 ? -offset : offset));
        EmitCheck(load, T1, 0);
        code.MemUnsigned(load, size, sign, fp, rt, T1, 0);
    }
}

/// An access at a guest address, or at a distance from it that is in the base
void Translator::EmitAccessIndexed(bool load, int size, bool sign, bool fp, int rt, int rm, int base) {
    s32 distance = 0;
    if (check_access && base != HOST_FASTMEM) {
        distance = std::find_if(DIRECT_BASES.begin(), DIRECT_BASES.end(), [&](const DirectBase& fixed) { return fixed.host == base; })->distance;
    }
    EmitCheck(load, rm, distance);
    code.MemRegister(load, size, sign, fp, rt, base, rm, HUXTW, false);
}

void Translator::EmitPairAccess(bool load, bool fp, int rt, int rt2, int rn, s32 offset) {
    if (offset % 4 == 0 && offset >= -256 && offset <= 252) {
        EmitCheck(load, rn, offset);
        code.Pair(load, fp, rt, rt2, rn, offset, Indexing::Offset);
    } else {
        code.AddSubImm(true, offset < 0, false, T1, rn, static_cast<u32>(offset < 0 ? -offset : offset));
        EmitCheck(load, T1, 0);
        code.Pair(load, fp, rt, rt2, T1, 0, Indexing::Offset);
    }
}

void Translator::EmitCheck(bool load, int base, s32 offset, int index, int shift) {
    if (!check_access) {
        return;
    }
    check_access = false;

    // (T3 is where the access goes on by if it faults all the same: not before)
    int page = T3;
    const int table = base != T0 && index != T0 ? T0 : T1;
    if (index >= 0) {
        ASSERT(offset == 0);
        code.AddSubReg(false, false, false, T3, base, index, HLSL, shift);
    } else if (offset != 0) {
        const u32 distance = static_cast<u32>(offset < 0 ? -offset : offset);
        ASSERT(Assembler::IsAddSubImm(distance));
        code.AddSubImm(false, offset < 0, false, T3, base, distance);
    } else {
        page = base;
    }
    code.ShiftImm(T3, page, HLSR, 12);
    code.LdrX(table, HOST_SP, static_cast<u32>(config.stack_page_access_offset));
    code.MemRegister(true, 0, false, false, T3, table, T3, HUXTW, false);
    AccessStub stub{code.NewLabel(), code.NewLabel()};
    // (Bit 0: may be read, bit 1: may be written)
    if (load) {
        code.Cbz(false, T3, stub.label);
    } else {
        code.Tbz(false, T3, 1, stub.label);
    }
    code.Bind(stub.access);
    access_stubs.push_back(stub);
}

void Translator::EmitLoadStore(const Inst& inst) {
    const bool load = inst.op == Op::Load;
    const int size = inst.size;
    const bool sign = inst.sign_extend;
    const int rt = inst.rd == 15 ? HOST_TARGET : G(inst.rd);

    if (inst.rn == 15) {
        const u32 pc = inst.pc + 8;
        if (inst.has_imm) {
            const u32 address = inst.add ? pc + inst.imm : pc - inst.imm;
            const bool makes_address = TagInfoOf(inst).makes_address;
            if (makes_address || LoadsConstant(inst)) {
                const u32 value = config.callbacks->MemoryRead32(address);
                if (makes_address) {
                    code.LdrLiteralAddress(rt, value);
                } else {
                    EmitConstant(rt, value);
                }
                NoteReadOnlyWord(address);
                return;
            }
            code.MovImm(T0, address);
        } else if (config.literal_addresses && IsIndexOfElements(inst)) {
            code.LdrLiteralAddress(T1, pc);
            EmitCheck(load, T1, 0, G(inst.rm), inst.shift_amount);
            code.MemRegister(load, size, sign, false, rt, T1, G(inst.rm), HSXTW, inst.shift_amount != 0);
            return;
        } else {
            const Operand operand = GetOperand(inst, true, false, T0);
            code.MovImm(T1, pc);
            EmitAdd(!inst.add, false, T0, T1, operand, T0);
        }
        EmitAccessIndexed(load, size, sign, false, rt, T0, HOST_FASTMEM);
        return;
    }

    const int rn = G(inst.rn);
    if (inst.has_imm) {
        const s32 offset = inst.add ? static_cast<s32>(inst.imm) : -static_cast<s32>(inst.imm);
        if (inst.imm == 0) {
            if (IsTagged(inst.rn)) {
                EmitAccess(load, size, sign, false, rt, rn, 0);
            } else {
                EmitAccessIndexed(load, size, sign, false, rt, rn, HOST_FASTMEM);
            }
            if (inst.writeback && inst.rn == 13) {
                sp_written_as_word = load && inst.rd == 13;
            }
            return;
        }
        if (const int base = FixedBase(inst); base >= 0 && !IsTagged(inst.rn)) {
            EmitAccessIndexed(load, size, sign, false, rt, rn, base);
            return;
        }
        EnsureTagged(inst.rn);
        if (!inst.writeback) {
            EmitAccess(load, size, sign, false, rt, rn, offset);
            return;
        }
        sp_written_as_word = load && inst.rd == 13;
        if (offset >= -256 && offset <= 255) {
            EmitCheck(load, rn, inst.pre ? offset : 0);
            code.MemIndexed(load, size, sign, false, rt, rn, offset, inst.pre);
        } else if (inst.pre) {
            code.AddSubImm(true, offset < 0, false, rn, rn, inst.imm);
            EmitAccess(load, size, sign, false, rt, rn, 0);
        } else {
            EmitAccess(load, size, sign, false, rt, rn, 0);
            code.AddSubImm(true, offset < 0, false, rn, rn, inst.imm);
        }
        return;
    }

    // By a register
    if (inst.writeback) {
        Operand operand = GetOperand(inst, true, false, T0);
        if (inst.pre) {
            EmitAdd(!inst.add, false, rn, rn, operand, T0);
            EmitAccessIndexed(load, size, sign, false, rt, rn, HOST_FASTMEM);
        } else {
            // (The base first: what is loaded may be the register it is moved by)
            code.Mov(T2, rn);
            EmitAdd(!inst.add, false, rn, rn, operand, T0);
            EmitAccessIndexed(load, size, sign, false, rt, T2, HOST_FASTMEM);
        }
        return;
    }
    if (AccessTagsBase(inst)) {
        EnsureTagged(inst.rn);
        EmitCheck(load, rn, 0, G(inst.rm), inst.shift_amount);
        code.MemRegister(load, size, sign, false, rt, rn, G(inst.rm), HSXTW, inst.shift_amount != 0);
        return;
    }
    const Operand operand = GetOperand(inst, true, false, T0);
    EmitAdd(!inst.add, false, T0, rn, operand, T1);
    EmitAccessIndexed(load, size, sign, false, rt, T0, HOST_FASTMEM);
}

void Translator::EmitDual(const Inst& inst) {
    const bool load = inst.op == Op::LoadDual;
    const int rt = G(inst.rd), rt2 = G(static_cast<u8>(inst.rd + 1));
    const s32 offset = inst.add ? static_cast<s32>(inst.imm) : -static_cast<s32>(inst.imm);

    if (inst.has_imm && inst.rn != 15) {
        const int rn = G(inst.rn);
        EnsureTagged(inst.rn);
        if (!inst.writeback) {
            EmitPairAccess(load, false, rt, rt2, rn, offset);
            return;
        }
        sp_written_as_word = load && inst.rd == 12;
        if (offset % 4 == 0 && offset >= -256 && offset <= 252) {
            EmitCheck(load, rn, inst.pre ? offset : 0);
            code.Pair(load, false, rt, rt2, rn, offset, inst.pre ? Indexing::Pre : Indexing::Post);
        } else if (inst.pre) {
            code.AddSubImm(true, offset < 0, false, rn, rn, inst.imm);
            EmitCheck(load, rn, 0);
            code.Pair(load, false, rt, rt2, rn, 0, Indexing::Offset);
        } else {
            EmitCheck(load, rn, 0);
            code.Pair(load, false, rt, rt2, rn, 0, Indexing::Offset);
            code.AddSubImm(true, offset < 0, false, rn, rn, inst.imm);
        }
        return;
    }

    // The guest address into T4
    if (inst.rn == 15) {
        code.MovImm(T4, inst.pc + 8 + static_cast<u32>(offset));
    } else {
        const int rn = G(inst.rn);
        Operand operand;
        if (inst.has_imm) {
            operand.is_imm = true;
            operand.imm = inst.imm;
        } else {
            operand.reg = G(inst.rm);
        }
        if (inst.pre) {
            EmitAdd(!inst.add, false, T4, rn, operand, T1);
            if (inst.writeback) {
                code.Mov(rn, T4);
            }
        } else {
            code.Mov(T4, rn);
            EmitAdd(!inst.add, false, rn, rn, operand, T1);
        }
    }
    code.AddSubExt(true, false, T4, HOST_FASTMEM, T4, HUXTW);
    EmitCheck(load, T4, 0);
    code.Pair(load, false, rt, rt2, T4, 0, Indexing::Offset);
}

void Translator::EmitMultiTransfer(const Inst& inst) {
    const bool load = inst.op == Op::LoadMulti;
    const int count = std::popcount(inst.list);
    const int rn = G(inst.rn);
    const s32 moved = inst.add ? count * 4 : -count * 4;
    const s32 start = inst.add ? (inst.pre ? 4 : 0) : (inst.pre ? -count * 4 : -count * 4 + 4);

    std::array<int, 16> regs{};
    int n = 0;
    int base_place = -1;
    for (u8 reg = 0; reg < 16; reg++) {
        if (inst.list & (1u << reg)) {
            if (reg == inst.rn) {
                base_place = n;
            }
            regs[static_cast<size_t>(n++)] = reg == 15 ? HOST_TARGET : G(reg);
        }
    }

    EnsureTagged(inst.rn);
    const bool stack_pointer_loaded = load && (inst.list & (1u << 13)) != 0;
    if (inst.writeback) {
        sp_written_as_word = stack_pointer_loaded;
    }

    int base = rn;
    if (load && base_place >= 0 && n > 2) {
        // It is overwritten on the way
        code.MovX(T4, rn);
        base = T4;
    }

    s32 at = start;
    int i = 0;
    bool base_moved = false;
    if (inst.writeback && (at == 0 || at == moved)) {
        // The base is moved by the first access: it is at the base as it was, or as it will be
        const bool pre = at == moved;
        EmitCheck(load, base, pre ? moved : 0);
        if (n >= 2) {
            code.Pair(load, false, regs[0], regs[1], base, moved, pre ? Indexing::Pre : Indexing::Post);
            i = 2;
        } else {
            code.MemIndexed(load, 2, false, false, regs[0], base, moved, pre);
            i = 1;
        }
        base_moved = true;
    }
    const s32 base_is_at = base_moved ? moved : 0;
    for (; i < n;) {
        const s32 offset = start + i * 4 - base_is_at;
        if (i + 1 < n) {
            EmitPairAccess(load, false, regs[static_cast<size_t>(i)], regs[static_cast<size_t>(i + 1)], base, offset);
            i += 2;
        } else {
            EmitAccess(load, 2, false, false, regs[static_cast<size_t>(i)], base, offset);
            i += 1;
        }
    }
    if (inst.writeback && !base_moved) {
        code.AddSubImm(true, moved < 0, false, rn, rn, static_cast<u32>(moved < 0 ? -moved : moved));
    }
}

void Translator::EmitFpTransfer(const Inst& inst) {
    const bool load = inst.op == Op::VLoad || inst.op == Op::VLoadMulti;
    const bool multi = inst.op == Op::VLoadMulti || inst.op == Op::VStoreMulti;
    const int count = inst.count;

    if (inst.rn == 15) {
        const u32 address = inst.add ? inst.pc + 8 + inst.imm : inst.pc + 8 - inst.imm;
        const bool constant = load && config.fold_read_only_loads && (address & 3) == 0 && config.callbacks->IsReadOnlyMemory(address) && (count == 1 || config.callbacks->IsReadOnlyMemory(address + 4));
        for (int i = 0; i < count; i++) {
            const u8 s = static_cast<u8>(inst.vd + i);
            const u32 at = address + static_cast<u32>(i) * 4;
            const int rt = load ? DestinationS(s, 0) : ReadS(s, 0);
            if (constant) {
                const u32 value = config.callbacks->MemoryRead32(at);
                NoteReadOnlyWord(at);
                if (value == 0) {
                    code.FmovFromW(rt, ZR);
                } else {
                    code.LdrLiteralS(rt, value);
                }
            } else {
                code.MovImm(T0, at);
                EmitAccessIndexed(load, 2, false, true, rt, T0, HOST_FASTMEM);
            }
            if (load) {
                FinishS(s, rt);
            }
        }
        return;
    }

    const int rn = G(inst.rn);
    const s32 size = count * 4;
    const s32 start = multi ? (inst.add ? 0 : -static_cast<s32>(inst.imm)) : (inst.add ? static_cast<s32>(inst.imm) : -static_cast<s32>(inst.imm));
    const s32 moved = inst.add ? size : -size;

    if (count == 1 && !multi && FixedBase(inst) >= 0) {
        const int rt = load ? DestinationS(inst.vd, 0) : ReadS(inst.vd, 0);
        if (IsTagged(inst.rn)) {
            EmitAccess(load, 2, false, true, rt, rn, static_cast<s32>(inst.imm));
        } else {
            EmitAccessIndexed(load, 2, false, true, rt, rn, FixedBase(inst));
        }
        if (load) {
            FinishS(inst.vd, rt);
        }
        return;
    }

    EnsureTagged(inst.rn);
    if (inst.writeback) {
        sp_written_as_word = false;
    }
    bool base_moved = false;
    for (int i = 0; i < count;) {
        const u8 s = static_cast<u8>(inst.vd + i);
        const bool pair = i + 1 < count;
        const int rt = load ? DestinationS(s, 0) : ReadS(s, 0);
        const int rt2 = !pair ? 0 : load ? DestinationS(static_cast<u8>(s + 1), 1) : ReadS(static_cast<u8>(s + 1), 1);
        if (i == 0 && inst.writeback && (start == 0 || start == moved) && moved >= -256 && moved <= 252) {
            const bool pre = start == moved;
            EmitCheck(load, rn, pre ? moved : 0);
            if (pair) {
                code.Pair(load, true, rt, rt2, rn, moved, pre ? Indexing::Pre : Indexing::Post);
            } else {
                code.MemIndexed(load, 2, false, true, rt, rn, moved, pre);
            }
            base_moved = true;
        } else {
            const s32 offset = start + i * 4 - (base_moved ? moved : 0);
            if (pair) {
                EmitPairAccess(load, true, rt, rt2, rn, offset);
            } else {
                EmitAccess(load, 2, false, true, rt, rn, offset);
            }
        }
        if (load) {
            FinishS(s, rt);
            if (pair) {
                FinishS(static_cast<u8>(s + 1), rt2);
            }
        }
        i += pair ? 2 : 1;
    }
    if (inst.writeback && !base_moved) {
        code.AddSubImm(true, moved < 0, false, rn, rn, static_cast<u32>(size));
    }
}

// Emission: floating point
// ------------------------------------------------------------------------------------------

/// Of the vectors of the old kind: one element after the other, as the processor does them, in a
/// circle within the bank of registers the first one is in. A destination in the first bank makes
/// it one element, and an operand there is the same for all of them.
void Translator::EmitFpArithmetic(const Inst& inst) {
    if (vector_mode.length == 1) {
        EmitFpElement(inst);
        return;
    }
    const u32 unit = inst.is_double ? 2 : 1;
    const u32 bank = inst.is_double ? 4 : 8;
    const auto next = [&](u8 index) {
        const u32 number = index / unit;
        return static_cast<u8>((number - number % bank + (number % bank + vector_mode.stride) % bank) * unit);
    };
    const auto is_scalar = [&](u8 index) { return index / unit < bank; };

    Inst element = inst;
    const u32 count = is_scalar(inst.vd) ? 1 : vector_mode.length;
    for (u32 i = 0; i < count; i++) {
        EmitFpElement(element);
        element.vd = next(element.vd);
        element.vn = next(element.vn);
        if (!is_scalar(inst.vm)) {
            element.vm = next(element.vm);
        }
    }
}

void Translator::EmitFpElement(const Inst& inst) {
    const bool d = inst.is_double;
    const auto read = [&](u8 index, int temp) { return d ? ReadD(index, temp) : ReadS(index, temp); };
    const auto destination = [&](u8 index, int temp) { return d ? temp : DestinationS(index, temp); };
    const auto finish = [&](u8 index, int host) {
        if (d) {
            WriteD(index, host, 0);
        } else {
            FinishS(index, host);
        }
    };

    switch (inst.op) {
    case Op::VArith: {
        const int n = read(inst.vn, 0), m = read(inst.vm, 1);
        if (inst.sub <= 4) {
            const int rd = destination(inst.vd, 2);
            switch (inst.sub) {
            case 0:
                code.Fadd(d, rd, n, m);
                break;
            case 1:
                code.Fsub(d, rd, n, m);
                break;
            case 2:
                code.Fmul(d, rd, n, m);
                break;
            case 3:
                code.Fnmul(d, rd, n, m);
                break;
            default:
                code.Fdiv(d, rd, n, m);
                break;
            }
            finish(inst.vd, rd);
            return;
        }
        // With a product: rounded before it is added. (Where a NaN comes out as the default one
        // it makes no difference whether the product is negated or subtracted.)
        constexpr int product = 3;
        code.Fmul(d, product, n, m);
        const int before = read(inst.vd, 2);
        const int rd = destination(inst.vd, 2);
        switch (inst.sub) {
        case 5:
            code.Fadd(d, rd, before, product);
            break;
        case 6:
            if (default_nan) {
                code.Fsub(d, rd, before, product);
            } else {
                code.Fneg(d, product, product);
                code.Fadd(d, rd, before, product);
            }
            break;
        case 7:
            code.Fneg(d, 4, before);
            if (default_nan) {
                code.Fsub(d, rd, 4, product);
            } else {
                code.Fneg(d, product, product);
                code.Fadd(d, rd, 4, product);
            }
            break;
        default:
            if (default_nan) {
                code.Fsub(d, rd, product, before);
            } else {
                code.Fneg(d, 4, before);
                code.Fadd(d, rd, 4, product);
            }
            break;
        }
        finish(inst.vd, rd);
        return;
    }
    case Op::VUnary: {
        const int m = read(inst.vm, 0);
        const int rd = destination(inst.vd, 1);
        switch (inst.sub) {
        case 0:
            if (rd != m) {
                code.Fmov(d, rd, m);
            }
            break;
        case 1:
            code.Fabs(d, rd, m);
            break;
        case 2:
            code.Fneg(d, rd, m);
            break;
        default:
            code.Fsqrt(d, rd, m);
            break;
        }
        finish(inst.vd, rd);
        return;
    }
    default:
        UNREACHABLE();
    }
}

void Translator::EmitFpOperation(const Inst& inst, u8 live_after) {
    const bool d = inst.is_double;
    const auto read = [&](u8 index, int temp) { return d ? ReadD(index, temp) : ReadS(index, temp); };

    switch (inst.op) {
    case Op::VArith:
    case Op::VUnary:
        EmitFpArithmetic(inst);
        return;
    case Op::VCmp: {
        const int n = read(inst.vd, 0);
        const bool signals = inst.sub & 1;
        if (live_after != 0) {
            code.MrsNzcv(T2);
        }
        if (inst.sub & 2) {
            code.FcmpZero(d, signals, n);
        } else {
            code.Fcmp(d, signals, n, read(inst.vm, 1));
        }
        code.MrsNzcv(T0);
        code.StrW(T0, HOST_STATE, static_cast<u32>(config.state_fpsr_nzcv_offset));
        if (live_after != 0) {
            code.MsrNzcv(T2);
            fp_flags_in_host = false;
        } else {
            fp_flags_in_host = true;
        }
        return;
    }
    case Op::VmrsFpscr: {
        // The cumulative flags are in the host's register, and the mode is the one of this code
        const u32 mode = static_cast<u32>(location.UniqueHash() >> 32) & 0xFFFF0000;
        code.MrsFpsr(T0);
        code.LdrW(T1, HOST_STATE, static_cast<u32>(config.state_fpsr_nzcv_offset));
        code.LogicReg(Assembler::Logic::Orr, false, T0, T0, T1);
        code.MovImm(T1, mode);
        code.LogicReg(Assembler::Logic::Orr, false, G(inst.rd), T0, T1);
        return;
    }
    case Op::Vmrs:
        if ((live_after & inst.flags_set) == 0) {
            return;
        }
        if (!fp_flags_in_host) {
            code.LdrW(T0, HOST_STATE, static_cast<u32>(config.state_fpsr_nzcv_offset));
            code.MsrNzcv(T0);
        }
        FlagsRedefined();
        return;
    case Op::VCvtToInt: {
        const int rd = DestinationS(inst.vd, 1);
        if (d) {
            code.FcvtzDToW(inst.sub & 1, T0, ReadD(inst.vm, 0));
            code.FmovFromW(rd, T0);
        } else {
            code.FcvtzS(inst.sub & 1, rd, ReadS(inst.vm, 0));
        }
        FinishS(inst.vd, rd);
        return;
    }
    case Op::VCvtFromInt: {
        const int m = ReadS(inst.vm, 0);
        if (d) {
            code.FmovToW(T0, m);
            code.CvtfWToD(inst.sub & 1, 1, T0);
            WriteD(inst.vd, 1, 0);
        } else {
            const int rd = DestinationS(inst.vd, 1);
            code.CvtfS(inst.sub & 1, rd, m);
            FinishS(inst.vd, rd);
        }
        return;
    }
    case Op::VCvtPrecision:
        if (inst.sub == 0) {
            code.FcvtToDouble(1, ReadS(inst.vm, 0));
            WriteD(inst.vd, 1, 0);
        } else {
            const int rd = DestinationS(inst.vd, 1);
            code.FcvtToSingle(rd, ReadD(inst.vm, 0));
            FinishS(inst.vd, rd);
        }
        return;
    case Op::VMovToCore:
        if (const int host = FpRegister(inst.vn); host >= 0) {
            code.FmovToW(G(inst.rd), host);
        } else {
            code.LdrW(G(inst.rd), HOST_STATE, static_cast<u32>(config.state_ext_regs_offset) + inst.vn * 4u);
        }
        return;
    case Op::VMovFromCore:
        if (const int host = FpRegister(inst.vn); host >= 0) {
            code.FmovFromW(host, G(inst.rd));
        } else {
            code.StrW(G(inst.rd), HOST_STATE, static_cast<u32>(config.state_ext_regs_offset) + inst.vn * 4u);
        }
        return;
    case Op::VMovTwoToCore:
    case Op::VMovTwoFromCore:
        for (u8 i = 0; i < 2; i++) {
            const u8 core = i == 0 ? inst.rd : inst.rn;
            const u8 s = static_cast<u8>(inst.vm + i);
            const int host = FpRegister(s);
            const u32 offset = static_cast<u32>(config.state_ext_regs_offset) + s * 4u;
            if (inst.op == Op::VMovTwoToCore) {
                if (host >= 0) {
                    code.FmovToW(G(core), host);
                } else {
                    code.LdrW(G(core), HOST_STATE, offset);
                }
            } else {
                if (host >= 0) {
                    code.FmovFromW(host, G(core));
                } else {
                    code.StrW(G(core), HOST_STATE, offset);
                }
            }
        }
        return;
    default:
        UNREACHABLE();
    }
}

// Emission: blocks
// ------------------------------------------------------------------------------------------

/// The code of an instruction, its condition left aside
void Translator::EmitInstruction(const Inst& inst, u8 live_after) {
    const Tags before = tags;
    sp_written_as_word = (inst.WrittenRegisters() & RegBit(13)) != 0;
    check_access = config.is_checked(inst.pc);
    if (inst.op == Op::DataProc && (inst.sub == ADC || inst.sub == SBC || inst.sub == RSC || (!inst.has_imm && inst.shift == Shift::RRX))) {
        BringFlagsBack();
    } else if (inst.op == Op::Load || inst.op == Op::Store) {
        if (!inst.has_imm && inst.shift == Shift::RRX) {
            BringFlagsBack();
        }
    }

    switch (inst.op) {
    case Op::Nop:
        break;
    case Op::DataProc:
        EmitDataProcessing(inst, live_after);
        break;
    case Op::Mul:
    case Op::Mla:
    case Op::Umull:
    case Op::Umlal:
    case Op::Smull:
    case Op::Smlal:
    case Op::Smulxy:
    case Op::Smulwy:
    case Op::Smmul:
        EmitMultiply(inst, live_after);
        break;
    case Op::Extend:
    case Op::Clz:
    case Op::Rev:
    case Op::Rev16:
    case Op::Revsh:
    case Op::Pkhbt:
    case Op::Pkhtb:
    case Op::MrcWord:
        EmitMedia(inst);
        break;
    case Op::Load:
    case Op::Store:
        EmitLoadStore(inst);
        break;
    case Op::LoadDual:
    case Op::StoreDual:
        EmitDual(inst);
        break;
    case Op::LoadMulti:
    case Op::StoreMulti:
        EmitMultiTransfer(inst);
        break;
    case Op::VLoad:
    case Op::VStore:
    case Op::VLoadMulti:
    case Op::VStoreMulti:
        EmitFpTransfer(inst);
        break;
    case Op::VArith:
    case Op::VUnary:
    case Op::VCmp:
    case Op::VCvtToInt:
    case Op::VCvtFromInt:
    case Op::VCvtPrecision:
    case Op::VMovToCore:
    case Op::VMovFromCore:
    case Op::VMovTwoToCore:
    case Op::VMovTwoFromCore:
    case Op::Vmrs:
    case Op::VmrsFpscr:
        EmitFpOperation(inst, live_after);
        break;
    default:
        UNREACHABLE();
    }

    if (sp_written_as_word) {
        RetagStackPointer();
    }
    tags = before;
    Transfer(inst, tags, true);
}

/// Two accesses next to each other as one
void Translator::EmitPairOf(const Inst& a, const Inst& b) {
    const auto offset = [](const Inst& inst) { return inst.add ? static_cast<s32>(inst.imm) : -static_cast<s32>(inst.imm); };
    const bool fp = a.op == Op::VLoad || a.op == Op::VStore;
    const bool load = a.op == Op::Load || a.op == Op::VLoad;
    const Inst& low = offset(a) < offset(b) ? a : b;
    const Inst& high = offset(a) < offset(b) ? b : a;
    EnsureTagged(a.rn);
    const auto host = [&](const Inst& inst) { return fp ? FpRegister(inst.vd) : G(inst.rd); };
    code.Pair(load, fp, host(low), host(high), G(a.rn), offset(low), Indexing::Offset);
    Tags after = tags;
    Transfer(a, after, true);
    Transfer(b, after, true);
    if (load && !fp && (a.rd == 13 || b.rd == 13)) {
        RetagStackPointer();
    }
    tags = after;
}

/// A conditional move made without a branch
bool Translator::EmitAsSelect(const Inst& inst, u8) {
    if (inst.op != Op::DataProc || inst.sets_flags || inst.rd >= 13 || (inst.sub != MOV && inst.sub != MVN)) {
        return false;
    }
    const u8 cond = inst.cond, otherwise = inst.cond ^ 1;
    const int rd = G(inst.rd);
    if (inst.has_imm) {
        const u32 value = inst.sub == MVN ? ~inst.imm : inst.imm;
        if (value == 0) {
            code.Csel(rd, ZR, rd, cond);
        } else if (value == 1) {
            code.Csinc(rd, rd, ZR, otherwise);
        } else if (value == 0xFFFFFFFF) {
            code.Csinv(rd, rd, ZR, otherwise);
        } else if (Assembler::IsOneInstructionImm(value)) {
            code.MovImm(T0, value);
            code.Csel(rd, T0, rd, cond);
        } else {
            return false;
        }
        return true;
    }
    if (inst.shift_by_register || inst.shift != Shift::LSL || inst.shift_amount != 0 || inst.rm == 15) {
        return false;
    }
    if (inst.sub == MVN) {
        code.Csinv(rd, rd, G(inst.rm), otherwise);
        return true;
    }
    if (IsTagged(inst.rd) && IsTagged(inst.rm)) {
        // Both are addresses, and the result is one
        code.Emit(0x9A800000 | static_cast<u32>(rd) << 16 | static_cast<u32>(cond) << 12 | static_cast<u32>(G(inst.rm)) << 5 | static_cast<u32>(rd));
        return true;
    }
    code.Csel(rd, G(inst.rm), rd, cond);
    return true;
}

size_t Translator::EmitConditionalRun(size_t index, size_t end, const std::vector<u8>& live_after) {
    const u8 cond = insts[index].cond;
    const size_t first = live_after_base;
    size_t run_end = index + 1;
    while (run_end < end && insts[run_end].cond == cond && insts[run_end - 1].flags_set == 0) {
        run_end++;
    }

    Tags after = tags;
    for (size_t i = index; i < run_end; i++) {
        Transfer(insts[i], after, false);
    }
    if ((FlagsOfCondition(cond) & FlagsCV) != 0) {
        BringFlagsBack();
    }

    if (run_end == index + 1) {
        region.instruction_offsets.emplace_back(code.Offset(), insts[index].pc);
        if (EmitAsSelect(insts[index], live_after[index - first])) {
            tags = after;
            return run_end;
        }
    }

    // Within the run every instruction is carried out: what one sets is not needed before it
    std::vector<u8>& live_in_run = run_scratch;
    live_in_run.resize(run_end - index);
    u8 live = live_after[run_end - 1 - first];
    for (size_t i = run_end; i-- > index;) {
        live_in_run[i - index] = live;
        Inst plain = insts[i];
        plain.flags_used = static_cast<u8>(plain.op == Op::DataProc && (plain.sub == ADC || plain.sub == SBC || plain.sub == RSC || plain.shift == Shift::RRX) ? FlagC : 0);
        live = static_cast<u8>((live & ~plain.flags_set) | plain.flags_used);
    }

    // Where the run leaves the flags in another place than they are now, they are brought back
    // first: what comes after has to find them in one place
    if (flags_aside) {
        bool stays = true;
        for (size_t i = index; i < run_end; i++) {
            const u8 needed = static_cast<u8>(insts[i].flags_set & live_in_run[i - index]);
            stays &= needed == 0 || (insts[i].flags_set != FlagsAll && (needed & FlagC) == 0 && (live_in_run[i - index] & ~insts[i].flags_set) != 0);
            stays &= insts[i].op != Op::DataProc || (insts[i].sub != ADC && insts[i].sub != SBC && insts[i].sub != RSC && (insts[i].has_imm || insts[i].shift != Shift::RRX));
            stays &= (insts[i].op != Op::Load && insts[i].op != Op::Store) || insts[i].has_imm || insts[i].shift != Shift::RRX;
        }
        if (!stays) {
            BringFlagsBack();
        }
    }
    const bool aside = flags_aside;
    const bool valid = carry_valid;

    const Assembler::Label skip = code.NewLabel();
    code.BCond(cond ^ 1, skip);
    in_conditional_run = true;
    for (size_t i = index; i < run_end; i++) {
        region.instruction_offsets.emplace_back(code.Offset(), insts[i].pc);
        EmitInstruction(insts[i], live_in_run[i - index]);
    }
    in_conditional_run = false;
    flags_aside = aside;
    carry_valid &= valid;
    code.Bind(skip);
    // (What was found out on the way is so on one of the two ways only)
    fp_flags_in_host = false;
    tags = after;
    return run_end;
}

void Translator::EmitTerminator(Block& block, const Inst* terminator, const Inst* compare) {
    region.instruction_offsets.emplace_back(code.Offset(), insts[block.last - 1].pc | 1);
    for (u8 reg = 0; reg < 15; reg++) {
        if (block.tag_at_end & RegBit(reg)) {
            EnsureTagged(reg);
        }
    }
    // A loop's conditional branch back: the time is looked at once the branch has been taken
    // back (see the branch below), and the program is left at its target, as the recompiler does at
    // the end of a block. Each call of Run then makes a step at least, whatever time it is given.
    // What is paid there for the blocks after the loop is paid only after the look, on both ways:
    // paid before, it would be asked of every return as well, and a return with less time than
    // that (an event soon after) would leave at the same place again without a step on, every
    // time. (Looked at before the branch, with the program left at the branch or the comparison
    // before it, a call with no more time than this block costs did the same.)
    const bool pays_after_look = terminator && terminator->op == Op::B && terminator->IsConditional() &&
                                 terminator->target <= terminator->pc && config.count_cycles;
    EmitTicks(pays_after_look ? block.charge - static_cast<s32>(block.paid_after) : block.charge);

    const size_t index = static_cast<size_t>(&block - blocks.data());
    const auto go_on = [&] {
        // With the next block behind this one
        if (const u32* const next = block_at.Find(block.end_pc)) {
            if (*next != index + 1) {
                code.B(blocks[*next].label);
            }
        } else {
            Successor outside;
            outside.pc = block.end_pc;
            if (NeedsCarryAt(outside)) {
                BringFlagsBack();
            }
            EmitTicks(-static_cast<s32>(block.paid_after));
            EmitLinkedJump(block.end_pc);
        }
    };
    // Where C and V have to be what the program has in them on the way to a block that looks at
    // them, or to a condition that does, they are brought back here for all the ways
    if (flags_aside) {
        bool back = terminator && (FlagsOfCondition(terminator->cond) & FlagsCV) != 0 && !IsBranchOnOneOfCV(*terminator);
        for (const Successor& successor : block.successors) {
            if (successor.block >= 0) {
                back |= NeedsCarryAt(successor) && !blocks[static_cast<size_t>(successor.block)].flags_aside_in;
            }
        }
        if (back) {
            BringFlagsBack();
        }
    }
    for (const Successor& successor : block.successors) {
        ASSERT(successor.block < 0 || !blocks[static_cast<size_t>(successor.block)].flags_aside_in || carry_valid);
    }
    if (!terminator) {
        go_on();
        return;
    }

    const Inst& inst = *terminator;
    region.instruction_offsets.emplace_back(code.Offset(), inst.pc);

    if (inst.op == Op::B) {
        const Successor& taken = block.successors.front();
        const bool backward = inst.target <= inst.pc;
        if (!inst.IsConditional()) {
            if (backward && config.count_cycles) {
                code.Tbz(true, HOST_TICKS, 63, ExitStub(inst.target, flags_aside, block.paid_after));
            }
            if (taken.block >= 0 && static_cast<size_t>(taken.block) == index + 1) {
                return;
            }
            if (taken.block < 0 && NeedsCarryAt(taken)) {
                BringFlagsBack();
            }
            EmitJump(taken);
            return;
        }
        // The program's branch, to where it goes if taken (turned round: if not taken)
        const auto branch = [&](bool turned, Assembler::Label to) {
            if (compare) {
                const int rn = G(compare->rn);
                if (compare->sub == CMP) {
                    switch (inst.cond) {
                    case 0:
                    case 1:
                        code.Cbz((inst.cond == 1) != turned, rn, to);
                        break;
                    case 4:
                    case 11:
                        code.Tbz(!turned, rn, 31, to);
                        break;
                    default:
                        code.Tbz(turned, rn, 31, to);
                        break;
                    }
                } else {
                    code.Tbz((inst.cond == 1) != turned, rn, static_cast<u32>(std::countr_zero(compare->imm)), to);
                }
            } else if (flags_aside && IsBranchOnOneOfCV(inst)) {
                code.Tbz(((inst.cond & 1) == 0) != turned, HOST_CARRY, inst.cond <= 3 ? 29 : 28, to);
            } else {
                code.BCond(turned ? inst.cond ^ 1 : inst.cond, to);
            }
        };
        // (pays_after_look: what is paid for the blocks after the loop is not paid yet)
        if (backward && config.count_cycles && LeavesLoop(index, taken.block)) {
            // Seldom taken back (it leaves a loop this block is in): the time is looked at out of
            // the way, then the prepayment is made and the program goes on at the target (in the
            // region or outside, where nothing of it is owed). What mostly runs falls through.
            const Assembler::Label to = code.NewLabel();
            FarJump jump{inst.target, flags_aside && NeedsCarryAt(taken) && taken.block < 0, 0, to};
            jump.look = true;
            jump.exit_flags_aside = flags_aside;
            if (taken.block >= 0) {
                jump.inside = true;
                jump.pay = block.paid_after;
                jump.block_label = blocks[static_cast<size_t>(taken.block)].label;
            }
            far_jumps.push_back(jump);
            branch(false, to);
            EmitTicks(static_cast<s32>(block.paid_after));
            go_on();
            return;
        }
        if (backward && config.count_cycles) {
            // Taken back: the time is looked at, then the prepayment is made and the loop goes on
            // (or the program goes on outside, where nothing of it is owed). All of that is here,
            // behind the branch turned round, so that a turn of the loop takes one branch: out of
            // the way it took two, the second from code that lies apart from the loop's.
            const Assembler::Label not_taken = code.NewLabel();
            branch(true, not_taken);
            const Assembler::Label out = ExitStub(inst.target, flags_aside, 0);
            if (taken.block >= 0) {
                const Assembler::Label head = blocks[static_cast<size_t>(taken.block)].label;
                // (As far as the shortest branch reaches, with room to spare)
                constexpr u32 NEAR = 24 * 1024;
                if (block.paid_after == 0 && code.IsBound(head) && code.Offset() - code.OffsetOf(head) < NEAR) {
                    code.Tbz(false, HOST_TICKS, 63, head);
                    code.B(out);
                } else {
                    code.Tbz(true, HOST_TICKS, 63, out);
                    EmitTicks(static_cast<s32>(block.paid_after));
                    code.B(head);
                }
            } else {
                code.Tbz(true, HOST_TICKS, 63, out);
                if (flags_aside && NeedsCarryAt(taken)) {
                    EmitFlagsBack();
                }
                EmitLinkedJump(inst.target);
            }
            code.Bind(not_taken);
            // Not taken: out of the loop, into what was paid ahead for
            EmitTicks(static_cast<s32>(block.paid_after));
            go_on();
            return;
        }
        Assembler::Label to;
        if (taken.block >= 0) {
            to = blocks[static_cast<size_t>(taken.block)].label;
        } else {
            to = code.NewLabel();
            far_jumps.push_back({inst.target, flags_aside && NeedsCarryAt(taken), block.paid_after, to});
        }
        branch(false, to);
        go_on();
        return;
    }

    const Assembler::Label next = code.NewLabel();
    const Tags before = tags;
    if (inst.IsConditional()) {
        code.BCond(inst.cond ^ 1, next);
        EmitTicks(-static_cast<s32>(block.paid_after));
    }
    const bool aside = flags_aside;
    if (NeedsCarryAt(block.successors.front())) {
        BringFlagsBack();
    }
    switch (inst.op) {
    case Op::VmsrFpscr:
        EmitVmsr(inst);
        mode_stubs.back().ticks_back = block.paid_after;
        go_on();
        return;
    case Op::Bl:
        EmitReturnAddress(inst.pc + 4);
        if (inst.target <= inst.pc && config.count_cycles && !(config.unlooked_returns && !block_at.Find(inst.target))) {
            code.Tbz(true, HOST_TICKS, 63, ExitStub(inst.target));
        }
        EmitLinkedJump(inst.target, true);
        break;
    case Op::Bx:
        EmitIndirect(G(inst.rm), IsReturn(inst) ? Jump::Return : Jump::Plain);
        break;
    case Op::BlxReg: {
        int target = G(inst.rm);
        if (inst.rm == 14) {
            code.Mov(HOST_TARGET, target);
            target = HOST_TARGET;
        }
        EmitReturnAddress(inst.pc + 4);
        EmitIndirect(target, Jump::Call);
        break;
    }
    case Op::DataProc:
    case Op::Load:
    case Op::LoadMulti:
        if (inst.op == Op::DataProc && inst.sub == MOV && !inst.has_imm && inst.shift == Shift::LSL && inst.shift_amount == 0 && inst.rm != 15) {
            EmitIndirect(G(inst.rm), IsReturn(inst) ? Jump::Return : Jump::Plain);
            break;
        }
        EmitInstruction(inst, FlagsAll);
        EmitIndirect(HOST_TARGET, IsReturn(inst) ? Jump::Return : Jump::Plain);
        break;
    default:
        UNREACHABLE();
    }
    if (inst.IsConditional()) {
        code.Bind(next);
        tags = before;
        flags_aside = aside;
        go_on();
    }
}

void Translator::EmitBlock(Block& block) {
    const size_t index = static_cast<size_t>(&block - blocks.data());
    block.entry_offset = -1;
    if (block.entered_from_outside && block.prepaid != 0 && (index == 0 || blocks[index - 1].end_pc != block.pc || !FallsThrough(blocks[index - 1]))) {
        ASSERT(block.in == NoTags() && !block.flags_aside_in);
        region.instruction_offsets.emplace_back(code.Offset(), block.pc);
        block.entry_offset = static_cast<s32>(code.Offset());
        EmitTicks(static_cast<s32>(block.prepaid));
    }
    code.Bind(block.label);
    tags = block.in;
    fp_flags_in_host = false;
    flags_aside = carry_valid = block.flags_aside_in;
    in_conditional_run = false;

    std::vector<u8>& live_after = live_after_scratch;
    FindLiveAfter(block, live_after);

    const Inst* terminator = insts[block.last - 1].IsBranch() ? &insts[block.last - 1] : nullptr;
    size_t end = terminator ? block.last - 1 : block.last;

    // A comparison with zero, or of one bit, that only the branch looks at
    const Inst* compare = nullptr;
    if (terminator && terminator->op == Op::B && terminator->IsConditional() && block.live_out == 0 && end > block.first) {
        const Inst& before = insts[end - 1];
        if (!before.IsConditional() && before.op == Op::DataProc && before.has_imm && before.rn != 15) {
            const u8 cond = terminator->cond;
            if (before.sub == CMP && before.imm == 0 && (cond <= 1 || cond == 4 || cond == 5 || cond == 10 || cond == 11)) {
                compare = &before;
            } else if (before.sub == TST && std::popcount(before.imm) == 1 && cond <= 1) {
                compare = &before;
            }
        }
        if (compare) {
            end--;
        }
    }
    const bool without_compare = compare != nullptr;

    live_after_base = block.first;
    for (size_t i = block.first; i < end;) {
        if (insts[i].IsConditional()) {
            i = EmitConditionalRun(i, end, live_after);
            continue;
        }
        region.instruction_offsets.emplace_back(code.Offset(), insts[i].pc);
        if (i + 1 < end && (paired[i] == 2 || (paired[i] == 1 && IsTagged(insts[i].rn)))) {
            EmitPairOf(insts[i], insts[i + 1]);
            region.instruction_offsets.emplace_back(code.Offset(), insts[i + 1].pc);
            i += 2;
            continue;
        }
        EmitInstruction(insts[i], live_after[i - block.first]);
        i++;
    }
    if (without_compare) {
        region.instruction_offsets.emplace_back(code.Offset(), compare->pc);
    }
    EmitTerminator(block, terminator, compare);
}

void Translator::Emit() {
    for (Block& block : blocks) {
        block.label = code.NewLabel();
    }
    for (Block& block : blocks) {
        EmitBlock(block);
    }

    region.instruction_offsets.emplace_back(code.Offset(), 2);
    if (config.cold_apart) {
        code.MakeIslands();
        code.cold_start = code.words.size();
    }
    for (size_t i = 0; i < far_jumps.size(); i++) {
        const FarJump jump = far_jumps[i];
        code.Bind(jump.label);
        if (jump.look) {
            code.Tbz(true, HOST_TICKS, 63, ExitStub(jump.pc, jump.exit_flags_aside, 0));
        }
        if (jump.inside) {
            EmitTicks(static_cast<s32>(jump.pay));
            code.B(jump.block_label);
            continue;
        }
        if (jump.flags_aside) {
            EmitFlagsBack();
        }
        EmitTicks(-static_cast<s32>(jump.ticks_back));
        EmitLinkedJump(jump.pc);
    }

    const u32 upper = static_cast<u32>(location.UniqueHash() >> 32);
    for (const IndirectStub& stub : indirect_stubs) {
        code.Bind(stub.miss);
        if (config.entry_table) {
            // The time is up
            if (stub.target != HOST_TARGET) {
                code.Mov(HOST_TARGET, stub.target);
            }
            EmitRelocation(LinkTarget::DirectExitToTarget);
            continue;
        }
        code.LogicImm(Assembler::Logic::And, T0, stub.target, *Assembler::BitImm(0xFFFFFFFC));
        code.StrW(T0, HOST_STATE, static_cast<u32>(config.state_pc_offset));
        EmitRelocation(LinkTarget::ReturnToDispatcher);
        code.Bind(stub.thumb);
        code.LogicImm(Assembler::Logic::And, T0, stub.target, *Assembler::BitImm(0xFFFFFFFE));
        code.MovImm(T1, upper | 1);
        code.StpW(T0, T1, HOST_STATE, static_cast<u32>(config.state_pc_offset));
        EmitRelocation(LinkTarget::ReturnToDispatcher);
    }

    for (const AccessStub& stub : access_stubs) {
        code.Bind(stub.label);
        code.Adr(T3, stub.access);
        EmitRelocation(LinkTarget::DirectSlowAccess);
    }

    // (The new mode is in T0)
    for (const ModeStub& stub : mode_stubs) {
        code.Bind(stub.label);
        EmitTicks(-static_cast<s32>(stub.ticks_back));
        code.MsrFpcr(T0);
        if (const u32 low = upper & 0xFFFF; low != 0) {
            code.MovImm(T1, low);
            code.LogicReg(Assembler::Logic::Orr, false, T0, T0, T1);
        }
        code.MovImm(T1, stub.pc + 4);
        code.StpW(T1, T0, HOST_STATE, static_cast<u32>(config.state_pc_offset));
        if (config.entry_table) {
            EmitRelocation(LinkTarget::RefreshEntryTable);
        }
        EmitRelocation(LinkTarget::ReturnToDispatcher);
    }

    // The entries
    const auto descriptor = [&](u32 pc) { return IR::LocationDescriptor{location.SetPC(pc).UniqueHash()}; };
    const auto entry_of = [&](const Block& block) -> s32 {
        if (block.entry_offset >= 0) {
            return block.entry_offset;
        }
        if (block.in == NoTags() && block.prepaid == 0 && !block.flags_aside_in) {
            return static_cast<s32>(code.OffsetOf(block.label));
        }
        bool any = false;
        const u32 thunk = code.Offset();
        if (block.prepaid != 0) {
            EmitTicks(static_cast<s32>(block.prepaid));
            any = true;
        }
        if (block.flags_aside_in) {
            code.MrsNzcv(HOST_CARRY);
            any = true;
        }
        for (u8 reg = 0; reg < 15; reg++) {
            if (reg != 13 && block.in.displacement[reg] != Untagged) {
                code.AddSubExt(true, false, G(reg), HOST_FASTMEM, G(reg), HUXTW);
                any = true;
            }
        }
        if (!any) {
            return static_cast<s32>(code.OffsetOf(block.label));
        }
        code.B(block.label);
        return static_cast<s32>(thunk);
    };
    const size_t entry_block = block_at[location.PC()];
    region.entries.emplace_back(descriptor(location.PC()), entry_of(blocks[entry_block]));
    for (size_t b = 0; b < blocks.size(); b++) {
        if (b != entry_block) {
            region.entries.emplace_back(descriptor(blocks[b].pc), entry_of(blocks[b]));
        }
    }

    // Where the program is left, and where a jump goes while there is no code at its target
    for (size_t i = 0; i < stubs.size(); i++) {
        code.Bind(stubs[i].label);
        EmitTicks(-static_cast<s32>(stubs[i].ticks_back));
        code.MovImm(T0, stubs[i].pc);
        EmitRelocation(stubs[i].flags_aside ? LinkTarget::DirectExitFlagsAside : LinkTarget::DirectExit);
    }
    for (const PendingLink& link : pending_links) {
        region.links.Add(descriptor(link.pc), BlockRelocation{static_cast<s32>(link.offset), link.is_call ? BlockRelocationType::CallElse : BlockRelocationType::BranchElse, static_cast<s32>(code.OffsetOf(ExitStub(link.pc)))});
    }
    region.links.Finish();
}

std::optional<Region> Translator::Translate(A32::LocationDescriptor entry) {
    if (entry.TFlag() || entry.SingleStepping() || (entry.EFlag() && !config.always_little_endian) || entry.IT().Value() != 0) {
        return std::nullopt;
    }
    if ((entry.PC() & 3) != 0) {
        return std::nullopt;
    }

    instruction_limit = config.most_instructions;
    while (true) {
        location = entry;
        const A32::FPSCR fpscr = entry.FPSCR();
        vector_mode = VectorModeOf(fpscr);
        default_nan = fpscr.DN();
        insts.clear();
        blocks.clear();
        block_at.Clear();
        needed_at.Clear();
        decoded.Clear();
        leaders.Clear();
        code.Clear();
        region.code.clear();
        region.relocations.clear();
        region.links.Clear();
        region.entries.clear();
        region.guest_ranges.clear();
        region.read_only_words.clear();
        region.guest_code.clear();
        region.instruction_offsets.clear();
        stubs.clear();
        far_jumps.clear();
        indirect_stubs.clear();
        mode_stubs.clear();
        access_stubs.clear();
        pending_links.clear();
        paired.clear();
        flags_aside = carry_valid = false;

        if (!Discover(entry.PC()) || insts.empty()) {
            return std::nullopt;
        }
        MakeBlocks();
        FindFlagLiveness();
        FindPairs();
        FindTagInfos();
        FindTags();
        FindCharges();
        FindFlagsAside();
        Emit();
        if (code.Finish()) {
            for (const u32 offset : code.address_halves) {
                region.relocations.emplace_back(Relocation{offset, LinkTarget::AddressHalf});
            }
            break;
        }
        // Something does not reach as far as it would have to
        if (instruction_limit <= 8) {
            return std::nullopt;
        }
        instruction_limit /= 2;
    }

    for (size_t i = 0; i < insts.size();) {
        size_t j = i + 1;
        while (j < insts.size() && insts[j].pc == insts[j - 1].pc + 4) {
            j++;
        }
        region.guest_ranges.emplace_back(insts[i].pc, insts[j - 1].pc + 3);
        region.guest_code.emplace_back(insts[i].pc, insts[j - 1].pc + 4);
        i = j;
    }
    region.num_instructions = insts.size();
    statistics.regions++;
    statistics.blocks += blocks.size();
    statistics.instructions += insts.size();
    statistics.host_instructions += code.words.size();
    // As much as it is, and the memory it was put together in for the next one
    Region result = region;
    result.code = code.words;
    if (config.cold_apart) {
        result.cold_start = static_cast<u32>(code.cold_start * sizeof(u32));
        result.across = code.across;
    }
    return result;
}

}  // namespace Dynarmic::Backend::Arm64::Direct
