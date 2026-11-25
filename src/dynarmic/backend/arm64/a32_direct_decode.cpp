/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/a32_direct_decode.h"

#include <bit>

namespace Dynarmic::Backend::Arm64::Direct {

namespace {

constexpr u32 Field(u32 word, int low, int bits) {
    return (word >> low) & ((1u << bits) - 1);
}

constexpr bool Bit(u32 word, int bit) {
    return (word >> bit) & 1;
}

Inst& Unsupported(Inst& inst) {
    inst.op = Op::Unsupported;
    return inst;
}

Inst& Stop(Inst& inst) {
    inst.op = Op::Stop;
    return inst;
}

void ImmediateShift(Inst& inst, u32 word) {
    const u32 amount = Field(word, 7, 5);
    switch (Field(word, 5, 2)) {
    case 0:
        inst.shift = Shift::LSL;
        inst.shift_amount = static_cast<u8>(amount);
        break;
    case 1:
        inst.shift = Shift::LSR;
        inst.shift_amount = static_cast<u8>(amount == 0 ? 32 : amount);
        break;
    case 2:
        inst.shift = Shift::ASR;
        inst.shift_amount = static_cast<u8>(amount == 0 ? 32 : amount);
        break;
    default:
        inst.shift = amount == 0 ? Shift::RRX : Shift::ROR;
        inst.shift_amount = static_cast<u8>(amount == 0 ? 1 : amount);
        break;
    }
    if (inst.shift == Shift::RRX) {
        inst.flags_used |= FlagC;
        if (inst.rm == 15) {
            Unsupported(inst);
        }
    }
}

Inst& DecodeDataProcessing(Inst& inst, u32 word) {
    inst.op = Op::DataProc;
    inst.sub = static_cast<u8>(Field(word, 21, 4));
    inst.sets_flags = Bit(word, 20);
    inst.rn = static_cast<u8>(Field(word, 16, 4));
    inst.rd = static_cast<u8>(Field(word, 12, 4));
    const bool compares = inst.sub >= TST && inst.sub <= CMN;
    if (compares && inst.rd != 0) {
        // (Should be zero. Said to be 15 it is something of old that nothing uses.)
        return Unsupported(inst);
    }
    const bool one_operand = inst.sub == MOV || inst.sub == MVN;
    if (one_operand && inst.rn != 0) {
        return Unsupported(inst);
    }

    bool shifter_sets_carry = false;
    if (Bit(word, 25)) {
        inst.has_imm = true;
        const u32 rotation = Field(word, 8, 4) * 2;
        inst.imm = std::rotr(word & 0xFF, static_cast<int>(rotation));
        if (rotation != 0) {
            inst.imm_carry = static_cast<u8>(inst.imm >> 31);
            shifter_sets_carry = true;
        }
    } else {
        inst.rm = static_cast<u8>(Field(word, 0, 4));
        if (Bit(word, 4)) {
            inst.shift_by_register = true;
            inst.rs = static_cast<u8>(Field(word, 8, 4));
            inst.shift = static_cast<Shift>(Field(word, 5, 2));
            if (inst.rs == 15 || inst.rm == 15 || (!one_operand && inst.rn == 15) || (!compares && inst.rd == 15)) {
                return Unsupported(inst);
            }
        } else {
            ImmediateShift(inst, word);
            if (inst.op == Op::Unsupported) {
                return inst;
            }
            shifter_sets_carry = inst.shift != Shift::LSL || inst.shift_amount != 0;
        }
    }

    switch (inst.sub) {
    case ADC:
    case SBC:
    case RSC:
        inst.flags_used |= FlagC;
        break;
    default:
        break;
    }

    if (!compares && inst.rd == 15) {
        // A return from an exception with the flag set, a branch without
        if (inst.sets_flags) {
            return Unsupported(inst);
        }
        return inst;
    }

    if (inst.sets_flags) {
        switch (inst.sub) {
        case SUB:
        case RSB:
        case ADD:
        case ADC:
        case SBC:
        case RSC:
        case CMP:
        case CMN:
            inst.flags_set = FlagsAll;
            break;
        default:
            if (inst.shift_by_register) {
                // Whether the carry changes is known when it runs
                return Unsupported(inst);
            }
            inst.flags_set = FlagN | FlagZ | (shifter_sets_carry ? FlagC : 0);
            break;
        }
    }
    return inst;
}

Inst& DecodeMultiply(Inst& inst, u32 word) {
    inst.sets_flags = Bit(word, 20);
    inst.rd = static_cast<u8>(Field(word, 16, 4));
    inst.rn = static_cast<u8>(Field(word, 12, 4));
    inst.rs = static_cast<u8>(Field(word, 8, 4));
    inst.rm = static_cast<u8>(Field(word, 0, 4));
    if (inst.rd == 15 || inst.rs == 15 || inst.rm == 15) {
        return Unsupported(inst);
    }
    switch (Field(word, 21, 3)) {
    case 0:
        if (inst.rn != 0) {
            return Unsupported(inst);
        }
        inst.op = Op::Mul;
        break;
    case 1:
        if (inst.rn == 15) {
            return Unsupported(inst);
        }
        inst.op = Op::Mla;
        break;
    case 4:
    case 5:
    case 6:
    case 7: {
        // rd: the upper word of the result, rn: the lower
        static constexpr Op ops[4] = {Op::Umull, Op::Umlal, Op::Smull, Op::Smlal};
        if (inst.rn == 15 || inst.rd == inst.rn || inst.sets_flags) {
            return Unsupported(inst);
        }
        inst.op = ops[Field(word, 21, 3) - 4];
        return inst;
    }
    default:
        return Unsupported(inst);
    }
    if (inst.sets_flags) {
        inst.flags_set = FlagN | FlagZ;
    }
    return inst;
}

/// Halfwords, signed bytes and halfwords, double words
Inst& DecodeExtraLoadStore(Inst& inst, u32 word) {
    const bool load = Bit(word, 20);
    const u32 kind = Field(word, 5, 2);
    inst.pre = Bit(word, 24);
    inst.add = Bit(word, 23);
    inst.writeback = !inst.pre || Bit(word, 21);
    inst.rn = static_cast<u8>(Field(word, 16, 4));
    inst.rd = static_cast<u8>(Field(word, 12, 4));
    if (!inst.pre && Bit(word, 21)) {
        return Unsupported(inst);
    }
    if (Bit(word, 22)) {
        inst.has_imm = true;
        inst.imm = (Field(word, 8, 4) << 4) | Field(word, 0, 4);
    } else {
        if (Field(word, 8, 4) != 0) {
            return Unsupported(inst);
        }
        inst.rm = static_cast<u8>(Field(word, 0, 4));
        if (inst.rm == 15) {
            return Unsupported(inst);
        }
    }

    bool dual = false;
    bool loads = load;
    if (kind == 1) {
        inst.size = 1;
    } else if (load) {
        inst.size = kind == 2 ? 0 : 1;
        inst.sign_extend = true;
    } else {
        dual = true;
        loads = kind == 2;
    }
    inst.op = dual ? (loads ? Op::LoadDual : Op::StoreDual) : (loads ? Op::Load : Op::Store);

    if (inst.rd == 15) {
        return Unsupported(inst);
    }
    if (dual) {
        if ((inst.rd & 1) != 0 || inst.rd == 14 || (inst.writeback && (inst.rn == inst.rd || inst.rn == inst.rd + 1))) {
            return Unsupported(inst);
        }
        if (!inst.has_imm && loads && (inst.rm == inst.rd || inst.rm == inst.rd + 1)) {
            return Unsupported(inst);
        }
    }
    if (inst.writeback && (inst.rn == 15 || inst.rn == inst.rd || (!inst.has_imm && inst.rn == inst.rm))) {
        return Unsupported(inst);
    }
    if (inst.rn == 15 && (!inst.has_imm || !loads)) {
        return Unsupported(inst);
    }
    return inst;
}

Inst& DecodeMiscellaneous(Inst& inst, u32 word) {
    const u32 kind = Field(word, 4, 4);
    const u32 op = Field(word, 21, 2);
    switch (kind) {
    case 0b0001:
        if (op == 1 && (word & 0x000FFF00) == 0x000FFF00) {
            inst.op = Op::Bx;
            inst.rm = static_cast<u8>(Field(word, 0, 4));
            return inst.rm == 15 ? Unsupported(inst) : inst;
        }
        if (op == 3 && (word & 0x000F0F00) == 0x000F0F00) {
            inst.op = Op::Clz;
            inst.rd = static_cast<u8>(Field(word, 12, 4));
            inst.rm = static_cast<u8>(Field(word, 0, 4));
            return inst.rd == 15 || inst.rm == 15 ? Unsupported(inst) : inst;
        }
        return Unsupported(inst);
    case 0b0011:
        if (op == 1 && (word & 0x000FFF00) == 0x000FFF00) {
            inst.op = Op::BlxReg;
            inst.rm = static_cast<u8>(Field(word, 0, 4));
            return inst.rm == 15 ? Unsupported(inst) : inst;
        }
        return Unsupported(inst);
    case 0b1000:
    case 0b1010:
    case 0b1100:
    case 0b1110:
        inst.rd = static_cast<u8>(Field(word, 16, 4));
        inst.rm = static_cast<u8>(Field(word, 8, 4));
        inst.rn = static_cast<u8>(Field(word, 0, 4));
        if (inst.rd == 15 || inst.rm == 15 || inst.rn == 15 || Field(word, 12, 4) != 0) {
            return Unsupported(inst);
        }
        if (op == 3) {
            inst.op = Op::Smulxy;
            inst.sub = static_cast<u8>((Bit(word, 5) ? 1 : 0) | (Bit(word, 6) ? 2 : 0));
            return inst;
        }
        if (op == 1 && Bit(word, 5)) {
            inst.op = Op::Smulwy;
            inst.sub = static_cast<u8>(Bit(word, 6) ? 2 : 0);
            return inst;
        }
        return Unsupported(inst);
    default:
        return Unsupported(inst);
    }
}

Inst& DecodeLoadStore(Inst& inst, u32 word) {
    const bool load = Bit(word, 20);
    inst.op = load ? Op::Load : Op::Store;
    inst.pre = Bit(word, 24);
    inst.add = Bit(word, 23);
    inst.writeback = !inst.pre || Bit(word, 21);
    inst.size = Bit(word, 22) ? 0 : 2;
    inst.rn = static_cast<u8>(Field(word, 16, 4));
    inst.rd = static_cast<u8>(Field(word, 12, 4));
    if (!inst.pre && Bit(word, 21)) {
        return Unsupported(inst);
    }
    if (!Bit(word, 25)) {
        inst.has_imm = true;
        inst.imm = Field(word, 0, 12);
    } else {
        inst.rm = static_cast<u8>(Field(word, 0, 4));
        if (inst.rm == 15) {
            return Unsupported(inst);
        }
        ImmediateShift(inst, word);
    }
    if (inst.rd == 15 && (!load || inst.size != 2)) {
        return Unsupported(inst);
    }
    if (inst.writeback && (inst.rn == 15 || inst.rn == inst.rd || (!inst.has_imm && inst.rn == inst.rm))) {
        return Unsupported(inst);
    }
    if (inst.rn == 15 && !load) {
        return Unsupported(inst);
    }
    return inst;
}

Inst& DecodeMedia(Inst& inst, u32 word) {
    const u32 op1 = Field(word, 20, 5);
    const u32 op2 = Field(word, 5, 3);
    inst.rd = static_cast<u8>(Field(word, 12, 4));
    inst.rn = static_cast<u8>(Field(word, 16, 4));
    inst.rm = static_cast<u8>(Field(word, 0, 4));
    const auto with_rd_rm = [&](Op op) -> Inst& {
        if (inst.rd == 15 || inst.rm == 15) {
            return Unsupported(inst);
        }
        inst.op = op;
        return inst;
    };

    if (op2 == 0b011 && (op1 & 0b11000) == 0b01000) {
        // (The forms that extend two bytes at once, SXTB16 and the like, are not of these)
        const u32 kind = op1 & 0b111;
        if ((kind & 2) == 0 || Field(word, 8, 2) != 0) {
            return Unsupported(inst);
        }
        inst.sub = static_cast<u8>(((kind & 1) ? 1 : 0) | ((kind & 4) ? 2 : 0));
        inst.shift_amount = static_cast<u8>(Field(word, 10, 2) * 8);
        return with_rd_rm(Op::Extend);
    }
    switch (op1) {
    case 0b01000:
        // PKHBT, PKHTB: bit 5 clear
        if ((word & 0x30) == 0x10) {
            if (inst.rn == 15) {
                return Unsupported(inst);
            }
            const bool tb = Bit(word, 6);
            inst.shift = tb ? Shift::ASR : Shift::LSL;
            inst.shift_amount = static_cast<u8>(Field(word, 7, 5));
            if (tb && inst.shift_amount == 0) {
                inst.shift_amount = 32;
            }
            return with_rd_rm(tb ? Op::Pkhtb : Op::Pkhbt);
        }
        return Unsupported(inst);
    case 0b01011:
        if ((word & 0x000F0FF0) == 0x000F0F30) {
            return with_rd_rm(Op::Rev);
        }
        if ((word & 0x000F0FF0) == 0x000F0FB0) {
            return with_rd_rm(Op::Rev16);
        }
        return Unsupported(inst);
    case 0b01111:
        if ((word & 0x000F0FF0) == 0x000F0FB0) {
            return with_rd_rm(Op::Revsh);
        }
        return Unsupported(inst);
    case 0b10101:
        // SMMUL: rd is in the place of rn, and there is nothing to add
        if ((op2 == 0 || op2 == 1) && Field(word, 12, 4) == 15) {
            inst.rd = static_cast<u8>(Field(word, 16, 4));
            inst.rn = static_cast<u8>(Field(word, 0, 4));
            inst.rm = static_cast<u8>(Field(word, 8, 4));
            inst.sub = static_cast<u8>(op2);
            if (inst.rd == 15 || inst.rn == 15 || inst.rm == 15) {
                return Unsupported(inst);
            }
            inst.op = Op::Smmul;
            return inst;
        }
        return Unsupported(inst);
    case 0b11111:
        // Permanently undefined
        return op2 == 0b111 ? Stop(inst) : Unsupported(inst);
    default:
        return Unsupported(inst);
    }
}

Inst& DecodeMultiTransfer(Inst& inst, u32 word) {
    const bool load = Bit(word, 20);
    inst.op = load ? Op::LoadMulti : Op::StoreMulti;
    inst.pre = Bit(word, 24);
    inst.add = Bit(word, 23);
    inst.writeback = Bit(word, 21);
    inst.rn = static_cast<u8>(Field(word, 16, 4));
    inst.list = static_cast<u16>(Field(word, 0, 16));
    if (Bit(word, 22) || inst.rn == 15 || inst.list == 0) {
        return Unsupported(inst);
    }
    if (!load && Bit(inst.list, 15)) {
        return Unsupported(inst);
    }
    if (inst.writeback && Bit(inst.list, inst.rn)) {
        return Unsupported(inst);
    }
    return inst;
}

Inst& DecodeVfpLoadStore(Inst& inst, u32 word) {
    const bool is_double = Bit(word, 8);
    const bool load = Bit(word, 20);
    const bool p = Bit(word, 24), u = Bit(word, 23), d = Bit(word, 22), w = Bit(word, 21);
    inst.is_double = is_double;
    inst.rn = static_cast<u8>(Field(word, 16, 4));
    const u32 vd = Field(word, 12, 4);

    if (!p && !u && !w) {
        // Two core registers at once
        if (!d || (word & 0x00D0) != 0x0010) {
            return Stop(inst);
        }
        inst.rd = static_cast<u8>(Field(word, 12, 4));
        inst.rn = static_cast<u8>(Field(word, 16, 4));
        const bool m = Bit(word, 5);
        if (is_double && m) {
            return Unsupported(inst);
        }
        inst.vm = static_cast<u8>(is_double ? Field(word, 0, 4) * 2 : Field(word, 0, 4) * 2 + (m ? 1 : 0));
        if (inst.rd == 15 || inst.rn == 15 || inst.vm == 31 || (load && inst.rd == inst.rn)) {
            return Unsupported(inst);
        }
        inst.op = load ? Op::VMovTwoToCore : Op::VMovTwoFromCore;
        return inst;
    }

    if (is_double && d) {
        // Beyond what the processor has
        return Unsupported(inst);
    }
    inst.vd = static_cast<u8>(is_double ? vd * 2 : vd * 2 + (d ? 1 : 0));
    const u32 imm8 = Field(word, 0, 8);
    inst.imm = imm8 * 4;
    inst.add = u;
    inst.has_imm = true;
    if (p && !w) {
        inst.op = load ? Op::VLoad : Op::VStore;
        inst.count = is_double ? 2 : 1;
        if (inst.rn == 15 && !load) {
            return Unsupported(inst);
        }
        return inst;
    }
    if (p == u) {
        return Stop(inst);
    }
    inst.writeback = w;
    inst.pre = p;
    if (is_double && (imm8 & 1) != 0) {
        return Unsupported(inst);
    }
    if (imm8 == 0 || inst.vd + imm8 > 32 || inst.rn == 15) {
        return Unsupported(inst);
    }
    inst.count = static_cast<u8>(imm8);
    inst.op = load ? Op::VLoadMulti : Op::VStoreMulti;
    return inst;
}

Inst& DecodeVfpDataProcessing(Inst& inst, u32 word) {
    const bool is_double = Bit(word, 8);
    const bool d = Bit(word, 22), n = Bit(word, 7), m = Bit(word, 5);
    inst.is_double = is_double;
    const auto reg = [](u32 four, bool one, bool as_double) -> int {
        if (as_double) {
            return one ? -1 : static_cast<int>(four * 2);
        }
        return static_cast<int>(four * 2 + (one ? 1 : 0));
    };
    const u32 vd4 = Field(word, 12, 4), vn4 = Field(word, 16, 4), vm4 = Field(word, 0, 4);
    const auto take = [&](int vd, int vn, int vm) {
        if (vd < 0 || vn < 0 || vm < 0) {
            return false;
        }
        inst.vd = static_cast<u8>(vd);
        inst.vn = static_cast<u8>(vn);
        inst.vm = static_cast<u8>(vm);
        return true;
    };

    const u32 opc = (Bit(word, 23) ? 8 : 0) | Field(word, 20, 2) << 1 | (Bit(word, 6) ? 1 : 0);
    // Three registers
    int sub = -1;
    switch (opc) {
    case 0b0000:
        sub = 5;
        break;
    case 0b0001:
        sub = 6;
        break;
    case 0b0010:
        sub = 8;
        break;
    case 0b0011:
        sub = 7;
        break;
    case 0b0100:
        sub = 2;
        break;
    case 0b0101:
        sub = 3;
        break;
    case 0b0110:
        sub = 0;
        break;
    case 0b0111:
        sub = 1;
        break;
    case 0b1000:
        sub = 4;
        break;
    default:
        break;
    }
    if (sub >= 0) {
        if (!take(reg(vd4, d, is_double), reg(vn4, n, is_double), reg(vm4, m, is_double))) {
            return Unsupported(inst);
        }
        inst.op = Op::VArith;
        inst.sub = static_cast<u8>(sub);
        return inst;
    }
    if (Field(word, 20, 2) != 3 || !Bit(word, 23) || !Bit(word, 6)) {
        return Unsupported(inst);
    }

    const bool seven = Bit(word, 7);
    switch (vn4) {
    case 0b0000:
        inst.sub = seven ? 1 : 0;
        inst.op = Op::VUnary;
        break;
    case 0b0001:
        inst.sub = seven ? 3 : 2;
        inst.op = Op::VUnary;
        break;
    case 0b0100:
        inst.sub = seven ? 1 : 0;
        inst.op = Op::VCmp;
        break;
    case 0b0101:
        if ((word & 0x2F) != 0) {
            return Unsupported(inst);
        }
        inst.sub = static_cast<u8>((seven ? 1 : 0) | 2);
        inst.op = Op::VCmp;
        break;
    case 0b0111:
        if (!seven) {
            return Unsupported(inst);
        }
        inst.op = Op::VCvtPrecision;
        inst.sub = is_double ? 1 : 0;
        return take(reg(vd4, d, !is_double), 0, reg(vm4, m, is_double)) ? inst : Unsupported(inst);
    case 0b1000:
        inst.op = Op::VCvtFromInt;
        inst.sub = seven ? 0 : 1;
        return take(reg(vd4, d, is_double), 0, reg(vm4, m, false)) ? inst : Unsupported(inst);
    case 0b1100:
    case 0b1101:
        if (!seven) {
            return Unsupported(inst);
        }
        inst.op = Op::VCvtToInt;
        inst.sub = vn4 == 0b1100 ? 1 : 0;
        return take(reg(vd4, d, false), 0, reg(vm4, m, is_double)) ? inst : Unsupported(inst);
    default:
        return Unsupported(inst);
    }
    if (!take(reg(vd4, d, is_double), 0, reg(vm4, m, is_double))) {
        return Unsupported(inst);
    }
    return inst;
}

Inst& DecodeCoprocessor(Inst& inst, u32 word) {
    const u32 coprocessor = Field(word, 8, 4);
    if (Bit(word, 24) && Bit(word, 25)) {
        // SVC
        return Unsupported(inst);
    }
    if (coprocessor == 10 || coprocessor == 11) {
        if (!Bit(word, 25)) {
            return DecodeVfpLoadStore(inst, word);
        }
        if (!Bit(word, 4)) {
            return DecodeVfpDataProcessing(inst, word);
        }
        if ((word & 0x0FE00F7F) == 0x0E000A10) {
            inst.op = Bit(word, 20) ? Op::VMovToCore : Op::VMovFromCore;
            inst.rd = static_cast<u8>(Field(word, 12, 4));
            inst.vn = static_cast<u8>(Field(word, 16, 4) * 2 + (Bit(word, 7) ? 1 : 0));
            return inst.rd == 15 ? Unsupported(inst) : inst;
        }
        if ((word & 0x0FFFFFFF) == 0x0EF1FA10) {
            inst.op = Op::Vmrs;
            inst.flags_set = FlagsAll;
            return inst;
        }
        if ((word & 0x0FFF0FFF) == 0x0EF10A10) {
            inst.op = Op::VmrsFpscr;
            inst.rd = static_cast<u8>(Field(word, 12, 4));
            return inst.rd == 15 ? Unsupported(inst) : inst;
        }
        if ((word & 0x0FFF0FFF) == 0x0EE10A10) {
            inst.op = Op::VmsrFpscr;
            inst.rm = static_cast<u8>(Field(word, 12, 4));
            return inst.rm == 15 || inst.IsConditional() ? Unsupported(inst) : inst;
        }
        return Unsupported(inst);
    }
    if (coprocessor == 15 && (word & 0x0FFF0F1F) == 0x0E1D0F10) {
        // MRC p15, 0, rd, c13, c0, 2 or 3: the thread's pointers
        const u32 opc2 = Field(word, 5, 3);
        inst.rd = static_cast<u8>(Field(word, 12, 4));
        if (inst.rd == 15 || (opc2 != 2 && opc2 != 3)) {
            return Unsupported(inst);
        }
        inst.op = Op::MrcWord;
        inst.sub = static_cast<u8>(opc2);
        return inst;
    }
    return Unsupported(inst);
}

Inst& DecodeUnconditional(Inst& inst, u32 word) {
    // Preloads, which nothing is done for
    if ((word & 0xFD70F000) == 0xF550F000 || (word & 0xFD70F010) == 0xF750F000) {
        inst.cond = 14;
        inst.op = Op::Nop;
        return inst;
    }
    // BLX to Thumb code comes back as a rule; so does what else there is here
    return Unsupported(inst);
}

}  // namespace

bool Inst::IsBranch() const {
    switch (op) {
    case Op::B:
    case Op::Bl:
    case Op::Bx:
    case Op::BlxReg:
    case Op::VmsrFpscr:
        return true;
    case Op::DataProc:
        return rd == 15 && !(sub >= TST && sub <= CMN);
    case Op::Load:
        return rd == 15;
    case Op::LoadMulti:
        return (list & 0x8000) != 0;
    default:
        return false;
    }
}

u16 Inst::WrittenRegisters() const {
    const auto bit = [](u8 reg) { return static_cast<u16>(reg == 15 ? 0 : 1u << reg); };
    switch (op) {
    case Op::DataProc:
        return sub >= TST && sub <= CMN ? 0 : bit(rd);
    case Op::Mul:
    case Op::Mla:
    case Op::Smulxy:
    case Op::Smulwy:
    case Op::Smmul:
    case Op::Extend:
    case Op::Clz:
    case Op::Rev:
    case Op::Rev16:
    case Op::Revsh:
    case Op::Pkhbt:
    case Op::Pkhtb:
    case Op::VMovToCore:
    case Op::VmrsFpscr:
    case Op::MrcWord:
        return bit(rd);
    case Op::Umull:
    case Op::Umlal:
    case Op::Smull:
    case Op::Smlal:
    case Op::VMovTwoToCore:
        return bit(rd) | bit(rn);
    case Op::Load:
        return bit(rd) | (writeback ? bit(rn) : 0);
    case Op::LoadDual:
        return bit(rd) | bit(static_cast<u8>(rd + 1)) | (writeback ? bit(rn) : 0);
    case Op::LoadMulti:
        return static_cast<u16>((list & 0x7FFF) | (writeback ? bit(rn) : 0));
    case Op::Store:
    case Op::StoreDual:
    case Op::StoreMulti:
    case Op::VLoadMulti:
    case Op::VStoreMulti:
        return writeback ? bit(rn) : 0;
    case Op::Bl:
    case Op::BlxReg:
        return bit(14);
    default:
        return 0;
    }
}

Inst Decode(u32 pc, u32 word) {
    Inst inst;
    inst.pc = pc;
    inst.word = word;
    inst.cond = static_cast<u8>(word >> 28);

    if (inst.cond == 15) {
        DecodeUnconditional(inst, word);
        return inst;
    }
    inst.flags_used = FlagsOfCondition(inst.cond);

    switch (Field(word, 25, 3)) {
    case 0b000:
        if ((word & 0x90) == 0x90) {
            if (Field(word, 5, 2) != 0) {
                DecodeExtraLoadStore(inst, word);
            } else if (Field(word, 24, 4) == 0) {
                DecodeMultiply(inst, word);
            } else {
                Unsupported(inst);
            }
        } else if ((word & 0x01900000) == 0x01000000) {
            DecodeMiscellaneous(inst, word);
        } else {
            DecodeDataProcessing(inst, word);
        }
        break;
    case 0b001:
        if ((word & 0x01900000) == 0x01000000) {
            if ((word & 0x0FFFFF00) == 0x0320F000 && (word & 0xFF) <= 4) {
                // Hints
                inst.op = Op::Nop;
            } else {
                Unsupported(inst);
            }
        } else {
            DecodeDataProcessing(inst, word);
        }
        break;
    case 0b010:
        DecodeLoadStore(inst, word);
        break;
    case 0b011:
        if (Bit(word, 4)) {
            DecodeMedia(inst, word);
        } else {
            DecodeLoadStore(inst, word);
        }
        break;
    case 0b100:
        DecodeMultiTransfer(inst, word);
        break;
    case 0b101:
        inst.op = Bit(word, 24) ? Op::Bl : Op::B;
        inst.target = pc + 8 + (static_cast<u32>(static_cast<s32>(word << 8) >> 8) << 2);
        break;
    default:
        DecodeCoprocessor(inst, word);
        break;
    }

    inst.flags_set_always = inst.IsConditional() ? 0 : inst.flags_set;
    return inst;
}

}  // namespace Dynarmic::Backend::Arm64::Direct
