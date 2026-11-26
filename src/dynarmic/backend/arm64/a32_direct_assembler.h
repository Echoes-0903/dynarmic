/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <optional>
#include <vector>

#include <mcl/stdint.hpp>
#include <oaknut/oaknut.hpp>

namespace Dynarmic::Backend::Arm64::Direct {

/// Host registers by their number, 31 where an instruction takes the zero register
constexpr int ZR = 31;

enum HostShift {
    HLSL = 0,
    HLSR = 1,
    HASR = 2,
    HROR = 3,
};

enum HostExtend {
    HUXTB = 0,
    HUXTH = 1,
    HUXTW = 2,
    HSXTB = 4,
    HSXTH = 5,
    HSXTW = 6,
};

enum class Indexing {
    Offset,
    Pre,
    Post,
};

constexpr u8 HostCondAL = 14;

/// The host's instructions as words in a list: the code of a region is put together here and
/// then placed. Branches within it are to labels.
class Assembler {
public:
    using Label = size_t;

    std::vector<u32> words;

    /// Empty again, with the memory it had
    void Clear() {
        words.clear();
        label_positions.clear();
        fixups.clear();
        literals.clear();
        address_literals.clear();
        address_halves.clear();
        first_literal = 0;
        cold_start = ~size_t{0};
        across.clear();
    }

    u32 Offset() const { return static_cast<u32>(words.size() * 4); }

    void Emit(u32 word) { words.push_back(word); }

    Label NewLabel() {
        label_positions.push_back(-1);
        return label_positions.size() - 1;
    }

    void Bind(Label label) { label_positions[label] = static_cast<s64>(words.size()); }
    bool IsBound(Label label) const { return label_positions[label] >= 0; }
    u32 OffsetOf(Label label) const { return static_cast<u32>(label_positions[label] * 4); }

    /// Where the upper halves of constants are that are to be host addresses of the guest's
    /// address space, from Finish on
    std::vector<u32> address_halves;

    /// Where the code begins that is put apart (in words; all bits set: nowhere), and which words
    /// refer from one side of that to the other, from Finish on
    size_t cold_start = ~size_t{0};
    std::vector<u32> across;
    bool IsAcross(size_t from, size_t to) const { return (from < cold_start) != (to < cold_start); }

    /// The shortest branches reach nothing that is put apart: those to what has not been made yet
    /// go to a branch here instead
    void MakeIslands() {
        std::vector<std::pair<Label, Label>> islands;
        const size_t count = fixups.size();
        for (size_t i = 0; i < count; i++) {
            if (fixups[i].kind != Kind::B14 || IsBound(fixups[i].label)) {
                continue;
            }
            const Label to = fixups[i].label;
            Label island = ~Label{0};
            for (const auto& [from, there] : islands) {
                if (from == to) {
                    island = there;
                }
            }
            if (island == ~Label{0}) {
                island = NewLabel();
                islands.emplace_back(to, island);
                Bind(island);
                B(to);
            }
            fixups[i].label = island;
        }
    }

    /// Fills in the branches and the literals. False where one does not reach.
    bool Finish() {
        // The literals behind the code
        for (const Literal& literal : literals) {
            const s64 distance = static_cast<s64>(words.size()) - static_cast<s64>(literal.at);
            if (distance >= (1 << 18)) {
                return false;
            }
            size_t place = words.size();
            for (size_t i = first_literal; i < words.size() && first_literal != 0; i++) {
                if (words[i] == literal.value) {
                    place = i;
                    break;
                }
            }
            if (place == words.size()) {
                if (first_literal == 0) {
                    first_literal = place;
                }
                words.push_back(literal.value);
            }
            words[literal.at] |= static_cast<u32>((place - literal.at) & 0x7FFFF) << 5;
            if (IsAcross(literal.at, place)) {
                across.push_back(static_cast<u32>(literal.at));
            }
        }
        std::vector<size_t> address_places;
        for (size_t n = 0; n < address_literals.size(); n++) {
            const Literal& literal = address_literals[n];
            size_t place = words.size();
            for (size_t m = 0; m < n; m++) {
                if (address_literals[m].value == literal.value) {
                    place = address_places[m];
                    break;
                }
            }
            if (place == words.size()) {
                words.push_back(literal.value);
                address_halves.push_back(static_cast<u32>(words.size() * 4));
                words.push_back(0);
            }
            address_places.push_back(place);
            const s64 distance = static_cast<s64>(place) - static_cast<s64>(literal.at);
            if (distance >= (1 << 18)) {
                return false;
            }
            words[literal.at] |= static_cast<u32>(distance & 0x7FFFF) << 5;
            if (IsAcross(literal.at, place)) {
                across.push_back(static_cast<u32>(literal.at));
            }
        }
        for (const Fixup& fixup : fixups) {
            const s64 distance = label_positions[fixup.label] - static_cast<s64>(fixup.at);
            if (IsAcross(fixup.at, static_cast<size_t>(label_positions[fixup.label]))) {
                across.push_back(static_cast<u32>(fixup.at));
                if (fixup.kind == Kind::B14) {
                    return false;
                }
            }
            switch (fixup.kind) {
            case Kind::B26:
                words[fixup.at] |= static_cast<u32>(distance) & 0x3FFFFFF;
                break;
            case Kind::B19:
                if (distance < -(1 << 18) || distance >= (1 << 18)) {
                    return false;
                }
                words[fixup.at] |= (static_cast<u32>(distance) & 0x7FFFF) << 5;
                break;
            case Kind::B14:
                if (distance < -(1 << 13) || distance >= (1 << 13)) {
                    return false;
                }
                words[fixup.at] |= (static_cast<u32>(distance) & 0x3FFF) << 5;
                break;
            }
        }
        return true;
    }

    // Arithmetic. `x`: on 64 bits.

    static bool IsAddSubImm(u32 imm) { return imm < 4096 || ((imm & 0xFFF) == 0 && imm < (1u << 24)); }

    void AddSubImm(bool x, bool sub, bool s, int rd, int rn, u32 imm) {
        const u32 shifted = imm >= 4096 ? 1 : 0;
        Emit((x ? 1u << 31 : 0) | (sub ? 1u << 30 : 0) | (s ? 1u << 29 : 0) | 0x11000000 | shifted << 22 | (shifted ? imm >> 12 : imm) << 10 | Rn(rn) | Rd(rd));
    }
    void AddSubReg(bool x, bool sub, bool s, int rd, int rn, int rm, int shift = HLSL, int amount = 0) {
        Emit((x ? 1u << 31 : 0) | (sub ? 1u << 30 : 0) | (s ? 1u << 29 : 0) | 0x0B000000 | static_cast<u32>(shift) << 22 | Rm(rm) | static_cast<u32>(amount) << 10 | Rn(rn) | Rd(rd));
    }
    void AddSubExt(bool x, bool sub, int rd, int rn, int rm, int extend, int amount = 0) {
        Emit((x ? 1u << 31 : 0) | (sub ? 1u << 30 : 0) | 0x0B200000 | Rm(rm) | static_cast<u32>(extend) << 13 | static_cast<u32>(amount) << 10 | Rn(rn) | Rd(rd));
    }
    void AdcSbc(bool sub, bool s, int rd, int rn, int rm) {
        Emit((sub ? 1u << 30 : 0) | (s ? 1u << 29 : 0) | 0x1A000000 | Rm(rm) | Rn(rn) | Rd(rd));
    }

    enum class Logic {
        And = 0,
        Orr = 1,
        Eor = 2,
        Ands = 3,
    };

    static std::optional<u32> BitImm(u32 value) { return oaknut::detail::encode_bit_imm(static_cast<std::uint32_t>(value)); }

    void LogicReg(Logic op, bool invert, int rd, int rn, int rm, int shift = HLSL, int amount = 0) {
        Emit(static_cast<u32>(op) << 29 | 0x0A000000 | static_cast<u32>(shift) << 22 | (invert ? 1u << 21 : 0) | Rm(rm) | static_cast<u32>(amount) << 10 | Rn(rn) | Rd(rd));
    }
    void LogicImm(Logic op, int rd, int rn, u32 encoded) {
        Emit(static_cast<u32>(op) << 29 | 0x12000000 | encoded << 10 | Rn(rn) | Rd(rd));
    }

    void Mov(int rd, int rm) { LogicReg(Logic::Orr, false, rd, ZR, rm); }
    void MovX(int rd, int rm) { Emit(0xAA000000 | Rm(rm) | Rn(ZR) | Rd(rd)); }

    void MovImm(int rd, u32 imm) {
        if ((imm & 0xFFFF0000) == 0) {
            Emit(0x52800000 | (imm & 0xFFFF) << 5 | Rd(rd));
        } else if ((imm & 0xFFFF) == 0) {
            Emit(0x52A00000 | (imm >> 16) << 5 | Rd(rd));
        } else if ((~imm & 0xFFFF0000) == 0) {
            Emit(0x12800000 | (~imm & 0xFFFF) << 5 | Rd(rd));
        } else if ((~imm & 0xFFFF) == 0) {
            Emit(0x12A00000 | (~imm >> 16) << 5 | Rd(rd));
        } else if (const auto encoded = BitImm(imm)) {
            LogicImm(Logic::Orr, rd, ZR, *encoded);
        } else {
            Emit(0x52800000 | (imm & 0xFFFF) << 5 | Rd(rd));
            Emit(0x72A00000 | (imm >> 16) << 5 | Rd(rd));
        }
    }
    static bool IsOneInstructionImm(u32 imm) {
        return (imm & 0xFFFF0000) == 0 || (imm & 0xFFFF) == 0 || (~imm & 0xFFFF0000) == 0 || (~imm & 0xFFFF) == 0 || BitImm(imm).has_value();
    }
    void MovImm64(int rd, u64 imm) {
        bool first = true;
        for (u32 part = 0; part < 4; part++) {
            const u32 value = static_cast<u32>(imm >> (16 * part)) & 0xFFFF;
            if (value == 0 && !(part == 3 && first)) {
                continue;
            }
            Emit((first ? 0xD2800000 : 0xF2800000) | part << 21 | value << 5 | Rd(rd));
            first = false;
        }
    }
    /// 16 bits into the upper half's upper half of a 64-bit register
    void MovkTop(int rd, u32 imm16) { Emit(0xF2E00000 | imm16 << 5 | Rd(rd)); }

    void Bfm(u32 opc, bool x, int rd, int rn, u32 immr, u32 imms) {
        Emit((x ? 0x80400000u : 0) | opc << 29 | 0x13000000 | immr << 16 | imms << 10 | Rn(rn) | Rd(rd));
    }
    void Sbfm(bool x, int rd, int rn, u32 immr, u32 imms) { Bfm(0, x, rd, rn, immr, imms); }
    void Bfm(bool x, int rd, int rn, u32 immr, u32 imms) { Bfm(1, x, rd, rn, immr, imms); }
    void Ubfm(bool x, int rd, int rn, u32 immr, u32 imms) { Bfm(2, x, rd, rn, immr, imms); }
    /// Bits 0 to width - 1 of rn into those from lsb on of rd
    void Bfi(bool x, int rd, int rn, u32 lsb, u32 width) {
        const u32 size = x ? 64 : 32;
        Bfm(x, rd, rn, (size - lsb) & (size - 1), width - 1);
    }
    void Bfxil(int rd, int rn, u32 lsb, u32 width) { Bfm(false, rd, rn, lsb, lsb + width - 1); }
    void Ubfx(int rd, int rn, u32 lsb, u32 width) { Ubfm(false, rd, rn, lsb, lsb + width - 1); }
    void Sbfx(int rd, int rn, u32 lsb, u32 width) { Sbfm(false, rd, rn, lsb, lsb + width - 1); }
    void Extr(int rd, int rn, int rm, u32 lsb) { Emit(0x13800000 | Rm(rm) | lsb << 10 | Rn(rn) | Rd(rd)); }

    void ShiftImm(int rd, int rn, int shift, u32 amount) {
        switch (shift) {
        case HLSL:
            Ubfm(false, rd, rn, (32 - amount) & 31, 31 - amount);
            break;
        case HLSR:
            Ubfm(false, rd, rn, amount, 31);
            break;
        case HASR:
            Sbfm(false, rd, rn, amount, 31);
            break;
        default:
            Extr(rd, rn, rn, amount);
            break;
        }
    }
    void LsrX(int rd, int rn, u32 amount) { Ubfm(true, rd, rn, amount, 63); }
    void AsrX(int rd, int rn, u32 amount) { Sbfm(true, rd, rn, amount, 63); }
    void ShiftReg(bool x, int rd, int rn, int rm, int shift) {
        Emit((x ? 1u << 31 : 0) | 0x1AC02000 | Rm(rm) | static_cast<u32>(shift) << 10 | Rn(rn) | Rd(rd));
    }

    void Csel(int rd, int rn, int rm, u8 cond) { Emit(0x1A800000 | Rm(rm) | static_cast<u32>(cond) << 12 | Rn(rn) | Rd(rd)); }
    void Csinc(int rd, int rn, int rm, u8 cond) { Emit(0x1A800400 | Rm(rm) | static_cast<u32>(cond) << 12 | Rn(rn) | Rd(rd)); }
    void Csinv(int rd, int rn, int rm, u8 cond) { Emit(0x5A800000 | Rm(rm) | static_cast<u32>(cond) << 12 | Rn(rn) | Rd(rd)); }
    void Csneg(int rd, int rn, int rm, u8 cond) { Emit(0x5A800400 | Rm(rm) | static_cast<u32>(cond) << 12 | Rn(rn) | Rd(rd)); }

    void Madd(int rd, int rn, int rm, int ra) { Emit(0x1B000000 | Rm(rm) | static_cast<u32>(ra) << 10 | Rn(rn) | Rd(rd)); }
    void Smaddl(int rd, int rn, int rm, int ra) { Emit(0x9B200000 | Rm(rm) | static_cast<u32>(ra) << 10 | Rn(rn) | Rd(rd)); }
    void Umaddl(int rd, int rn, int rm, int ra) { Emit(0x9BA00000 | Rm(rm) | static_cast<u32>(ra) << 10 | Rn(rn) | Rd(rd)); }

    void Clz(int rd, int rn) { Emit(0x5AC01000 | Rn(rn) | Rd(rd)); }
    void Rev(int rd, int rn) { Emit(0x5AC00800 | Rn(rn) | Rd(rd)); }
    void Rev16(int rd, int rn) { Emit(0x5AC00400 | Rn(rn) | Rd(rd)); }

    void MrsNzcv(int rd) { Emit(0xD53B4200 | Rd(rd)); }
    void MrsFpsr(int rd) { Emit(0xD53B4420 | Rd(rd)); }
    void MsrFpsr(int rd) { Emit(0xD51B4420 | Rd(rd)); }
    void MsrFpcr(int rd) { Emit(0xD51B4400 | Rd(rd)); }
    void MsrNzcv(int rd) { Emit(0xD51B4200 | Rd(rd)); }

    // Branches

    void B(Label label) { Branch(0x14000000, Kind::B26, label); }
    void BCond(u8 cond, Label label) { Branch(0x54000000 | cond, Kind::B19, label); }
    void Cbz(bool non_zero, int rt, Label label) { Branch(0x34000000 | (non_zero ? 1u << 24 : 0) | Rd(rt), Kind::B19, label); }
    void CbzX(bool non_zero, int rt, Label label) { Branch(0xB4000000 | (non_zero ? 1u << 24 : 0) | Rd(rt), Kind::B19, label); }
    void Tbz(bool non_zero, int rt, u32 bit, Label label) {
        Branch((bit >> 5) << 31 | 0x36000000 | (non_zero ? 1u << 24 : 0) | (bit & 31) << 19 | Rd(rt), Kind::B14, label);
    }
    void Adr(int rd, Label label) { Branch(0x10000000 | Rd(rd), Kind::B19, label); }
    void Bl(Label label) { Branch(0x94000000, Kind::B26, label); }
    void Ret(int rn) { Emit(0xD65F0000 | Rn(rn)); }
    void Br(int rn) { Emit(0xD61F0000 | Rn(rn)); }
    void Blr(int rn) { Emit(0xD63F0000 | Rn(rn)); }

    // Memory. size: log2 of the bytes.

    static u32 LoadOpc(bool load, bool sign) { return load ? (sign ? 3 : 1) : 0; }

    void MemUnsigned(bool load, int size, bool sign, bool fp, int rt, int rn, u32 scaled) {
        Emit(static_cast<u32>(size) << 30 | 0x39000000 | Fp(fp) | LoadOpc(load, sign) << 22 | scaled << 10 | Rn(rn) | Rd(rt));
    }
    void MemUnscaled(bool load, int size, bool sign, bool fp, int rt, int rn, s32 offset) {
        Emit(static_cast<u32>(size) << 30 | 0x38000000 | Fp(fp) | LoadOpc(load, sign) << 22 | Imm9(offset) | Rn(rn) | Rd(rt));
    }
    void MemIndexed(bool load, int size, bool sign, bool fp, int rt, int rn, s32 offset, bool pre) {
        Emit(static_cast<u32>(size) << 30 | 0x38000400 | (pre ? 0x800 : 0) | Fp(fp) | LoadOpc(load, sign) << 22 | Imm9(offset) | Rn(rn) | Rd(rt));
    }
    void MemRegister(bool load, int size, bool sign, bool fp, int rt, int rn, int rm, int extend, bool scaled) {
        Emit(static_cast<u32>(size) << 30 | 0x38200800 | Fp(fp) | LoadOpc(load, sign) << 22 | Rm(rm) | static_cast<u32>(extend) << 13 | (scaled ? 1u << 12 : 0) | Rn(rn) | Rd(rt));
    }
    void Pair(bool load, bool fp, int rt, int rt2, int rn, s32 offset, Indexing indexing) {
        const u32 mode = indexing == Indexing::Post ? 1 : indexing == Indexing::Pre ? 3 : 2;
        Emit(0x28000000 | Fp(fp) | mode << 23 | (load ? 1u << 22 : 0) | (static_cast<u32>(offset / 4) & 0x7F) << 15 | static_cast<u32>(rt2) << 10 | Rn(rn) | Rd(rt));
    }
    /// Words and floats of the recompiler's own, at an offset that is a multiple of four
    void LdrW(int rt, int rn, u32 offset) { MemUnsigned(true, 2, false, false, rt, rn, offset / 4); }
    void StrW(int rt, int rn, u32 offset) { MemUnsigned(false, 2, false, false, rt, rn, offset / 4); }
    void LdrS(int rt, int rn, u32 offset) { MemUnsigned(true, 2, false, true, rt, rn, offset / 4); }
    void StrS(int rt, int rn, u32 offset) { MemUnsigned(false, 2, false, true, rt, rn, offset / 4); }
    void LdrX(int rt, int rn, u32 offset) { Emit(0xF9400000 | (offset / 8) << 10 | Rn(rn) | Rd(rt)); }
    void LdrD(int rt, int rn, u32 offset) { Emit(0xFD400000 | (offset / 8) << 10 | Rn(rn) | Rd(rt)); }
    void StrD(int rt, int rn, u32 offset) { Emit(0xFD000000 | (offset / 8) << 10 | Rn(rn) | Rd(rt)); }
    void LdpX(int rt, int rt2, int rn) { Emit(0xA9400000 | static_cast<u32>(rt2) << 10 | Rn(rn) | Rd(rt)); }
    void StpW(int rt, int rt2, int rn, u32 offset) { Pair(false, false, rt, rt2, rn, static_cast<s32>(offset), Indexing::Offset); }
    /// A constant of the code's own, put behind it
    void LdrLiteralS(int rt, u32 value) {
        literals.push_back({words.size(), value});
        Emit(0x1C000000 | Rd(rt));
    }
    void LdrLiteralW(int rt, u32 value) {
        literals.push_back({words.size(), value});
        Emit(0x18000000 | Rd(rt));
    }

    /// A guest address, as the host's
    void LdrLiteralAddress(int rt, u32 value) {
        address_literals.push_back({words.size(), value});
        Emit(0x58000000 | Rd(rt));
    }

    // Floating point. `d`: on doubles.

    void F2(u32 opcode, bool d, int rd, int rn, int rm) { Emit(0x1E200800 | (d ? 1u << 22 : 0) | opcode << 12 | Rm(rm) | Rn(rn) | Rd(rd)); }
    void Fmul(bool d, int rd, int rn, int rm) { F2(0, d, rd, rn, rm); }
    void Fdiv(bool d, int rd, int rn, int rm) { F2(1, d, rd, rn, rm); }
    void Fadd(bool d, int rd, int rn, int rm) { F2(2, d, rd, rn, rm); }
    void Fsub(bool d, int rd, int rn, int rm) { F2(3, d, rd, rn, rm); }
    void Fnmul(bool d, int rd, int rn, int rm) { F2(8, d, rd, rn, rm); }
    void F1(u32 opcode, bool d, int rd, int rn) { Emit(0x1E204000 | (d ? 1u << 22 : 0) | opcode << 15 | Rn(rn) | Rd(rd)); }
    void Fmov(bool d, int rd, int rn) { F1(0, d, rd, rn); }
    void Fabs(bool d, int rd, int rn) { F1(1, d, rd, rn); }
    void Fneg(bool d, int rd, int rn) { F1(2, d, rd, rn); }
    void Fsqrt(bool d, int rd, int rn) { F1(3, d, rd, rn); }
    void FcvtToDouble(int rd, int rn) { Emit(0x1E22C000 | Rn(rn) | Rd(rd)); }
    void FcvtToSingle(int rd, int rn) { Emit(0x1E624000 | Rn(rn) | Rd(rd)); }
    void Fcmp(bool d, bool signals, int rn, int rm) { Emit(0x1E202000 | (d ? 1u << 22 : 0) | Rm(rm) | Rn(rn) | (signals ? 0x10 : 0)); }
    void FcmpZero(bool d, bool signals, int rn) { Emit(0x1E202008 | (d ? 1u << 22 : 0) | Rn(rn) | (signals ? 0x10 : 0)); }
    void FmovToW(int rd, int rn) { Emit(0x1E260000 | Rn(rn) | Rd(rd)); }
    void FmovFromW(int rd, int rn) { Emit(0x1E270000 | Rn(rn) | Rd(rd)); }
    /// Single to integer and back, both in floating point registers
    void FcvtzS(bool is_unsigned, int rd, int rn) { Emit((is_unsigned ? 0x7EA1B800 : 0x5EA1B800) | Rn(rn) | Rd(rd)); }
    void CvtfS(bool is_unsigned, int rd, int rn) { Emit((is_unsigned ? 0x7E21D800 : 0x5E21D800) | Rn(rn) | Rd(rd)); }
    void FcvtzDToW(bool is_unsigned, int rd, int rn) { Emit((is_unsigned ? 0x1E790000 : 0x1E780000) | Rn(rn) | Rd(rd)); }
    void CvtfWToD(bool is_unsigned, int rd, int rn) { Emit((is_unsigned ? 0x1E630000 : 0x1E620000) | Rn(rn) | Rd(rd)); }
    /// Lane 0 of rn into lane 1 of rd (32-bit lanes), and lane 1 of rn as a single
    void InsLane1(int rd, int rn) { Emit(0x6E0C0400 | Rn(rn) | Rd(rd)); }
    void DupLane1(int rd, int rn) { Emit(0x5E0C0400 | Rn(rn) | Rd(rd)); }

private:
    enum class Kind {
        B26,
        B19,
        B14,
    };
    struct Fixup {
        size_t at;
        Kind kind;
        Label label;
    };
    struct Literal {
        size_t at;
        u32 value;
    };

    void Branch(u32 word, Kind kind, Label label) {
        fixups.push_back({words.size(), kind, label});
        Emit(word);
    }

    static u32 Rd(int reg) { return static_cast<u32>(reg); }
    static u32 Rn(int reg) { return static_cast<u32>(reg) << 5; }
    static u32 Rm(int reg) { return static_cast<u32>(reg) << 16; }
    static u32 Fp(bool fp) { return fp ? 1u << 26 : 0; }
    static u32 Imm9(s32 offset) { return (static_cast<u32>(offset) & 0x1FF) << 12; }

    std::vector<s64> label_positions;
    std::vector<Fixup> fixups;
    std::vector<Literal> literals, address_literals;
    size_t first_literal = 0;
};

}  // namespace Dynarmic::Backend::Arm64::Direct
