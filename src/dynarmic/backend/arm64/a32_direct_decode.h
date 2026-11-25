/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <mcl/stdint.hpp>

namespace Dynarmic::Backend::Arm64::Direct {

/// What an ARM instruction is to the direct translator (A32DirectTranslator).
enum class Op : u8 {
    /// For the recompiler proper. What comes after the instruction is code all the same.
    Unsupported,
    /// As above, and nothing can be said about what comes after it.
    Stop,
    Nop,

    /// The sixteen data processing operations, `sub` is the opcode
    DataProc,
    Mul,
    Mla,
    Umull,
    Umlal,
    Smull,
    Smlal,
    /// SMULBB and the like, sub: bit 0 top half of rn, bit 1 top half of rm
    Smulxy,
    /// SMULWB, SMULWT, sub: bit 1 top half of rm
    Smulwy,
    /// sub: 1 rounds
    Smmul,
    /// SXTB, UXTB, SXTH, UXTH and with a register added (rn != 15), sub: bit 0 halfword, bit 1
    /// unsigned; shift_amount: rotation
    Extend,
    Clz,
    Rev,
    Rev16,
    Revsh,
    Pkhbt,
    Pkhtb,

    /// One word, halfword or byte: size (log2), sign_extend
    Load,
    Store,
    /// Two words, rd and rd + 1
    LoadDual,
    StoreDual,
    LoadMulti,
    StoreMulti,

    B,
    Bl,
    Bx,
    BlxReg,

    /// rd: the first S register, `count` of them (two for each double register)
    VLoad,
    VStore,
    VLoadMulti,
    VStoreMulti,
    /// sub: 0 add, 1 sub, 2 mul, 3 nmul, 4 div, 5 mla, 6 mls, 7 nmla, 8 nmls; vd, vn, vm are S
    /// registers (the first of the two with is_double)
    VArith,
    /// sub: 0 mov, 1 abs, 2 neg, 3 sqrt
    VUnary,
    /// sub: bit 0 signals on quiet NaNs, bit 1 against zero
    VCmp,
    /// sub: bit 0 unsigned; float to integer, towards zero
    VCvtToInt,
    /// sub: bit 0 unsigned; integer to float
    VCvtFromInt,
    /// Between single and double, sub: 0 to double, 1 to single
    VCvtPrecision,
    VMovToCore,
    VMovFromCore,
    /// Two core registers (rd, rn) and two S registers from vm on
    VMovTwoToCore,
    VMovTwoFromCore,
    /// The floating point comparison's flags into the program's
    Vmrs,
    /// All of the floating point status and control register, to a core register and from one. The
    /// latter is a branch as the program goes on in the mode it sets, for which there is other code.
    VmrsFpscr,
    VmsrFpscr,
    /// A word of the coprocessor's state that is read where it is (the thread's pointers)
    MrcWord,
};

enum class Shift : u8 {
    LSL,
    LSR,
    ASR,
    ROR,
    RRX,
};

constexpr u8 FlagN = 8;
constexpr u8 FlagZ = 4;
constexpr u8 FlagC = 2;
constexpr u8 FlagV = 1;
constexpr u8 FlagsAll = 15;

enum DataProcOp : u8 {
    AND,
    EOR,
    SUB,
    RSB,
    ADD,
    ADC,
    SBC,
    RSC,
    TST,
    TEQ,
    CMP,
    CMN,
    ORR,
    MOV,
    BIC,
    MVN,
};

struct Inst {
    u32 pc = 0;
    u32 word = 0;
    Op op = Op::Stop;
    u8 cond = 14;
    u8 sub = 0;
    bool sets_flags = false;

    u8 rd = 0, rn = 0, rm = 0, rs = 0;

    // The second operand of a data processing instruction, the offset of a load or store
    bool has_imm = false;
    u32 imm = 0;
    /// The carry the shifter gives for an immediate: 0, 1, or 2 for "as it was"
    u8 imm_carry = 2;
    Shift shift = Shift::LSL;
    u8 shift_amount = 0;
    /// Shifted by rs
    bool shift_by_register = false;

    // Loads and stores
    u8 size = 2;
    bool sign_extend = false;
    bool pre = true;
    bool add = true;
    bool writeback = false;
    /// The registers of a multiple transfer
    u16 list = 0;

    // Floating point
    u8 vd = 0, vn = 0, vm = 0;
    u8 count = 0;
    bool is_double = false;

    /// Where a direct branch goes
    u32 target = 0;

    /// The flags it looks at (its condition's among them), those it may set, those it sets
    /// whatever happens
    u8 flags_used = 0;
    u8 flags_set = 0;
    u8 flags_set_always = 0;

    bool IsConditional() const { return cond != 14; }
    /// Whether it can go somewhere else than on to the next instruction
    bool IsBranch() const;
    /// Whether it never goes on to the next instruction. (A call comes back, as a rule, but
    /// not by going on.)
    bool NeverGoesOn() const { return IsBranch() && !IsConditional(); }
    /// The core registers it may write, the program counter not counted
    u16 WrittenRegisters() const;
};

constexpr u8 FlagsOfCondition(u8 cond) {
    switch (cond >> 1) {
    case 0:
        return FlagZ;
    case 1:
        return FlagC;
    case 2:
        return FlagN;
    case 3:
        return FlagV;
    case 4:
        return FlagC | FlagZ;
    case 5:
        return FlagN | FlagV;
    case 6:
        return FlagN | FlagV | FlagZ;
    default:
        return 0;
    }
}

/// Whether there is code for the instruction in the floating point mode it is run in is for the
/// translator to say
Inst Decode(u32 pc, u32 word);

}  // namespace Dynarmic::Backend::Arm64::Direct
