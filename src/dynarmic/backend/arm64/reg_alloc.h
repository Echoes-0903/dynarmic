/* This file is part of the dynarmic project.
 * Copyright (c) 2022 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <optional>
#include <random>
#include <utility>
#include <vector>

#include <mcl/assert.hpp>
#include <mcl/stdint.hpp>
#include <mcl/type_traits/is_instance_of_template.hpp>
#include <oaknut/oaknut.hpp>
#include <tsl/robin_map.h>
#include <tsl/robin_set.h>

#include "dynarmic/backend/arm64/abi.h"
#include "dynarmic/backend/arm64/stack_layout.h"
#include "dynarmic/ir/cond.h"
#include "dynarmic/ir/microinstruction.h"
#include "dynarmic/ir/value.h"

namespace Dynarmic::IR {
class Block;
}  // namespace Dynarmic::IR

namespace Dynarmic::Backend::Arm64 {

class FpsrManager;
class RegAlloc;

struct HostLoc final {
    enum class Kind {
        Gpr,
        Fpr,
        Flags,
        Spill,
    } kind;
    int index;
};

enum RWType {
    Void,
    Read,
    Write,
    ReadWrite,
};

struct Argument final {
public:
    using copyable_reference = std::reference_wrapper<Argument>;

    IR::Type GetType() const;
    bool IsVoid() const { return GetType() == IR::Type::Void; }
    bool IsImmediate() const;

    bool GetImmediateU1() const;
    u8 GetImmediateU8() const;
    u16 GetImmediateU16() const;
    u32 GetImmediateU32() const;
    u64 GetImmediateU64() const;
    IR::Cond GetImmediateCond() const;
    IR::AccType GetImmediateAccType() const;

    // Only valid if not immediate
    HostLoc::Kind CurrentLocationKind() const;
    bool IsInGpr() const { return !IsImmediate() && CurrentLocationKind() == HostLoc::Kind::Gpr; }
    bool IsInFpr() const { return !IsImmediate() && CurrentLocationKind() == HostLoc::Kind::Fpr; }

private:
    friend class RegAlloc;
    explicit Argument(RegAlloc& reg_alloc)
            : reg_alloc{reg_alloc} {}

    bool allocated = false;
    RegAlloc& reg_alloc;
    IR::Value value;
};

struct FlagsTag final {
private:
    template<typename>
    friend struct RAReg;

    explicit FlagsTag(int) {}
    int index() const { return 0; }
};

template<typename T>
struct RAReg final {
public:
    static constexpr HostLoc::Kind kind = !std::is_same_v<FlagsTag, T>
                                            ? std::is_base_of_v<oaknut::VReg, T>
                                                ? HostLoc::Kind::Fpr
                                                : HostLoc::Kind::Gpr
                                            : HostLoc::Kind::Flags;

    operator T() const { return reg.value(); }

    operator oaknut::WRegWsp() const
    requires(std::is_same_v<T, oaknut::WReg>)
    {
        return reg.value();
    }

    operator oaknut::XRegSp() const
    requires(std::is_same_v<T, oaknut::XReg>)
    {
        return reg.value();
    }

    T operator*() const { return reg.value(); }
    const T* operator->() const { return &reg.value(); }

    ~RAReg();
    RAReg(RAReg&& other)
            : reg_alloc{other.reg_alloc}
            , rw{std::exchange(other.rw, RWType::Void)}
            , read_value{std::exchange(other.read_value, {})}
            , write_value{std::exchange(other.write_value, nullptr)}
            , reg{std::exchange(other.reg, std::nullopt)} {
    }
    RAReg& operator=(RAReg&&) = delete;

private:
    friend class RegAlloc;
    explicit RAReg(RegAlloc& reg_alloc, RWType rw, const IR::Value& read_value, const IR::Inst* write_value);

    RAReg(const RAReg&) = delete;
    RAReg& operator=(const RAReg&) = delete;

    void Realize();

    RegAlloc& reg_alloc;
    RWType rw;
    IR::Value read_value;
    const IR::Inst* write_value;
    std::optional<T> reg;
};

struct HostLocInfo final {
    std::vector<const IR::Inst*> values;
    size_t locked = 0;
    bool realized = false;
    size_t uses_this_inst = 0;
    size_t accumulated_uses = 0;
    size_t expected_uses = 0;

    bool Contains(const IR::Inst*) const;
    void SetupScratchLocation();
    void SetupLocation(const IR::Inst*);
    bool IsCompletelyEmpty() const;
    bool MaybeAllocatable() const;
    bool IsOneRemainingUse() const;
    void UpdateUses();
};

class RegAlloc final {
public:
    using ArgumentInfo = std::array<Argument, IR::max_arg_count>;

    explicit RegAlloc(oaknut::CodeGenerator& code, FpsrManager& fpsr_manager, std::vector<int> gpr_order, std::vector<int> fpr_order)
            : code{code}, fpsr_manager{fpsr_manager}, gpr_order{gpr_order}, fpr_order{fpr_order} {}

    ArgumentInfo GetArgumentInfo(IR::Inst* inst);
    bool WasValueDefined(IR::Inst* inst) const;

    auto ReadX(Argument& arg) { return RAReg<oaknut::XReg>{*this, RWType::Read, arg.value, nullptr}; }
    auto ReadW(Argument& arg) { return RAReg<oaknut::WReg>{*this, RWType::Read, arg.value, nullptr}; }

    auto ReadQ(Argument& arg) { return RAReg<oaknut::QReg>{*this, RWType::Read, arg.value, nullptr}; }
    auto ReadD(Argument& arg) { return RAReg<oaknut::DReg>{*this, RWType::Read, arg.value, nullptr}; }
    auto ReadS(Argument& arg) { return RAReg<oaknut::SReg>{*this, RWType::Read, arg.value, nullptr}; }
    auto ReadH(Argument& arg) { return RAReg<oaknut::HReg>{*this, RWType::Read, arg.value, nullptr}; }
    auto ReadB(Argument& arg) { return RAReg<oaknut::BReg>{*this, RWType::Read, arg.value, nullptr}; }

    template<size_t size>
    auto ReadReg(Argument& arg) {
        if constexpr (size == 64) {
            return ReadX(arg);
        } else if constexpr (size == 32) {
            return ReadW(arg);
        } else {
            ASSERT_FALSE("Invalid size to ReadReg {}", size);
        }
    }

    template<size_t size>
    auto ReadVec(Argument& arg) {
        if constexpr (size == 128) {
            return ReadQ(arg);
        } else if constexpr (size == 64) {
            return ReadD(arg);
        } else if constexpr (size == 32) {
            return ReadS(arg);
        } else if constexpr (size == 16) {
            return ReadH(arg);
        } else if constexpr (size == 8) {
            return ReadB(arg);
        } else {
            ASSERT_FALSE("Invalid size to ReadVec {}", size);
        }
    }

    auto WriteX(IR::Inst* inst) { return RAReg<oaknut::XReg>{*this, RWType::Write, {}, inst}; }
    auto WriteW(IR::Inst* inst) { return RAReg<oaknut::WReg>{*this, RWType::Write, {}, inst}; }

    auto WriteQ(IR::Inst* inst) { return RAReg<oaknut::QReg>{*this, RWType::Write, {}, inst}; }
    auto WriteD(IR::Inst* inst) { return RAReg<oaknut::DReg>{*this, RWType::Write, {}, inst}; }
    auto WriteS(IR::Inst* inst) { return RAReg<oaknut::SReg>{*this, RWType::Write, {}, inst}; }
    auto WriteH(IR::Inst* inst) { return RAReg<oaknut::HReg>{*this, RWType::Write, {}, inst}; }
    auto WriteB(IR::Inst* inst) { return RAReg<oaknut::BReg>{*this, RWType::Write, {}, inst}; }

    auto WriteFlags(IR::Inst* inst) { return RAReg<FlagsTag>{*this, RWType::Write, {}, inst}; }

    template<size_t size>
    auto WriteReg(IR::Inst* inst) {
        if constexpr (size == 64) {
            return WriteX(inst);
        } else if constexpr (size == 32) {
            return WriteW(inst);
        } else {
            ASSERT_FALSE("Invalid size to WriteReg {}", size);
        }
    }

    template<size_t size>
    auto WriteVec(IR::Inst* inst) {
        if constexpr (size == 128) {
            return WriteQ(inst);
        } else if constexpr (size == 64) {
            return WriteD(inst);
        } else if constexpr (size == 32) {
            return WriteS(inst);
        } else if constexpr (size == 16) {
            return WriteH(inst);
        } else if constexpr (size == 8) {
            return WriteB(inst);
        } else {
            ASSERT_FALSE("Invalid size to WriteVec {}", size);
        }
    }

    auto ReadWriteX(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::XReg>{*this, RWType::ReadWrite, arg.value, inst}; }
    auto ReadWriteW(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::WReg>{*this, RWType::ReadWrite, arg.value, inst}; }

    auto ReadWriteQ(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::QReg>{*this, RWType::ReadWrite, arg.value, inst}; }
    auto ReadWriteD(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::DReg>{*this, RWType::ReadWrite, arg.value, inst}; }
    auto ReadWriteS(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::SReg>{*this, RWType::ReadWrite, arg.value, inst}; }
    auto ReadWriteH(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::HReg>{*this, RWType::ReadWrite, arg.value, inst}; }
    auto ReadWriteB(Argument& arg, const IR::Inst* inst) { return RAReg<oaknut::BReg>{*this, RWType::ReadWrite, arg.value, inst}; }

    template<size_t size>
    auto ReadWriteReg(Argument& arg, const IR::Inst* inst) {
        if constexpr (size == 64) {
            return ReadWriteX(arg, inst);
        } else if constexpr (size == 32) {
            return ReadWriteW(arg, inst);
        } else {
            ASSERT_FALSE("Invalid size to ReadWriteReg {}", size);
        }
    }

    template<size_t size>
    auto ReadWriteVec(Argument& arg, const IR::Inst* inst) {
        if constexpr (size == 128) {
            return ReadWriteQ(arg, inst);
        } else if constexpr (size == 64) {
            return ReadWriteD(arg, inst);
        } else if constexpr (size == 32) {
            return ReadWriteS(arg, inst);
        } else if constexpr (size == 16) {
            return ReadWriteH(arg, inst);
        } else if constexpr (size == 8) {
            return ReadWriteB(arg, inst);
        } else {
            ASSERT_FALSE("Invalid size to ReadWriteVec {}", size);
        }
    }

    void PrepareForCall(std::optional<Argument::copyable_reference> arg0 = {}, std::optional<Argument::copyable_reference> arg1 = {}, std::optional<Argument::copyable_reference> arg2 = {}, std::optional<Argument::copyable_reference> arg3 = {});

    void DefineAsExisting(IR::Inst* inst, Argument& arg);
    void DefineAsRegister(IR::Inst* inst, oaknut::Reg reg);

    /// From here on the guest's r0 to r14 are in the host registers of PINNED_GUEST_GPR at
    /// every boundary between two IR instructions. regs_offset: where their copies in the
    /// state are, which calls out are given and may change.
    void PinGuestRegisters(size_t regs_offset);
    bool PinsGuestRegisters() const { return pins_guest_registers; }
    /// The value a guest register has now: the host register itself, for as long as the guest
    /// register is not written. No code.
    void DefineAsGuestRegister(IR::Inst* inst, size_t guest_reg);
    /// Makes a guest register hold a value. Values that stand for what the register held until
    /// now and are still needed move to another register first.
    void WriteGuestRegister(size_t guest_reg, Argument& value);
    // The guest's flags in the host's flags (A32, guest_flags_in_host_flags). At the start of
    // a block and at its end the host's N, Z, C, V are the guest's. In between they are in the
    // host's flags, in Xguestflags, in both, or in neither: the last only from where code
    // overwrote the host's flags to where the guest's are set anew, when nothing in between
    // looks at them.

    /// Turns it on for a block. nzcv_offset: where the state in memory has the flags, which
    /// calls out are given and may change.
    void KeepGuestFlagsInHost(size_t nzcv_offset, IR::Block& block);
    bool KeepsGuestFlagsInHost() const { return guest_flags_mode; }
    /// Before the code of each IR instruction
    void BeginInstruction(const IR::Inst* inst) { current_inst = inst; }
    /// The host's flags are about to be used for something else
    void GuestFlagsClobbered();
    /// The guest's flags in Wguestflags, for reading
    void GuestFlagsToRegister();
    /// The guest's flags in the host's flags, for a condition
    void GuestFlagsToHost();
    /// The host's flags are the guest's from here on (they were just computed there)
    void HostFlagsAreGuestFlags();
    /// Wguestflags was written and holds the guest's flags from here on
    void RegisterHoldsGuestFlags();
    /// Whether the value is in the host's flags right now
    bool IsInHostFlags(const Argument& arg) const;
    /// Whether no value of the block is in the host's flags
    bool HostFlagsFree() const { return flags.values.empty(); }
    /// Where code that was skipped joins the code that skipped it: the register holds the
    /// guest's flags on one of the two ways at most
    void GuestFlagsRegisterUnknown() { guest_flags_in_register = false; }
    /// Whether the value in the host's flags is used for the last time by the instruction that
    /// is being emitted (which may then put something else there without moving it out)
    bool HostFlagsValueEndsHere() const { return flags.IsOneRemainingUse(); }

    // The guest's floating point registers S0 to S15 in host registers (A32,
    // pin_guest_fp_registers): the same as for r0 to r14 above.
    void PinGuestFpRegisters(size_t ext_regs_offset, size_t count);
    bool PinsGuestFpRegister(size_t s_index) const { return pins_guest_fp_registers && s_index < pinned_guest_fp_count; }
    void DefineAsGuestFpRegister(IR::Inst* inst, size_t s_index);
    void WriteGuestFpRegister(size_t s_index, Argument& value);
    /// Before code that writes a pinned floating point register itself
    void MoveOutOfGuestFpRegister(size_t s_index);
    void PlanGuestFpRegisterWrites(IR::Block& block);
    /// For code that makes a value without asking for a register to write (a load from
    /// memory): if the value is planned for a pinned floating point register and that register
    /// is free to take it now, the value is defined as being there and the register's number
    /// is returned for the code to load into; -1 otherwise. To be called after the instruction's
    /// arguments were taken.
    int DefineInGuestFpRegister(IR::Inst* inst);
    bool IsPlannedForGuestFpRegister(const IR::Inst* inst) const { return guest_fp_write_plans.contains(inst); }
    /// Whether a value (not an immediate) is in a floating point register right now
    bool IsInFpRegister(const IR::Value& value) const {
        if (value.IsImmediate()) {
            return false;
        }
        const auto location = ValueLocation(value.GetInst());
        return location && location->kind == HostLoc::Kind::Fpr;
    }

    /// Finds the values of a block that end in a guest register and can be made right there:
    /// the instruction that makes such a value is then given the guest register's host
    /// register for its result (see TakeGuestRegisterFor), and writing the guest register
    /// costs nothing.
    void PlanGuestRegisterWrites(IR::Block& block);
    /// At the end of each IR instruction: after a call out, the guest's registers are taken
    /// from the state again (the call may have changed them, and has overwritten those of the
    /// host registers that a call need not keep).
    void FinishInstruction();

    void ReadWriteFlags(Argument& read, IR::Inst* write);
    /// To be called before code that changes the host's flags
    void SpillFlags();
    void SpillAll();

    template<typename... Ts>
    static void Realize(Ts&... rs) {
        static_assert((mcl::is_instance_of_template<RAReg, Ts>() && ...));
        (rs.Realize(), ...);
    }

    void UpdateAllUses();
    void AssertAllUnlocked() const;
    void AssertNoMoreUses() const;

    void EmitVerboseDebuggingOutput();

private:
    friend struct Argument;
    template<typename>
    friend struct RAReg;

    template<HostLoc::Kind kind>
    int GenerateImmediate(const IR::Value& value);
    template<HostLoc::Kind kind>
    int RealizeReadImpl(const IR::Value& value);
    template<HostLoc::Kind kind>
    int RealizeWriteImpl(const IR::Inst* value);
    template<HostLoc::Kind kind>
    int RealizeReadWriteImpl(const IR::Value& read_value, const IR::Inst* write_value);

    int AllocateRegister(const std::array<HostLocInfo, 32>& regs, const std::vector<int>& order) const;
    /// Moves the values that live in a guest register's host register to a register of their own
    void MoveOutOfGuestRegister(int host_index);
    /// Moves a value of the block that is in the host's flags to a register; the flags
    /// themselves stay as they are
    void MoveValueOutOfFlags();
    /// The host register of the guest register a value is planned for, if the instruction that
    /// is being emitted can have it for its result now; -1 otherwise
    int TakeGuestRegisterFor(const IR::Inst* value);
    int TakeGuestFpRegisterFor(const IR::Inst* value);
    void SpillGpr(int index);
    void SpillFpr(int index);
    int FindFreeSpill() const;

    void LoadCopyInto(const IR::Value& value, oaknut::XReg reg);
    void LoadCopyInto(const IR::Value& value, oaknut::QReg reg);

    std::optional<HostLoc> ValueLocation(const IR::Inst* value) const;
    HostLocInfo& ValueInfo(HostLoc host_loc);
    HostLocInfo& ValueInfo(const IR::Inst* value);

    oaknut::CodeGenerator& code;
    FpsrManager& fpsr_manager;
    std::vector<int> gpr_order;
    std::vector<int> fpr_order;

    std::array<HostLocInfo, 32> gprs;
    std::array<HostLocInfo, 32> fprs;
    HostLocInfo flags;
    std::array<HostLocInfo, SpillCount> spills;

    mutable size_t alloc_candidate_index{};

    bool pins_guest_registers = false;
    size_t guest_regs_offset = 0;
    bool reload_guest_registers = false;
    struct GuestWritePlan {
        int host;
        /// The code of the instruction reads all it reads before it writes its result: the
        /// result may go where one of its operands is
        bool result_written_last;
    };
    tsl::robin_map<const IR::Inst*, GuestWritePlan> guest_write_plans;

    bool pins_guest_fp_registers = false;
    size_t guest_ext_regs_offset = 0;
    size_t pinned_guest_fp_count = 0;
    bool reload_guest_fp_registers = false;
    tsl::robin_map<const IR::Inst*, GuestWritePlan> guest_fp_write_plans;

    bool guest_flags_mode = false;
    size_t guest_nzcv_offset = 0;
    bool guest_flags_in_host = false;
    bool guest_flags_in_register = false;
    bool reload_guest_flags = false;
    const IR::Inst* current_inst = nullptr;
    /// The IR instructions from which on the guest's flags, as they are before the
    /// instruction, are not looked at any more before they are set anew
    tsl::robin_set<const IR::Inst*> guest_flags_unneeded_from;

    tsl::robin_set<const IR::Inst*> defined_insts;
};

template<typename T>
RAReg<T>::RAReg(RegAlloc& reg_alloc, RWType rw, const IR::Value& read_value, const IR::Inst* write_value)
        : reg_alloc{reg_alloc}, rw{rw}, read_value{read_value}, write_value{write_value} {
    if (rw != RWType::Write && !read_value.IsImmediate()) {
        reg_alloc.ValueInfo(read_value.GetInst()).locked++;
    }
}

template<typename T>
RAReg<T>::~RAReg() {
    if (rw != RWType::Write && !read_value.IsImmediate()) {
        reg_alloc.ValueInfo(read_value.GetInst()).locked--;
    }
    if (reg) {
        reg_alloc.ValueInfo(HostLoc{kind, reg->index()}).realized = false;
    }
}

template<typename T>
void RAReg<T>::Realize() {
    switch (rw) {
    case RWType::Read:
        reg = T{reg_alloc.RealizeReadImpl<kind>(read_value)};
        break;
    case RWType::Write:
        reg = T{reg_alloc.RealizeWriteImpl<kind>(write_value)};
        break;
    case RWType::ReadWrite:
        reg = T{reg_alloc.RealizeReadWriteImpl<kind>(read_value, write_value)};
        break;
    default:
        ASSERT_FALSE("Invalid RWType");
    }
}

}  // namespace Dynarmic::Backend::Arm64
