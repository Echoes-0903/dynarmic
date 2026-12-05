/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <mcl/stdint.hpp>
#include <tsl/robin_map.h>

#include "dynarmic/backend/arm64/a32_direct_assembler.h"
#include "dynarmic/backend/arm64/a32_direct_decode.h"
#include "dynarmic/backend/arm64/a32_direct_statistics.h"
#include "dynarmic/backend/arm64/emit_arm64.h"
#include "dynarmic/frontend/A32/a32_location_descriptor.h"
#include "dynarmic/interface/A32/config.h"

namespace Dynarmic::Backend::Arm64::Direct {

/// What a program's code is translated into at once: a group of basic blocks that jump to each
/// other, each translated once, with the entries other code reaches them by.
struct Region {
    std::vector<u32> code;
    std::vector<Relocation> relocations;
    BlockLinks links;
    /// Where each block begins; the first is the one the translation was asked for
    std::vector<std::pair<IR::LocationDescriptor, s32>> entries;
    /// The guest memory this was made from (first and last byte): its code, the constants in
    /// it, and what was looked at to see which flags are needed
    std::vector<std::pair<u32, u32>> guest_ranges;
    /// Those of the constants: words that nothing writes, see fold_read_only_loads
    std::vector<u32> read_only_words;
    /// The code itself: first address and the one after the last
    std::vector<std::pair<u32, u32>> guest_code;
    /// Where the code of each instruction begins, in the order of the code: offset and address.
    /// Bit 0 of the address: what a block does at its end, after that instruction. Bit 1: code
    /// out of the way, not any instruction's.
    std::vector<std::pair<u32, u32>> instruction_offsets;
    size_t num_instructions = 0;
    /// Where the code begins that is seldom run (in bytes), which may be put somewhere else within
    /// 1 MiB, and the words that refer from one side of that to the other
    u32 cold_start = 0xFFFFFFFF;
    std::vector<u32> across;
};

struct TranslatorConfig {
    A32::UserCallbacks* callbacks = nullptr;
    /// Which of the words of a thread (MRC p15, 0, Rt, c13, c0, OP2) the state says the place of
    u8 thread_words = 0;
    A32::ArchVersion arch_version = A32::ArchVersion::v8;
    bool always_little_endian = false;
    bool hook_hint_instructions = false;
    bool fold_read_only_loads = false;
    bool count_cycles = true;
    /// Blocks of another region are jumped to (and those of this one found by others)
    bool link_blocks = true;
    /// How far behind either end of the guest's address space the host has nothing mapped
    u64 guard_size = 0;
    /// S0 up to this one are in host registers
    size_t pinned_fp_registers = 0;
    size_t most_instructions = 512;
    /// There is a table of code by guest address (EntryTable) in the host's X24, and code is in
    /// the host's first 4 GiB
    bool entry_table = false;
    /// The registers of DIRECT_BASES hold what they are for
    bool fixed_bases = false;
    /// Whether its time is up the program looks at where it goes backwards and where it jumps to
    /// an address in a register, but not where that is a return or a call (of another function):
    /// between two looks it can then only go forwards, into functions and back behind where they
    /// were called. (What a program does that makes addresses up, see RunWatchdog.)
    bool unlooked_returns = false;
    /// What is seldom run is put apart from the rest
    bool cold_apart = true;
    /// Calls and returns of the program's are calls and returns of the host's
    bool host_returns = true;
    /// Return addresses are loaded from behind the code and not put together in two steps
    bool literal_return_addresses = true;
    /// The same for other constants, and those that are used as addresses as the host's
    bool literal_constants = true;
    bool literal_addresses = true;
    /// What a block costs in time is taken off with a block before it where that comes to the
    /// same, see FindCharges
    bool merge_time = true;
    /// Two loads or stores next to each other are made as one
    bool pair_accesses = true;
    /// The carry and the overflow flag are put aside where an instruction that leaves them as
    /// they are is made with one of the host that does not, and brought back where they are
    /// looked at
    bool lazy_flags = true;

    // Where things are in the state
    size_t state_pc_offset = 0;
    size_t state_upper_offset = 0;
    size_t state_ext_regs_offset = 0;
    size_t state_fpsr_nzcv_offset = 0;
    size_t stack_dispatch_table_offset = 0;
    size_t state_thread_words_offset = 0;
    size_t stack_page_access_offset = 0;

    /// Whether there is code for a location already
    std::function<bool(IR::LocationDescriptor)> is_known;
    /// Whether the instruction at an address is to look at whether the page is open before its
    /// (first) access
    std::function<bool(u32)> is_checked;
};

/// A few thousand addresses at the most, and what goes with them: emptied without being gone
/// through, which is what is done with it most
class AddressTable {
public:
    AddressTable()
            : slots(SIZE) {}

    void Clear() {
        if (++generation == 0) {
            slots.assign(SIZE, Slot{});
            generation = 1;
        }
    }
    u32* Find(u32 address) {
        for (u32 at = HashOf(address);; at = (at + 1) % SIZE) {
            Slot& slot = slots[at];
            if (slot.generation != generation) {
                return nullptr;
            }
            if (slot.address == address) {
                return &slot.value;
            }
        }
    }
    const u32* Find(u32 address) const { return const_cast<AddressTable*>(this)->Find(address); }
    /// What goes with the address, zero if that is new
    u32& operator[](u32 address) {
        for (u32 at = HashOf(address);; at = (at + 1) % SIZE) {
            Slot& slot = slots[at];
            if (slot.generation != generation) {
                slot = Slot{address, 0, generation};
                return slot.value;
            }
            if (slot.address == address) {
                return slot.value;
            }
        }
    }

private:
    /// (Several for each instruction a region can have)
    static constexpr u32 SIZE = 4096;
    struct Slot {
        u32 address = 0;
        u32 value = 0;
        u32 generation = 0;
    };
    static u32 HashOf(u32 address) { return ((address >> 2) * 0x9E3779B1u) >> 20; }

    std::vector<Slot> slots;
    u32 generation = 1;
};

/// The guest's r0 to r14 in their host registers (PINNED_GUEST_GPR), their upper halves
/// anything: an instruction that takes a word looks at the lower half alone. Where the upper
/// half is known to be that of the host address of the guest's address space (whose lower half
/// is zero), the register is the host address of what it points at in the guest, and an access
/// through it needs nothing but its distance: "tagged". The stack pointer is tagged at every
/// boundary between two pieces of code.
/// The host register an address is in where it is in none of the guest's
constexpr int ACCESS_BASE_SCRATCH = 4;
/// Where the address goes that an instruction jumps to and that is in no register of the guest
constexpr int JUMP_TARGET = 2;
/// The program's flags as they were, of which C and V still hold (as in NZCV), see lazy_flags
constexpr int FLAGS_ASIDE = 27;

class Translator {
public:
    explicit Translator(const TranslatorConfig& config)
            : config{config} {}

    /// Whether the instruction is one the translator has code for, whatever is around it.
    bool Supports(A32::LocationDescriptor location, u32 pc, u32 word) const;

    /// The code from `entry` on, or nothing if its first instruction is not one of those
    /// translated here.
    std::optional<Region> Translate(A32::LocationDescriptor entry);

private:
    static constexpr s32 Untagged = -1;
    /// How far from where it was last known to be an address may have been moved and still be
    /// one that faults if it has left the guest's address space
    static constexpr s32 MostDisplacement = 0x10000;

    struct Tags {
        std::array<s32, 15> displacement;
        bool operator==(const Tags&) const = default;
    };
    static Tags NoTags();
    static Tags Meet(const Tags& a, const Tags& b);

    struct Successor {
        /// Index of the block, or -1: outside
        int block = -1;
        u32 pc = 0;
        /// Where it goes is only known when it runs
        bool unknown = false;
    };

    /// Two at the most: where a branch goes and what comes after it
    struct Successors {
        std::array<Successor, 2> items;
        size_t count = 0;
        void push_back(const Successor& successor) { items[count++] = successor; }
        const Successor* begin() const { return items.data(); }
        const Successor* end() const { return items.data() + count; }
        const Successor& front() const { return items[0]; }
    };

    struct Block {
        size_t first = 0, last = 0;
        u32 pc = 0, end_pc = 0;
        /// Code outside of the region comes here with nothing known but what is at every
        /// boundary
        bool entered_from_outside = false;
        bool loop_header = false;
        Successors successors;
        /// In predecessor_list
        u32 first_predecessor = 0, num_predecessors = 0;
        u8 live_in = FlagsAll, live_out = FlagsAll;
        /// Flags something in it needs from before it, and those it sets whatever happens
        u8 flags_needed = 0, flags_made = 0;
        u16 wanted_in = 0;
        /// What it was found from: all bits set, nothing yet
        u32 wanted_out = 0xFFFFFFFF;
        bool visited = false;
        Tags in{}, out{};
        /// Registers to tag at the end, for what comes after
        u16 tag_at_end = 0;
        Assembler::Label label = 0;
        u32 ticks = 0;
        /// What was taken off for it before it is entered, and what is taken off in it
        u32 prepaid = 0;
        s32 charge = 0;
        /// What of that is for the blocks of the region that come after it
        u32 paid_after = 0;
        /// Where code outside comes in and pays first, if that is right before the block
        s32 entry_offset = -1;
        /// C and V are in HOST_CARRY where it begins and where it ends
        bool flags_aside_in = false, flags_aside_out = false;
    };

    // Finding the code
    std::optional<u32> ReadCode(u32 pc);
    bool Discover(u32 entry_pc);
    void MakeBlocks();
    void FindFlagLiveness();
    u8 FlagsNeededAt(u32 pc);
    void FindTags();
    void FindPairs();
    void FindCharges();
    void FindFlagsAside();
    bool FlagsAsideAfter(const Block& block, bool aside);
    /// The vectors of the old kind: how many registers an arithmetic instruction works on, one after
    /// the other, and how far one is from the next (zero: not to be told). One of each as a rule.
    struct VectorMode {
        u32 length = 1, stride = 1;
    };
    static VectorMode VectorModeOf(A32::FPSCR fpscr);
    static bool IsUsable(const Inst& inst, const VectorMode& mode, const TranslatorConfig& config);
    bool IsUsable(const Inst& inst) const { return IsUsable(inst, vector_mode, config); }
    std::span<const int> Predecessors(const Block& block) const { return {predecessor_list.data() + block.first_predecessor, block.num_predecessors}; }
    void FindLiveAfter(const Block& block, std::vector<u8>& live_after) const;

    // What an instruction does to the tags
    bool AccessTagsBase(const Inst& inst) const;
    bool IsIndexOfElements(const Inst& inst) const;
    bool AccessUsesTag(const Inst& inst) const;
    /// The register whose tag the destination takes over, with what is added to it, or -1
    int TagSource(const Inst& inst, s32& displacement) const;
    /// carried_out: the condition is known to hold
    void Transfer(const Inst& inst, Tags& tags, bool carried_out) const;
    u16 WantedBefore(const Inst& inst, u16 wanted) const;
    /// All of that, for each instruction of the region, as it is looked at again and again
    struct TagInfo {
        u16 written;
        s8 source;
        bool tags_base, uses_tag, has_base;
        /// A constant is loaded that is used as an address
        bool makes_address;
        s32 displacement;
    };
    const TagInfo& TagInfoOf(const Inst& inst) const { return tag_infos[static_cast<size_t>(&inst - insts.data())]; }
    void FindTagInfos();
    /// The word the instruction loads is one that nothing writes
    bool LoadsConstant(const Inst& inst) const;
    bool IsPairable(const Inst& first, const Inst& second) const;
    /// Whether the two are made as one whatever the base register holds
    bool PairTagsBase(const Inst& first, const Inst& second) const;

    // Emission
    void Emit();
    void EmitBlock(Block& block);
    size_t EmitConditionalRun(size_t index, size_t end, const std::vector<u8>& live_after);
    bool EmitAsSelect(const Inst& inst, u8 live_after);
    void EmitInstruction(const Inst& inst, u8 live_after);
    void EmitTerminator(Block& block, const Inst* terminator, const Inst* compare);
    void EmitDataProcessing(const Inst& inst, u8 live_after);
    void EmitMultiply(const Inst& inst, u8 live_after);
    void EmitMedia(const Inst& inst);
    void EmitLoadStore(const Inst& inst);
    void EmitDual(const Inst& inst);
    void EmitMultiTransfer(const Inst& inst);
    void EmitFpTransfer(const Inst& inst);
    void EmitFpOperation(const Inst& inst, u8 live_after);
    void EmitFpArithmetic(const Inst& inst);
    void EmitFpElement(const Inst& inst);
    void EmitVmsr(const Inst& inst);

    struct Operand {
        bool is_imm = false;
        u32 imm = 0;
        int reg = 0;
        int shift = HLSL;
        int amount = 0;
    };
    Operand GetOperand(const Inst& inst, bool allow_shift, bool allow_rotate, int temp);
    int RegisterOf(const Inst& inst, u8 guest, int temp);
    void EmitAdd(bool sub, bool s, int rd, int rn, const Operand& operand, int temp);
    void EmitLogic(Assembler::Logic op, bool invert, int rd, int rn, const Operand& operand, int temp);
    void EmitOperandToRegister(int rd, const Operand& operand);
    /// N and Z from a value, the carry from the shifter, what else is needed as it was
    void EmitLogicFlags(const Inst& inst, u8 live_after, const std::function<int()>& emit_result);

    static int G(u8 guest);
    void EnsureTagged(u8 guest);
    bool IsTagged(u8 guest) const { return tags.displacement[guest] != Untagged; }
    void RetagStackPointer();
    int FpRegister(u8 s_index) const;
    int ReadS(u8 s_index, int temp);
    int DestinationS(u8 s_index, int temp) const;
    void FinishS(u8 s_index, int host);
    int ReadD(u8 s_index, int temp);
    void WriteD(u8 s_index, int host, int temp);

    void EmitAccess(bool load, int size, bool sign, bool fp, int rt, int rn, s32 offset);
    void EmitAccessIndexed(bool load, int size, bool sign, bool fp, int rt, int rm, int base);
    /// The host register for an access at a distance from a register that is no host address,
    /// or -1
    int FixedBase(const Inst& inst) const;
    void EmitPairAccess(bool load, bool fp, int rt, int rt2, int rn, s32 offset);
    /// Right before an access at a guest address (the lower half of a register, a distance, an
    /// index): nothing as a rule. Of an instruction whose accesses have faulted often, whether
    /// the page is open to it, and if not a jump to where it is carried out with the callbacks,
    /// as if it had faulted.
    void EmitCheck(bool load, int base, s32 offset, int index = -1, int shift = 0);

    void EmitTicks(s32 ticks);
    bool FallsThrough(const Block& block) const;
    bool LeavesLoop(size_t block, int target) const;
    /// To an address in a register, as what the program does there: the host's processor guesses
    /// where a return goes by the calls there have been
    enum class Jump {
        Plain,
        Call,
        Return,
    };
    void EmitIndirect(int target, Jump jump);
    static bool IsReturn(const Inst& inst);
    /// A jump to an address outside, or to a block of the region
    void EmitJump(const Successor& successor);
    /// Where the program is left, with what was paid for something else given back
    Assembler::Label ExitStub(u32 pc, bool flags_aside = false, u32 ticks_back = 0);
    void EmitLinkedJump(u32 pc, bool is_call = false);
    void EmitReturnAddress(u32 pc);
    void EmitConstant(int host, u32 value);
    void EmitPairOf(const Inst& first, const Inst& second);
    bool LeavesFlagsAside(const Inst& inst, u8 live_after) const;
    /// Of a logic operation whose carry something looks at: whether the host's flags come out as
    /// the program's all the same (and no carry is to be put aside)
    static bool CarryComesOut(const Inst& inst, u8 live_after);
    static bool IsMoveShiftedLeft(const Inst& inst);
    /// What the carry out of the shifter is, or the bit of which register
    int ShifterCarry(const Inst& inst, u32& bit) const;
    void PutCarryAside(const Inst& inst, u8 preserved);
    /// The host's C and V become the program's again
    void BringFlagsBack();
    void EmitFlagsBack();
    /// The program's flags go aside (all four, of which N and Z are of no more use)
    void PutFlagsAside();
    void FlagsRedefined();
    bool NeedsCarryAt(const Successor& successor);
    void EmitRelocation(LinkTarget target);
    void NoteReadOnlyWord(u32 address);

    const TranslatorConfig& config;

    // Of the region being translated
    A32::LocationDescriptor location{0, {}, {}};
    VectorMode vector_mode;
    bool default_nan = false;
    std::vector<Inst> insts;
    std::vector<Block> blocks;
    AddressTable block_at;
    AddressTable needed_at;
    AddressTable decoded;
    /// 1: a block begins there, 2: and code outside of the region comes there
    AddressTable leaders;
    std::vector<int> predecessor_list;
    std::vector<TagInfo> tag_infos;
    std::vector<u32> work, work_later;
    Assembler code;
    Region region;
    // (Memory that is used again)
    std::vector<u8> live_after_scratch, aside_scratch, run_scratch;
    std::vector<u16> given_up;
    std::vector<size_t> group, next_member;
    std::vector<int> successor_group, first_member;
    std::vector<s64> amount;
    std::vector<float> frequency, back;
    std::vector<u32> depth;
    Tags tags{};
    /// The host's flags are those of the last floating point comparison, which the state has too
    bool fp_flags_in_host = false;
    /// The host's C and V are not the program's, which are in HOST_CARRY
    bool flags_aside = false;
    /// What is in HOST_CARRY still holds, also where the host's C and V are the program's
    bool carry_valid = false;
    /// Between a conditional run's beginning and end
    bool in_conditional_run = false;
    /// The instruction being emitted is one of those (is_checked), and its first access has not
    /// been made yet
    bool check_access = false;
    /// By index of the instruction: it and the next are made as one, and whether that needs the
    /// base as a host address
    std::vector<u8> paired;
    /// The instruction being emitted has written the stack pointer as a word: it is no host
    /// address any more
    bool sp_written_as_word = false;
    size_t live_after_base = 0;
    size_t instruction_limit = 0;

    struct Stub {
        u32 pc;
        bool flags_aside;
        u32 ticks_back;
        Assembler::Label label;
    };
    std::vector<Stub> stubs;
    struct FarJump {
        u32 pc;
        bool flags_aside;
        u32 ticks_back;
        Assembler::Label label;
        /// A conditional branch back that is seldom taken (LeavesLoop), taken: the time is looked
        /// at first, and with none left the program is left at pc (exit_flags_aside: how the
        /// flags are kept there)
        bool look = false;
        bool exit_flags_aside = false;
        /// Then on to a block of the region (paying this first), not out of it
        bool inside = false;
        u32 pay = 0;
        Assembler::Label block_label{};
    };
    std::vector<FarJump> far_jumps;
    struct IndirectStub {
        int target;
        Assembler::Label miss, thumb;
    };
    std::vector<IndirectStub> indirect_stubs;
    /// Where an access is made that has been found not to be open, and that access
    struct AccessStub {
        Assembler::Label label, access;
    };
    std::vector<AccessStub> access_stubs;
    /// Where the program goes on in another floating point mode: after which instruction
    struct ModeStub {
        u32 pc;
        u32 ticks_back;
        Assembler::Label label;
    };
    std::vector<ModeStub> mode_stubs;
    struct PendingLink {
        u32 offset;
        u32 pc;
        bool is_call;
    };
    std::vector<PendingLink> pending_links;
};

}  // namespace Dynarmic::Backend::Arm64::Direct
