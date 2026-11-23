/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */
#pragma once

#include <mcl/stdint.hpp>

#include "dynarmic/interface/A32/arch_version.h"

namespace Dynarmic::IR {
class Block;
}  // namespace Dynarmic::IR

namespace Dynarmic::A32 {

class LocationDescriptor;
struct TranslateCallbacks;

struct TranslationOptions {
    ArchVersion arch_version;

    /// This changes what IR we emit when we translate an unpredictable instruction.
    /// If this is false, the ExceptionRaised IR instruction is emitted.
    /// If this is true, we define some behaviour for some instructions.
    bool define_unpredictable_behaviour = false;

    /// This changes what IR we emit when we translate a hint instruction.
    /// If this is false, we treat the instruction as a NOP.
    /// If this is true, we emit an ExceptionRaised instruction.
    bool hook_hint_instructions = true;

    /// A conditional branch that follows other instructions ends their block with a terminal
    /// that tests the condition, instead of ending it before the branch and standing in a
    /// block of its own.
    bool fold_conditional_branches = false;

    /// A conditional instruction that follows other instructions stays in their block: its
    /// code is skipped where the condition does not hold (IREmitter::CondBegin). Without it
    /// the block ends before the instruction, which then begins a block of its own.
    bool conditional_instructions_in_blocks = false;

    /// A conditional branch ahead does not end the block: where it is taken the block is left
    /// through a way out of its own (IREmitter::CondExit), where it is not the block goes on
    /// with what follows the branch.
    bool side_exits = false;

    /// A jump whose target is known does not end the block where the block can go on there:
    /// a branch ahead that is always taken, a call, and the return of a routine that was
    /// called from within the block and has left the link register alone. The block is then
    /// made of several stretches of guest code (IR::Block::Stretches).
    bool follow_jumps = false;
};

/**
 * This function translates instructions in memory into our intermediate representation.
 * @param descriptor The starting location of the basic block. Includes information like PC, Thumb state, &c.
 * @param tcb The callbacks we should use to read emulated memory.
 * @param options Configures how certain instructions are translated.
 * @return A translated basic block in the intermediate representation.
 */
IR::Block Translate(LocationDescriptor descriptor, TranslateCallbacks* tcb, const TranslationOptions& options);

/**
 * This function translates a single provided instruction into our intermediate representation.
 * @param block The block to append the IR for the instruction to.
 * @param descriptor The location of the instruction. Includes information like PC, Thumb state, &c.
 * @param instruction The instruction to translate.
 * @return The translated instruction translated to the intermediate representation.
 */
bool TranslateSingleInstruction(IR::Block& block, LocationDescriptor descriptor, u32 instruction);

/**
 * Builds the tables the translator decodes instructions with. It otherwise builds each on its
 * first use, which for the ARM table takes around a tenth of a second on a phone: in the middle
 * of whatever runs when the first block is translated. Safe to call from any thread, any number
 * of times.
 */
void PrepareTranslator();

}  // namespace Dynarmic::A32
