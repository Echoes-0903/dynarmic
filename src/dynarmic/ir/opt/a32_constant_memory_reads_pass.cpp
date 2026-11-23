/* This file is part of the dynarmic project.
 * Copyright (c) 2016 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#include <algorithm>

#include "dynarmic/interface/A32/config.h"
#include "dynarmic/ir/basic_block.h"
#include "dynarmic/ir/opcodes.h"
#include "dynarmic/ir/opt/passes.h"

namespace Dynarmic::Optimization {

/// A load of a word from an address that is known here, in memory the embedder says nothing
/// writes (a constant a compiler put next to the code: one guest instruction in twenty-five
/// of those that run in a game), becomes the word itself. The block then depends on that word
/// as it depends on its code, and says so (IR::Block::ConstantWords): a block is thrown away
/// when the word is patched, and a stored one is used only where the word is as it was.
///
/// Only whole words at addresses that are multiples of four: that is what such constants are,
/// and what the bookkeeping of a block is kept in. Loads of other sizes are left as they are.
void A32ConstantMemoryReads(IR::Block& block, A32::UserCallbacks* cb) {
    for (auto& inst : block) {
        if (inst.GetOpcode() != IR::Opcode::A32ReadMemory32 || !inst.AreAllArgsImmediates()) {
            continue;
        }
        const u32 vaddr = inst.GetArg(1).GetU32();
        if ((vaddr & 3) != 0 || !cb->IsReadOnlyMemory(vaddr)) {
            continue;
        }
        const u32 value_from_memory = cb->MemoryRead32(vaddr);
        inst.ReplaceUsesWith(IR::Value{value_from_memory});
        std::vector<u32>& words = block.ConstantWords();
        if (std::find(words.begin(), words.end(), vaddr) == words.end()) {
            words.push_back(vaddr);
        }
    }
}

}  // namespace Dynarmic::Optimization
