/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <bitset>
#include <mutex>
#include <span>

#include <mcl/stdint.hpp>
#include <oaknut/code_block.hpp>

namespace Dynarmic::Backend::Arm64 {

/// Memory for code that is, if it is wanted and there is room, below 4 GiB of the host's
/// address space: a place in it is a 32-bit number.
class CodeMemory : public oaknut::CodeBlock {
public:
    CodeMemory(size_t size, bool low);
    bool IsLow() const;

    /// These words are code that has changed
    static void InvalidateWords(std::span<u32* const> words);
};

/// For each address of the guest's the place of the code to run there, as a 32-bit host address:
/// a jump to an address in a register is one load and one jump. Every byte has an entry of its
/// own, also those no ARM instruction is at: an address with one of the low bits set, Thumb code
/// or nothing that makes sense, is told apart without being looked at. The table is 16 GiB of
/// the host's address space, of which only what is looked at gets memory, 64 KiB at a time: the
/// rest faults, and whoever handles the fault calls Populate and has the load made again. What
/// has no code yet holds the place of the code that sees to it (`missing`).
class EntryTable {
public:
    EntryTable();
    ~EntryTable();
    EntryTable(const EntryTable&) = delete;
    EntryTable& operator=(const EntryTable&) = delete;

    bool IsValid() const { return memory != nullptr; }
    const void* Base() const { return memory; }
    /// To be said before anything else
    void SetMissing(u32 entry) { missing = entry; }

    void Populate(u32 address);
    void Set(u32 address, u32 entry);
    void Reset(u32 address);
    void Clear();

    /// From any thread: every look into it faults until it is opened again, which anything that
    /// is done to it does too
    void Close();
    /// Whether it was closed
    bool Open();

private:
    static constexpr size_t SIZE = size_t{1} << 34;
    /// Addresses of the guest's
    static constexpr size_t CHUNK_BITS = 14;
    static constexpr size_t CHUNK_ENTRIES = size_t{1} << CHUNK_BITS;

    u32* EntryOf(u32 address) const { return memory + address; }
    void Fill(size_t chunk);
    void PopulateLocked(u32 address);
    bool OpenLocked();

    std::mutex mutex;
    bool closed = false;

    u32* memory = nullptr;
    u32 missing = 0;
    std::bitset<(size_t{1} << (32 - CHUNK_BITS))> populated;
};

}  // namespace Dynarmic::Backend::Arm64
