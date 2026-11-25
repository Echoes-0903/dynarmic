/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#include "dynarmic/backend/arm64/entry_table.h"

#include <algorithm>

#if defined(__linux__)
#    include <sys/mman.h>
#endif

namespace Dynarmic::Backend::Arm64 {

#if defined(__linux__)

CodeMemory::CodeMemory(size_t size, bool low)
        : oaknut::CodeBlock(size) {
    if (!low) {
        return;
    }
    constexpr u64 STEP = 32 * 1024 * 1024;
    constexpr u64 TOP = u64{1} << 32;
    for (u64 at = (TOP - size) & ~(STEP - 1); at >= 0x40000000; at -= STEP) {
        // Asked for as a wish: where it is not granted the memory is somewhere else
        void* const place = reinterpret_cast<void*>(at);
        void* const memory = mmap(place, size, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
        if (memory == MAP_FAILED) {
            return;
        }
        if (memory == place) {
            munmap(m_memory, m_size);
            m_memory = static_cast<std::uint32_t*>(memory);
            return;
        }
        munmap(memory, size);
    }
}

EntryTable::EntryTable() {
    void* const reserved = mmap(nullptr, SIZE, PROT_NONE, MAP_ANONYMOUS | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
    if (reserved != MAP_FAILED) {
        memory = static_cast<u32*>(reserved);
    }
}

EntryTable::~EntryTable() {
    if (memory) {
        munmap(memory, SIZE);
    }
}

void EntryTable::PopulateLocked(u32 address) {
    const size_t chunk = address >> CHUNK_BITS;
    if (populated[chunk]) {
        return;
    }
    mprotect(memory + (chunk << CHUNK_BITS), CHUNK_ENTRIES * sizeof(u32), PROT_READ | PROT_WRITE);
    populated[chunk] = true;
    Fill(chunk);
}

void EntryTable::Close() {
    std::scoped_lock lock{mutex};
    if (memory && !closed) {
        mprotect(memory, SIZE, PROT_NONE);
        closed = true;
    }
}

bool EntryTable::OpenLocked() {
    if (!closed) {
        return false;
    }
    closed = false;
    for (size_t chunk = 0; chunk < populated.size();) {
        if (!populated[chunk]) {
            chunk++;
            continue;
        }
        size_t end = chunk + 1;
        while (end < populated.size() && populated[end]) {
            end++;
        }
        mprotect(memory + (chunk << CHUNK_BITS), (end - chunk) * CHUNK_ENTRIES * sizeof(u32), PROT_READ | PROT_WRITE);
        chunk = end;
    }
    return true;
}

#else

CodeMemory::CodeMemory(size_t size, bool)
        : oaknut::CodeBlock(size) {}

EntryTable::EntryTable() = default;

EntryTable::~EntryTable() = default;

void EntryTable::PopulateLocked(u32) {}

void EntryTable::Close() {}

bool EntryTable::OpenLocked() { return false; }

#endif

void CodeMemory::InvalidateWords(std::span<u32* const> words) {
    if (words.empty()) {
        return;
    }
#if defined(__aarch64__) && defined(__linux__)
    // As __clear_cache does it, but with the waiting done once for all of them
    u64 cache_type;
    asm("mrs %0, ctr_el0" : "=r"(cache_type));
    const bool clean_not_needed = (cache_type >> 28) & 1;
    const bool invalidate_not_needed = (cache_type >> 29) & 1;
    if (!clean_not_needed) {
        for (u32* const word : words) {
            asm volatile("dc cvau, %0" : : "r"(word) : "memory");
        }
    }
    asm volatile("dsb ish" : : : "memory");
    if (!invalidate_not_needed) {
        for (u32* const word : words) {
            asm volatile("ic ivau, %0" : : "r"(word) : "memory");
        }
        asm volatile("dsb ish" : : : "memory");
    }
    asm volatile("isb" : : : "memory");
#else
    for (u32* const word : words) {
        __builtin___clear_cache(reinterpret_cast<char*>(word), reinterpret_cast<char*>(word + 1));
    }
#endif
}

bool CodeMemory::IsLow() const {
    return reinterpret_cast<u64>(m_memory) + m_size <= u64{1} << 32;
}

void EntryTable::Fill(size_t chunk) {
    u32* const entries = memory + (chunk << CHUNK_BITS);
    std::fill(entries, entries + CHUNK_ENTRIES, missing);
}

void EntryTable::Populate(u32 address) {
    std::scoped_lock lock{mutex};
    OpenLocked();
    PopulateLocked(address);
}

bool EntryTable::Open() {
    std::scoped_lock lock{mutex};
    return OpenLocked();
}

void EntryTable::Set(u32 address, u32 entry) {
    std::scoped_lock lock{mutex};
    OpenLocked();
    PopulateLocked(address);
    *EntryOf(address) = entry;
}

void EntryTable::Reset(u32 address) {
    std::scoped_lock lock{mutex};
    OpenLocked();
    if (populated[address >> CHUNK_BITS]) {
        *EntryOf(address) = missing;
    }
}

void EntryTable::Clear() {
    std::scoped_lock lock{mutex};
    OpenLocked();
    for (size_t chunk = 0; chunk < populated.size(); chunk++) {
        if (populated[chunk]) {
            Fill(chunk);
        }
    }
}

}  // namespace Dynarmic::Backend::Arm64
