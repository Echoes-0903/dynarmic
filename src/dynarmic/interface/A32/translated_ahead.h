/* This file is part of the dynarmic project.
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace Dynarmic {
namespace A32 {

/**
 * A program's code, translated before it is run: on a thread of the embedder's, while the JITs run
 * on theirs. For code the JITs translate directly (UserConfig::translate_directly).
 *
 * A translation is made from a copy of the program's memory and depends on nothing else: not on
 * which emulated core will run it and not on where its code will be put. A JIT that needs code
 * looks here first, and takes what it finds if the program's memory holds what the translation was
 * made from, so a translation of something else, or of what was there once, does no harm.
 *
 * It may outlive the JITs: one that is made anew, as when a save state is loaded, finds everything
 * that was translated for the one before.
 */
class TranslatedAhead final {
public:
    TranslatedAhead();
    ~TranslatedAhead();
    TranslatedAhead(const TranslatedAhead&) = delete;
    TranslatedAhead& operator=(const TranslatedAhead&) = delete;

    /// The copy of the program's memory a translation is made from
    class Memory {
    public:
        virtual ~Memory() = default;
        /// The word at a multiple of four, if it is part of the copy
        virtual std::optional<std::uint32_t> Read(std::uint32_t vaddr) = 0;
        /// See UserCallbacks::IsReadOnlyMemory
        virtual bool IsReadOnly(std::uint32_t vaddr) = 0;
        /// See UserCallbacks::GetTicksForCode
        virtual std::uint64_t GetTicksForCode(std::uint32_t vaddr, std::uint32_t instruction) = 0;
    };

    /// Whether a JIT was made that takes translations. Before that nothing can be translated.
    bool IsReady() const;

    struct Translation {
        /// There was no translation yet, and there is now
        bool made = false;
        std::size_t instructions = 0;
        std::size_t host_bytes = 0;
        /// The program's code it was made from: first address and the one after the last
        std::vector<std::pair<std::uint32_t, std::uint32_t>> code;
    };

    /// Translates from a location on (see Jit::BlockLocation) if that was not done yet. To be
    /// called by one thread at a time.
    Translation Translate(std::uint64_t location, Memory& memory);

    /// Where the code that begins there (or that this is part of) goes that is not part of it
    std::vector<std::uint32_t> LeadsTo(std::uint64_t location) const;

    /// Forgets everything
    void Clear();

    struct Statistics {
        std::size_t regions = 0;
        std::size_t locations = 0;
        std::size_t host_bytes = 0;
        /// What the JITs have asked for: found, found but not what is in memory, not found
        std::size_t taken = 0;
        std::size_t stale = 0;
        std::size_t missed = 0;
        /// Not found, and nothing that is translated directly
        std::size_t refused = 0;
        /// Not asked for but taken along, as what was asked for leads to it
        std::size_t along = 0;
        /// Accesses that have faulted, instructions that look at whether a page is open since,
        /// and accesses that were found not to be
        std::size_t faults = 0;
        std::size_t checked = 0;
        std::size_t not_open = 0;
        /// The time the JITs took for putting what they found into their code, and for
        /// translating themselves
        std::uint64_t placing_ns = 0;
        std::uint64_t translating_ns = 0;
    };
    Statistics GetStatistics() const;

    struct Impl;
    Impl& GetImpl() { return *impl; }

private:
    std::unique_ptr<Impl> impl;
};

}  // namespace A32
}  // namespace Dynarmic
