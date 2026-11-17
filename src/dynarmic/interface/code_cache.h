/* This file is part of the dynarmic project.
 * Copyright (c) 2026 MerryMage
 * SPDX-License-Identifier: 0BSD
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace Dynarmic {

/**
 * Keeps translated blocks of host code, so that guest code that was translated before does not
 * have to be translated again: after the JIT was created anew, or in a later run of the
 * program if the embedder keeps the blocks on disk.
 *
 * The JIT decides what a stored block looks like. It keeps the guest code a block was made from
 * with it and only takes a block back while the guest memory still holds that code, so several
 * blocks may be stored for one location.
 *
 * The embedder is responsible for not handing back blocks that were stored by a JIT with
 * another configuration or by another build of the library.
 */
class CodeCache {
public:
    virtual ~CodeCache() = default;

    /// Returns one of the blocks stored for the location, the most recent one first, or an
    /// empty span when there is no block with that index. The span has to stay valid until the
    /// next call to this object.
    virtual std::span<const std::byte> Lookup(std::uint64_t location, std::size_t index) = 0;

    /// Stores a block for the location, in addition to those already stored for it.
    virtual void Store(std::uint64_t location, std::span<const std::byte> block) = 0;

    /// Host pointers that the embedder hands out for use in translated code (through
    /// coprocessor callbacks) do not have the same value in another run. These give such a
    /// pointer an identifier that keeps its meaning, and return the pointer for one. A block
    /// with a pointer that has no identifier is not stored.
    virtual std::optional<std::uint64_t> PointerToId(std::uint64_t pointer) = 0;
    virtual std::optional<std::uint64_t> IdToPointer(std::uint64_t id) = 0;
};

}  // namespace Dynarmic
