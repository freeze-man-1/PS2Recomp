#pragma once
// Vectors whose resize() leaves new elements uninitialised, for buffers the caller writes in full right after
// (texture decodes, skinning records): std::vector zero-fills them first, ~2% of the GS thread in a battle.

#include <cstdint>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace ps2x
{
    template <class T>
    struct NoInit : std::allocator<T>
    {
        template <class U>
        struct rebind
        {
            using other = NoInit<U>;
        };
        NoInit() = default;
        template <class U>
        NoInit(const NoInit<U> &) noexcept {}
        template <class U>
        void construct(U *p) noexcept { ::new (static_cast<void *>(p)) U; }
        template <class U, class... A>
        void construct(U *p, A &&...a) { ::new (static_cast<void *>(p)) U(std::forward<A>(a)...); }
    };
}

using GSWords = std::vector<uint32_t, ps2x::NoInit<uint32_t>>;
using GSBytes = std::vector<uint8_t, ps2x::NoInit<uint8_t>>;
