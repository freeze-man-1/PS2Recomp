#ifndef PS2_VU1_THREAD_H
#define PS2_VU1_THREAD_H

// VU1 thread: VIF1 and GIF (PATH3) DMA transfers, the VU1 programs they start and the GS packets those send run on a
// thread of their own, in kick order, the way VU1 runs beside the EE on a PS2. PS2X_VU1_THREAD=0 turns it off.
//
// A kick copies the bytes it would send and completes at once, as before (CHCR, D_STAT and the DMAC handlers do not
// wait). The game thread waits for the VU1 thread only before it touches state that thread owns: VIF1 and GIF
// registers and FIFOs, VU1 memory, GS privileged registers, the GS through HLE calls, the PATH3 mask, the GIF
// arbiter; and before save states. Pictures stay the same: everything the GS gets arrives in the same order.
//
// Not included by ps2_runtime.h on purpose: the recompiled game code does not need it.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <utility>
#include <vector>

class PS2Memory;

namespace ps2x::vu1thread
{
    // Why the game thread waited (PS2X_VU1_THREAD_STATS=1 counts them).
    enum class Wait : uint8_t
    {
        GsPriv,     // GS privileged register (CSR, DISPFB, ...)
        VifGifReg,  // VIF1 / GIF register or FIFO
        Vu1Mem,     // VU1 micro or data memory through the EE's address space
        Direct,     // a GIF packet or VIF1 data sent from the game thread itself
        NativeGif,  // a native GIF upload/packed chain (writes the GS directly)
        Hle,        // an HLE call that reads or writes the GS
        Halt,       // VU1 D/T halt enabled: the programs must report to the EE, so they run on the game thread
        SaveState,
        Reset,
        Full,       // the queue held too many bytes
        Count
    };

    struct Item
    {
        // 0: GIF PATH3 packet bytes, 1: VIF1 data, 2: calls[offset], 3: display write calls[offset],
        // 4: GIF PATH3 packet in owned[offset]
        uint8_t kind = 0u;
        uint32_t offset = 0u;
        uint32_t size = 0u;
    };
    // Grows without zero-filling: every byte added is copied in right after (appendSegments), and the batches carry
    // ~300 MB/s in a busy 3D scene, so a zero fill doubled the game thread's writes.
    template <typename T>
    struct NoInitAllocator : std::allocator<T>
    {
        template <typename U>
        struct rebind
        {
            using other = NoInitAllocator<U>;
        };
        NoInitAllocator() = default;
        template <typename U>
        NoInitAllocator(const NoInitAllocator<U> &) noexcept {}
        template <typename U>
        void construct(U *p) noexcept { ::new (static_cast<void *>(p)) U; }
        template <typename U, typename... Args>
        void construct(U *p, Args &&...args) { ::new (static_cast<void *>(p)) U(std::forward<Args>(args)...); }
    };

    struct Batch
    {
        std::vector<uint8_t, NoInitAllocator<uint8_t>> bytes;
        std::vector<Item> items;
        std::vector<std::function<void()>> calls;
        // GIF chains in buffers of their own: one sent while PATH3 is masked becomes the masked queue by a swap
        // (ps2x::vu1thread::queueMaskedPath3) instead of a copy. Slots keep their capacity; mutable as run() swaps them.
        mutable std::vector<std::vector<uint8_t>> owned;
        size_t ownedUsed = 0u;
        size_t ownedBytes = 0u;
        void add(uint8_t kind, const uint8_t *data, uint32_t size);
        // A cleared owned buffer for a new kind-4 item; its index is ownedUsed - 1.
        std::vector<uint8_t> &takeOwned()
        {
            if (ownedUsed == owned.size())
                owned.emplace_back();
            std::vector<uint8_t> &buf = owned[ownedUsed++];
            buf.clear();
            return buf;
        }
        size_t queuedSize() const { return bytes.size() + ownedBytes; }
        void clear()
        {
            bytes.clear();
            items.clear();
            calls.clear();
            ownedUsed = 0u;
            ownedBytes = 0u;
        }
    };

    // True when nothing handed to the thread is still queued or running (game thread).
    bool idle();
    // Batches handed over and not finished yet (PS2X_FRAME_TRACE).
    uint64_t backlog();

    // What decides VIF1 command lengths and the PATH3 mask, followed on the game thread as batches are queued, so
    // GIF_STAT's M3P bit can be answered without waiting: it is the value once everything queued has run.
    struct Vif1Walk
    {
        uint32_t cycle = 0u;           // VIF1 CYCLE (STCYCL): UNPACK lengths
        uint32_t pendingImageQwc = 0u; // IMAGE data of a DIRECT still to come
        bool path3Masked = false;
    };
    // Follows `size` bytes of VIF1 data exactly as PS2Memory::processVIF1Segments() reads them (ps2_vif1_interpreter.cpp).
    void walkVif1(Vif1Walk &walk, const uint8_t *data, uint32_t size);

    // VU1 thread, ps2_memory.cpp: when PATH3 is masked and nothing waits in its queue, `packet` becomes the queue (swapped,
    // not copied; `packet` gets the old queue's storage) and true is returned; otherwise nothing changes.
    bool queueMaskedPath3(PS2Memory &memory, std::vector<uint8_t> &packet);

    // Whether transfers go to the thread (decided once from the environment).
    bool enabled();
    // True on the VU1 thread itself.
    bool onWorker();
    // Waits until every batch handed over so far has run. No-op on the VU1 thread and when nothing is queued.
    // Returns whether it had to wait.
    bool sync(Wait why);
    // Runs `fn` on the VU1 thread after everything queued so far, and returns at once with its place in the queue
    // (0 when it ran here: thread off, a D/T halt enabled, or called on the thread itself).
    uint64_t post(PS2Memory &memory, std::function<void()> fn);
    // post() with the item kind (2: a call, 3: a display register write, see postDisplay()).
    uint64_t postCall(PS2Memory &memory, std::function<void()> fn, uint8_t kind);
    // Waits until the queue has run up to `seq` (a post() result). Returns whether it had to wait.
    bool waitFor(uint64_t seq, Wait why);
    // The display flip (sceGsPutDispEnv / sceGsSwapDBuff) is posted behind the frame's drawing instead of waiting for
    // it, and the game thread waits only for the flip before (at most one frame in flight); GS CSR reads do not wait
    // (the game polls CSR for FIELD, which the game thread sets itself; on a PS2 the EE never waits on a CSR read
    // either). PS2X_VU1_FLIP_SYNC=1: both wait for everything queued, as before.
    bool asyncFlip();
    // A display register write (asyncFlip): posted; a flip (DISPFB, or sceGsPutDispEnv) first waits for the last flip
    // of an earlier vertical blank, so the game thread is at most one frame ahead of the drawing.
    void postDisplay(PS2Memory &memory, std::function<void()> fn, bool flip);
    bool csrReadWaits();
    // PS2X_VU1_THREAD_STATS: which I/O register made the game thread wait.
    void noteRegister(uint32_t address, bool write);
    // A batch to fill on the game thread; give it back with submit() (or release() if it stayed empty).
    Batch *acquire();
    void release(Batch *batch);
    // Queues a filled batch for `memory`. Runs it on the calling thread instead when the async predicate says no.
    void submit(PS2Memory &memory, Batch *batch);
    // Runs one batch: what processPendingTransfers() did with these transfers before.
    void run(PS2Memory &memory, const Batch &batch);
    // False while VU1 programs must run on the game thread (the runtime: an enabled D/T halt).
    void setAsyncPredicate(std::function<bool()> fn);
    // Drains and joins the thread (runtime shutdown).
    void shutdown();
}

#endif
