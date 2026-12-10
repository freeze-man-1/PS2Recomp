// VU1 thread: see include/runtime/ps2_vu1_thread.h.
#include "runtime/ps2_vu1_thread.h"
#include "runtime/ps2_memory.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "ThreadNaming.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

namespace ps2x
{
    void startThreadProfiler(const char *thread); // thread_profiler.cpp
}

namespace ps2x::perf
{
    // PS2X_FRAME_TRACE=1 (EeScheduler.cpp prints them once per vertical blank).
    bool frameTrace();
    extern std::atomic<uint64_t> traceFlipPosts, traceFlipApplies, traceVu1BusyNs, traceFlipWaitNs;
}

namespace ps2x::vu1thread
{
    namespace
    {
        // The game may queue this much before it waits: a few frames of a busy scene.
        constexpr size_t kMaxQueuedBytes = 48u << 20;

        const char *const kWaitNames[] = {"gs-priv", "vif/gif-reg", "vu1-mem", "direct", "native-gif", "hle", "halt",
                                          "savestate", "reset", "full"};
        static_assert(sizeof(kWaitNames) / sizeof(kWaitNames[0]) == static_cast<size_t>(Wait::Count));

        uint64_t nowNs()
        {
            return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                             std::chrono::steady_clock::now().time_since_epoch())
                                             .count());
        }

        struct Job
        {
            PS2Memory *memory;
            Batch *batch;
        };

        struct State
        {
            std::mutex mutex;
            std::condition_variable work; // the VU1 thread waits for a batch
            std::condition_variable done; // the game thread waits for the queue to empty
            std::deque<Job> queue;
            std::vector<Batch *> spare;
            std::thread thread;
            bool started = false;
            bool quit = false;
            size_t queuedBytes = 0u;
            std::atomic<uint64_t> submitted{0};
            std::atomic<uint64_t> completed{0};
            uint32_t seqWaiters = 0u; // game thread in waitFor() (under mutex)
            std::function<bool()> asyncOk;

            // PS2X_VU1_THREAD_STATS=1
            bool stats = false;
            uint64_t statStart = 0u;
            uint64_t statBatches = 0u;
            uint64_t statBytes = 0u;
            uint64_t statWaits[static_cast<size_t>(Wait::Count)] = {};
            uint64_t statWaitNs[static_cast<size_t>(Wait::Count)] = {};
            uint64_t statFastSyncs = 0u;
            std::atomic<uint64_t> statBusyNs{0};
            uint32_t statRegAddr[8] = {};
            uint32_t statRegCount[8] = {};
        };

        // Never destroyed: the thread may still sleep in it while the process exits.
        State &state()
        {
            static State *s = new State;
            return *s;
        }

        thread_local bool t_onWorker = false;

        // Display register writes queued by postDisplay() (asyncFlip). The VU1 thread holds a vertical blank's writes
        // back until the group is complete (something else runs, or a write of a later blank comes), then applies them
        // together: a present never sees half of them. This game shows each frame through both circuits blended, the
        // second one line lower; sceGsPutDispEnv sets both to that line, then DISPFB1 and DISPLAY1 are written. A
        // present in between showed the picture half a line lower for a frame ("wobble" on the web).
        std::mutex g_dispMutex;
        std::vector<std::function<void()>> g_dispPending; // under g_dispMutex
        uint64_t g_dispTick = 0u;                         // the vertical blank they were written in
        std::atomic<bool> g_dispHasPending{false};

        void applyPendingDisplayLocked()
        {
            if (!g_dispPending.empty())
                ps2x::perf::traceFlipApplies.fetch_add(1u, std::memory_order_relaxed);
            for (std::function<void()> &fn : g_dispPending)
                fn();
            g_dispPending.clear();
            g_dispHasPending.store(false, std::memory_order_relaxed);
        }

        void applyPendingDisplay()
        {
            if (!g_dispHasPending.load(std::memory_order_acquire))
                return;
            std::lock_guard<std::mutex> lock(g_dispMutex);
            applyPendingDisplayLocked();
        }

        void deferDisplay(uint64_t tick, std::function<void()> &fn)
        {
            std::lock_guard<std::mutex> lock(g_dispMutex);
            if (!t_onWorker)
            {
                // Run here (thread off or halted): nothing is held back.
                applyPendingDisplayLocked();
                fn();
                return;
            }
            if (!g_dispPending.empty() && g_dispTick != tick)
                applyPendingDisplayLocked();
            g_dispTick = tick;
            g_dispPending.push_back(std::move(fn));
            g_dispHasPending.store(true, std::memory_order_release);
        }

        void workerMain()
        {
            t_onWorker = true;
            ThreadNaming::SetCurrentThreadName("VU1Thread");
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
            ps2x::startThreadProfiler("vu1"); // PS2X_PROFILE=1 PS2X_PROFILE_THREAD=vu1
#endif
            State &s = state();
            std::unique_lock<std::mutex> lock(s.mutex);
            for (;;)
            {
                s.work.wait(lock, [&] { return s.quit || !s.queue.empty(); });
                if (s.queue.empty())
                    break; // quit, and everything ran
                const Job job = s.queue.front();
                s.queue.pop_front();
                lock.unlock();

                static const bool s_trace = ps2x::perf::frameTrace();
                const uint64_t t0 = s.stats || s_trace ? nowNs() : 0u;
                run(*job.memory, *job.batch);
                if (s.stats || s_trace)
                {
                    const uint64_t ns = nowNs() - t0;
                    if (s.stats)
                        s.statBusyNs.fetch_add(ns, std::memory_order_relaxed);
                    ps2x::perf::traceVu1BusyNs.fetch_add(ns, std::memory_order_relaxed);
                }

                lock.lock();
                s.queuedBytes -= job.batch->queuedSize();
                job.batch->clear();
                s.spare.push_back(job.batch);
                s.completed.fetch_add(1u, std::memory_order_release);
                if (s.seqWaiters != 0u || s.completed.load(std::memory_order_relaxed) == s.submitted.load(std::memory_order_relaxed))
                    s.done.notify_all();
            }
        }

        void report(State &s, uint64_t now)
        {
            const double secs = static_cast<double>(now - s.statStart) / 1e9;
            std::fprintf(stderr, "[vu1thread] %.1fs: %llu batches (%.0f/s) %.1f MB/s, thread busy %.0f%%, fast syncs %llu;",
                         secs, static_cast<unsigned long long>(s.statBatches), static_cast<double>(s.statBatches) / secs,
                         static_cast<double>(s.statBytes) / secs / 1e6,
                         100.0 * static_cast<double>(s.statBusyNs.exchange(0u)) / 1e9 / secs,
                         static_cast<unsigned long long>(s.statFastSyncs));
            for (size_t i = 0; i < static_cast<size_t>(Wait::Count); ++i)
                if (s.statWaits[i] != 0u)
                    std::fprintf(stderr, " %s %llu (%.1f ms)", kWaitNames[i], static_cast<unsigned long long>(s.statWaits[i]),
                                 static_cast<double>(s.statWaitNs[i]) / 1e6);
            for (size_t i = 0; i < 8u && s.statRegCount[i] != 0u; ++i)
                std::fprintf(stderr, " %s%08x:%u", (s.statRegAddr[i] & 1u) ? "w" : "r", s.statRegAddr[i] & ~1u, s.statRegCount[i]);
            std::fprintf(stderr, "\n");
            std::memset(s.statRegAddr, 0, sizeof(s.statRegAddr));
            std::memset(s.statRegCount, 0, sizeof(s.statRegCount));
            s.statStart = now;
            s.statBatches = s.statBytes = s.statFastSyncs = 0u;
            std::memset(s.statWaits, 0, sizeof(s.statWaits));
            std::memset(s.statWaitNs, 0, sizeof(s.statWaitNs));
        }
    }

    void Batch::add(uint8_t kind, const uint8_t *data, uint32_t size)
    {
        Item item;
        item.kind = kind;
        item.offset = static_cast<uint32_t>(bytes.size());
        item.size = size;
        bytes.insert(bytes.end(), data, data + size);
        items.push_back(item);
    }

    bool enabled()
    {
        static const bool on = []
        {
            const char *v = std::getenv("PS2X_VU1_THREAD");
            if (v && std::strcmp(v, "0") == 0)
                return false;
            // Without the GS command thread the GPU backend draws on the one thread that first called it: the GS
            // must then be fed from the game thread alone.
            const char *gsThread = std::getenv("PS2X_GS_THREAD");
            if (gsThread && std::strcmp(gsThread, "0") == 0)
                return false;
            return true;
        }();
        return on;
    }

    bool onWorker() { return t_onWorker; }

    uint64_t backlog()
    {
        State &s = state();
        return s.submitted.load(std::memory_order_relaxed) - s.completed.load(std::memory_order_acquire);
    }

    bool idle()
    {
        State &s = state();
        return s.completed.load(std::memory_order_acquire) == s.submitted.load(std::memory_order_relaxed);
    }

    void noteRegister(uint32_t address, bool write)
    {
        State &s = state();
        if (!s.stats)
            return;
        const uint32_t key = (address & ~1u) | (write ? 1u : 0u);
        for (size_t i = 0; i < 8u; ++i)
            if (s.statRegCount[i] == 0u || s.statRegAddr[i] == key)
            {
                s.statRegAddr[i] = key;
                ++s.statRegCount[i];
                return;
            }
    }

    bool sync(Wait why)
    {
        if (t_onWorker)
            return false;
        State &s = state();
        if (s.completed.load(std::memory_order_acquire) == s.submitted.load(std::memory_order_relaxed))
        {
            if (s.stats)
                ++s.statFastSyncs;
            applyPendingDisplay(); // everything ran: the registers are what the game wrote
            return false;
        }
        const uint64_t t0 = s.stats ? nowNs() : 0u;
        {
            std::unique_lock<std::mutex> lock(s.mutex);
            s.done.wait(lock, [&] { return s.completed.load(std::memory_order_relaxed) == s.submitted.load(std::memory_order_relaxed); });
        }
        applyPendingDisplay();
        if (s.stats)
        {
            ++s.statWaits[static_cast<size_t>(why)];
            s.statWaitNs[static_cast<size_t>(why)] += nowNs() - t0;
        }
        return true;
    }

    bool asyncFlip()
    {
        static const bool on = []
        {
            const char *e = std::getenv("PS2X_VU1_FLIP_SYNC");
            return enabled() && !(e && *e == '1');
        }();
        return on;
    }

    bool csrReadWaits() { return !asyncFlip(); }

    void postDisplay(PS2Memory &memory, std::function<void()> fn, bool flip)
    {
        // Game thread only. A flip waits for the last flip of an earlier vertical blank; the display writes after it
        // in the same blank (this game: sceGsPutDispEnv sets both circuits, then writes DISPFB1 and DISPLAY1) are part
        // of the same flip and do not wait. Waiting there let the VU1 thread show the half-done registers for as long
        // as the game thread took to wake up (on the web, milliseconds: the picture jumped half a line, "wobble").
        static uint64_t s_lastFlip = 0u;
        static uint64_t s_lastFlipTick = ~0ull;
        static uint64_t s_flipBefore = 0u; // the last flip posted in an earlier vertical blank
        const uint64_t tick = memory.gs().vsyncTick.load(std::memory_order_relaxed);
        if (flip)
        {
            if (tick != s_lastFlipTick)
            {
                s_flipBefore = s_lastFlip;
                ps2x::perf::traceFlipPosts.fetch_add(1u, std::memory_order_relaxed);
            }
            static const bool s_trace = ps2x::perf::frameTrace();
            const uint64_t t0 = s_trace ? nowNs() : 0u;
            waitFor(s_flipBefore, Wait::GsPriv);
            if (s_trace)
                ps2x::perf::traceFlipWaitNs.fetch_add(nowNs() - t0, std::memory_order_relaxed);
        }
        const uint64_t seq = postCall(memory, [tick, fn = std::move(fn)]() mutable { deferDisplay(tick, fn); }, 3u);
        if (flip)
        {
            s_lastFlip = seq;
            s_lastFlipTick = tick;
        }
    }

    uint64_t post(PS2Memory &memory, std::function<void()> fn)
    {
        return postCall(memory, std::move(fn), 2u);
    }

    uint64_t postCall(PS2Memory &memory, std::function<void()> fn, uint8_t kind)
    {
        State &s = state();
        if (t_onWorker || !enabled() || (s.asyncOk && !s.asyncOk()))
        {
            sync(Wait::Hle);
            fn();
            return 0u;
        }
        Batch *batch = acquire();
        Item item;
        item.kind = kind;
        item.offset = static_cast<uint32_t>(batch->calls.size());
        batch->calls.push_back(std::move(fn));
        batch->items.push_back(item);
        submit(memory, batch);
        return s.submitted.load(std::memory_order_relaxed);
    }

    bool waitFor(uint64_t seq, Wait why)
    {
        if (t_onWorker)
            return false;
        State &s = state();
        if (s.completed.load(std::memory_order_acquire) >= seq)
            return false;
        const uint64_t t0 = s.stats ? nowNs() : 0u;
        {
            std::unique_lock<std::mutex> lock(s.mutex);
            ++s.seqWaiters;
            s.done.wait(lock, [&] { return s.completed.load(std::memory_order_relaxed) >= seq; });
            --s.seqWaiters;
        }
        if (s.stats)
        {
            ++s.statWaits[static_cast<size_t>(why)];
            s.statWaitNs[static_cast<size_t>(why)] += nowNs() - t0;
        }
        return true;
    }

    Batch *acquire()
    {
        State &s = state();
        std::lock_guard<std::mutex> lock(s.mutex);
        if (!s.spare.empty())
        {
            Batch *b = s.spare.back();
            s.spare.pop_back();
            return b;
        }
        return new Batch;
    }

    void release(Batch *batch)
    {
        State &s = state();
        batch->clear();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.spare.push_back(batch);
    }

    void submit(PS2Memory &memory, Batch *batch)
    {
        State &s = state();
        if (s.asyncOk && !s.asyncOk())
        {
            sync(Wait::Halt);
            run(memory, *batch);
            release(batch);
            return;
        }
        const size_t bytes = batch->queuedSize();
        bool full = false;
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            if (!s.started)
            {
                s.started = true;
                s.quit = false;
                const char *st = std::getenv("PS2X_VU1_THREAD_STATS");
                s.stats = st && *st && *st != '0';
                s.statStart = nowNs();
                s.thread = std::thread(workerMain);
                std::fprintf(stderr, "[vu1thread] VIF1/VU1/GIF run on their own thread (PS2X_VU1_THREAD=0 turns it off)\n");
            }
            s.queue.push_back({&memory, batch});
            s.queuedBytes += bytes;
            s.submitted.fetch_add(1u, std::memory_order_relaxed);
            full = s.queuedBytes > kMaxQueuedBytes;
        }
        s.work.notify_one();
        if (full)
            sync(Wait::Full);
        if (s.stats)
        {
            ++s.statBatches;
            s.statBytes += bytes;
            const uint64_t now = nowNs();
            if (now - s.statStart >= 2000000000ull)
                report(s, now);
        }
    }

    void run(PS2Memory &memory, const Batch &batch)
    {
        const uint8_t *base = batch.bytes.data();
        for (const Item &item : batch.items)
        {
            if (item.kind == 3u)
            {
                batch.calls[item.offset](); // a display write: held back (deferDisplay)
                continue;
            }
            applyPendingDisplay(); // anything else: the display writes before it are complete
            if (item.kind == 0u)
                memory.submitGifPacket(GifPathId::Path3, base + item.offset, item.size, false);
            else if (item.kind == 4u)
            {
                std::vector<uint8_t> &packet = batch.owned[item.offset];
                if (!queueMaskedPath3(memory, packet))
                    memory.submitGifPacket(GifPathId::Path3, packet.data(), static_cast<uint32_t>(packet.size()), false);
            }
            else if (item.kind == 2u)
                batch.calls[item.offset]();
            else
                memory.processVIF1Data(base + item.offset, item.size);
        }
        if (memory.m_gifArbiter)
            memory.m_gifArbiter->drain();
    }

    void setAsyncPredicate(std::function<bool()> fn)
    {
        state().asyncOk = std::move(fn);
    }

    void shutdown()
    {
        State &s = state();
        sync(Wait::Reset);
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            if (!s.started)
                return;
            s.quit = true;
        }
        s.work.notify_one();
        if (s.thread.joinable())
            s.thread.join();
        std::lock_guard<std::mutex> lock(s.mutex);
        s.started = false;
    }
}
