#include "runtime/ps2_vu1_thread.h"
#include "runtime/ps2_savestate.h"

#include "ps2_runtime.h"
#include "runtime/ee_scheduler.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/ps2_vu1.h"
#include "ps2x/iop/iop_subsystem.h"
#include "Kernel/Stubs/MemoryCard.h"
#include "Kernel/Stubs/MPEG.h"

#include <algorithm>
#include <atomic>
#include <deque>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>

#if PS2X_HAS_ZSTD
#include <zstd.h>
#endif

void ps2xNoteDmacCausesRestored(); // ps2_memory.cpp

namespace ps2x::savestate
{
    namespace
    {
        constexpr char kMagic[8] = {'P', 'S', '2', 'X', 'S', 'T', 'A', 'T'};
        constexpr uint32_t kVersion = 1u;
        constexpr uint32_t kFlagZstd = 1u;
        // A request that finds the machine busy is tried again at later idle points for this long.
        constexpr auto kGiveUpAfter = std::chrono::seconds(5);

        enum class Op
        {
            None,
            Save,
            Load,
        };

        struct Pending
        {
            Op op = Op::None;
            std::string path;
            std::chrono::steady_clock::time_point since{};
            std::map<std::string, int> busy; // why the request had to wait, and how often
            bool patient = false;             // scripted: wait as long as it takes
        };

        std::mutex g_mutex;
        std::deque<Pending> g_queue; // requests in the order they were made (F5 then F7 does both)
        std::atomic<bool> g_hasPending{false};
        std::vector<Section> g_sections;
        std::string g_message;
        std::atomic<uint64_t> g_messageSerial{0};

        void setMessage(const std::string &text)
        {
            {
                std::lock_guard lock(g_mutex);
                g_message = text;
            }
            g_messageSerial.fetch_add(1, std::memory_order_release);
            std::cerr << "[savestate] " << text << std::endl;
        }

        void request(Op op, const std::string &path, bool patient = false)
        {
            std::lock_guard lock(g_mutex);
            Pending p;
            p.patient = patient;
            p.op = op;
            p.path = path;
            p.since = std::chrono::steady_clock::now();
            g_queue.push_back(std::move(p));
            g_hasPending.store(true, std::memory_order_release);
        }

        // g_mutex held. The next request's five seconds start now.
        void popFront()
        {
            g_queue.pop_front();
            if (!g_queue.empty())
                g_queue.front().since = std::chrono::steady_clock::now();
            g_hasPending.store(!g_queue.empty(), std::memory_order_release);
        }

        uint64_t fnv1a(const uint8_t *data, size_t size, uint64_t h = 0xcbf29ce484222325ull)
        {
            for (size_t i = 0; i < size; ++i)
                h = (h ^ data[i]) * 0x100000001b3ull;
            return h;
        }
    }

    void registerSection(Section section)
    {
        std::lock_guard lock(g_mutex);
        for (Section &s : g_sections)
            if (s.name == section.name)
            {
                s = std::move(section);
                return;
            }
        g_sections.push_back(std::move(section));
    }

    void requestSave(const std::string &path) { request(Op::Save, path); }
    void requestLoad(const std::string &path) { request(Op::Load, path); }
    bool pending() { return g_hasPending.load(std::memory_order_acquire); }

    std::string slotPath(int slot)
    {
        std::filesystem::path p;
        if (const char *dir = std::getenv("PS2X_STATE_DIR"); dir && *dir)
            p = dir;
        else
        {
            // "states" beside the disc folder or image, like the memory card and language folders.
            const auto &io = PS2Runtime::getIoPaths();
            std::filesystem::path place = !io.cdImage.empty() ? io.cdImage : io.cdRoot;
            if (place.filename().empty())
                place = place.parent_path();
            p = place.empty() ? std::filesystem::path("states") : place.parent_path() / "states";
        }
        return (p / ("slot" + std::to_string(slot) + ".state")).string();
    }

    uint64_t messageSerial() { return g_messageSerial.load(std::memory_order_acquire); }

    std::string message()
    {
        std::lock_guard lock(g_mutex);
        return g_message;
    }
}

using ps2x::savestate::Reader;
using ps2x::savestate::Section;
using ps2x::savestate::Writer;

// Everything below reads and writes private members: the classes involved name this struct as a friend.
struct PS2SaveStateAccess
{
    // ---- what cannot be written down -------------------------------------------------------------------------------

    static std::string busyReason(PS2Runtime &rt, const std::vector<Section> &sections)
    {
        EeScheduler &ee = *rt.m_eeScheduler;
        if (!ee.m_pendingInvocations.empty())
            return "an interrupt handler is queued";
        for (const auto &[id, t] : ee.m_threads)
        {
            if (!t.invocations.empty())
                return "thread " + std::to_string(id) + " is inside a handler";
            if (t.resumeCompletion || t.wait.completion)
                return "thread " + std::to_string(id) + " waits for host work (a disc stream or movie)";
            if (t.wait.reason == EeWaitReason::Mpeg)
                return "a movie is playing";
        }
        PS2Memory &m = rt.m_memory;
        if (!m.m_pendingGifTransfers.empty() || !m.m_pendingVif0Transfers.empty() || !m.m_pendingVif1Transfers.empty())
            return "a DMA transfer is pending";
        if (!rt.m_gifArbiter.m_queue.empty())
            return "GIF packets are queued";
        if (rt.m_gs.m_runVerts != 0u)
            return "the GS has a draw in progress";
        if (ps2_stubs::memoryCardBusy())
            return "the memory card is in use";
        for (const Section &s : sections)
            if (s.busy)
                if (std::string why = s.busy(); !why.empty())
                    return why;
        return {};
    }

    // ---- machine identity --------------------------------------------------------------------------------------------

    // The build: the recompiled code's address range and which addresses in it have a function. Another game or
    // another recompilation of this one differs. (Not the code bytes in RAM: the game writes inside that range.)
    static uint64_t codeHash(PS2Runtime &)
    {
        static const uint64_t s_hash = []
        {
            uint64_t h = 0xcbf29ce484222325ull;
            auto mix = [&h](uint64_t v) { h = ps2x::savestate::fnv1a(reinterpret_cast<const uint8_t *>(&v), sizeof(v), h); };
            mix(g_ps2RecompiledFunctionTableBase);
            mix(g_ps2RecompiledFunctionTableEnd);
            mix(g_ps2RecompiledFunctionTableSlotCount);
            uint64_t bits = 0;
            for (uint32_t i = 0; i < g_ps2RecompiledFunctionTableSlotCount; ++i)
            {
                bits = (bits << 1) | (g_ps2RecompiledFunctionTable[i] != nullptr ? 1u : 0u);
                if ((i & 63u) == 63u)
                {
                    mix(bits);
                    bits = 0;
                }
            }
            mix(bits);
            return h;
        }();
        return s_hash;
    }

    // ---- EE kernel ---------------------------------------------------------------------------------------------------

    static void saveWait(Writer &w, const EeWaitState &wait)
    {
        w.pod(wait.reason);
        w.u32(static_cast<uint32_t>(wait.payload.index()));
        std::visit([&](const auto &p)
                   {
                       using T = std::decay_t<decltype(p)>;
                       if constexpr (!std::is_same_v<T, std::monostate>)
                           w.pod(p); },
                   wait.payload);
    }

    static void loadWait(Reader &r, EeWaitState &wait)
    {
        r.pod(wait.reason);
        switch (r.u32())
        {
        case 0: wait.payload = std::monostate{}; break;
        case 1: wait.payload = r.pod<EeSemaphoreWait>(); break;
        case 2: wait.payload = r.pod<EeEventFlagWait>(); break;
        case 3: wait.payload = r.pod<EeVSyncWait>(); break;
        case 4: wait.payload = r.pod<EeExternalWait>(); break;
        default: r.fail(); break;
        }
        wait.completion = {};
    }

    static void saveDeque(Writer &w, const std::deque<int> &d)
    {
        w.u32(static_cast<uint32_t>(d.size()));
        for (int v : d)
            w.pod(v);
    }

    static std::deque<int> loadDeque(Reader &r)
    {
        std::deque<int> d;
        for (uint32_t n = r.u32(); n > 0 && !r.failed(); --n)
            d.push_back(r.pod<int>());
        return d;
    }

    template <typename Map>
    static void savePodMap(Writer &w, const Map &map)
    {
        w.u32(static_cast<uint32_t>(map.size()));
        for (const auto &[k, v] : map)
        {
            w.pod(k);
            w.pod(v);
        }
    }

    template <typename Map>
    static Map loadPodMap(Reader &r)
    {
        Map map;
        for (uint32_t n = r.u32(); n > 0 && !r.failed(); --n)
        {
            auto k = r.pod<typename Map::key_type>();
            map[k] = r.pod<typename Map::mapped_type>();
        }
        return map;
    }

    static void saveScheduler(EeScheduler &ee, Writer &w)
    {
        static_assert(std::is_trivially_copyable_v<R5900Context>);
        w.u32(static_cast<uint32_t>(ee.m_threads.size()));
        for (const auto &[id, t] : ee.m_threads)
        {
            w.pod(t.id);
            w.pod(t.context);
            w.u32(t.entry);
            w.u32(t.stack);
            w.u32(t.stackSize);
            w.u32(t.gp);
            w.u32(t.attr);
            w.u32(t.option);
            w.u32(t.arg);
            w.pod(t.initialPriority);
            w.pod(t.currentPriority);
            w.pod(t.status);
            w.pod(t.suspendCount);
            w.u32(t.wakeupCount);
            w.pod(t.ownsStack);
            w.u32(t.tlsBase);
            saveWait(w, t.wait);
        }
        for (const auto &q : ee.m_readyQueues)
            saveDeque(w, q);
        w.u32(static_cast<uint32_t>(ee.m_semaphores.size()));
        for (const auto &[id, s] : ee.m_semaphores)
        {
            w.pod(s.id);
            w.pod(s.count);
            w.pod(s.maxCount);
            w.pod(s.initCount);
            w.u32(s.attr);
            w.u32(s.option);
            saveDeque(w, s.waiters);
        }
        w.u32(static_cast<uint32_t>(ee.m_eventFlags.size()));
        for (const auto &[id, f] : ee.m_eventFlags)
        {
            w.pod(f.id);
            w.u32(f.attr);
            w.u32(f.option);
            w.u32(f.initBits);
            w.u32(f.bits);
            saveDeque(w, f.waiters);
        }
        savePodMap(w, ee.m_alarms);
        savePodMap(w, ee.m_intcHandlers);
        savePodMap(w, ee.m_dmacHandlers);
        for (int v : {ee.m_nextThreadId, ee.m_nextInvocationThreadId, ee.m_nextSemaphoreId, ee.m_nextEventFlagId,
                      ee.m_nextAlarmId, ee.m_nextIntcHandlerId, ee.m_nextDmacHandlerId, ee.m_intcHeadOrder,
                      ee.m_intcTailOrder, ee.m_dmacHeadOrder, ee.m_dmacTailOrder})
            w.pod(v);
        w.pod(ee.m_currentThreadId);
        w.pod(ee.m_rescheduleRequested);
        w.pod(ee.m_timeSliceExpired);
        w.u32(ee.m_enabledIntcMask);
        w.u32(ee.m_enabledDmacMask);
        w.u32(ee.m_pendingEeTimerInterrupts);
        w.u64(ee.m_eeCycle);
        w.u64(ee.m_sliceEndCycle);
        w.u64(ee.m_eventSequence);
        w.u64(ee.m_invocationSequence);
        w.u64(ee.m_vsyncTick);
        w.u32(ee.m_vsyncFlagAddress);
        w.u32(ee.m_vsyncTickAddress);
        w.u32(ee.m_gsVSyncCallback);
        w.u32(ee.m_gsVSyncCallbackGp);
        w.u32(ee.m_gsVSyncCallbackSp);
        savePodMap(w, ee.m_invocationStackTops);
        w.podVector(ee.m_freeInvocationStackTops);
        // Deadlines: cycles as they are (the EE clock is restored too), host times relative to now.
        std::lock_guard lock(ee.m_eventMutex);
        const auto now = std::chrono::steady_clock::now();
        w.u32(static_cast<uint32_t>(ee.m_deadlines.size()));
        for (const auto &d : ee.m_deadlines)
        {
            w.u64(d.deadlineCycle);
            w.pod(static_cast<int64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(d.hostDeadline - now).count()));
            w.pod(d.event);
            w.u64(d.sequence);
        }
    }

    static bool loadScheduler(EeScheduler &ee, Reader &r)
    {
        std::unordered_map<int, GuestThread> threads;
        for (uint32_t n = r.u32(); n > 0 && !r.failed(); --n)
        {
            GuestThread t{};
            r.pod(t.id);
            r.pod(t.context);
            t.entry = r.u32();
            t.stack = r.u32();
            t.stackSize = r.u32();
            t.gp = r.u32();
            t.attr = r.u32();
            t.option = r.u32();
            t.arg = r.u32();
            r.pod(t.initialPriority);
            r.pod(t.currentPriority);
            r.pod(t.status);
            r.pod(t.suspendCount);
            t.wakeupCount = r.u32();
            r.pod(t.ownsStack);
            t.tlsBase = r.u32();
            loadWait(r, t.wait);
            const int id = t.id;
            threads.emplace(id, std::move(t));
        }
        std::array<std::deque<int>, EeScheduler::kPriorityCount> ready{};
        for (auto &q : ready)
            q = loadDeque(r);
        std::unordered_map<int, EeSemaphore> semaphores;
        for (uint32_t n = r.u32(); n > 0 && !r.failed(); --n)
        {
            EeSemaphore s{};
            r.pod(s.id);
            r.pod(s.count);
            r.pod(s.maxCount);
            r.pod(s.initCount);
            s.attr = r.u32();
            s.option = r.u32();
            s.waiters = loadDeque(r);
            semaphores.emplace(s.id, std::move(s));
        }
        std::unordered_map<int, EeEventFlag> flags;
        for (uint32_t n = r.u32(); n > 0 && !r.failed(); --n)
        {
            EeEventFlag f{};
            r.pod(f.id);
            f.attr = r.u32();
            f.option = r.u32();
            f.initBits = r.u32();
            f.bits = r.u32();
            f.waiters = loadDeque(r);
            flags.emplace(f.id, std::move(f));
        }
        auto alarms = loadPodMap<std::unordered_map<int, EeAlarm>>(r);
        auto intc = loadPodMap<std::unordered_map<int, EeIrqHandler>>(r);
        auto dmac = loadPodMap<std::unordered_map<int, EeIrqHandler>>(r);
        int counters[11];
        for (int &v : counters)
            r.pod(v);
        const int currentThread = r.pod<int>();
        const bool reschedule = r.pod<bool>();
        const bool sliceExpired = r.pod<bool>();
        const uint32_t intcMask = r.u32(), dmacMask = r.u32(), timerIrqs = r.u32();
        const uint64_t eeCycle = r.u64(), sliceEnd = r.u64(), eventSeq = r.u64(), invocationSeq = r.u64(),
                       vsyncTick = r.u64();
        const uint32_t vsyncFlag = r.u32(), vsyncTickAddr = r.u32(), gsCb = r.u32(), gsCbGp = r.u32(), gsCbSp = r.u32();
        auto stackTops = loadPodMap<std::unordered_map<uint64_t, uint32_t>>(r);
        auto freeTops = r.podVector<uint32_t>();
        struct Deadline
        {
            uint64_t cycle;
            int64_t hostNs;
            EeEvent event;
            uint64_t sequence;
        };
        std::vector<Deadline> deadlines;
        for (uint32_t n = r.u32(); n > 0 && !r.failed(); --n)
        {
            Deadline d{};
            d.cycle = r.u64();
            r.pod(d.hostNs);
            r.pod(d.event);
            d.sequence = r.u64();
            deadlines.push_back(d);
        }
        if (r.failed() || threads.find(EeScheduler::kMainThreadId) == threads.end() ||
            (currentThread != 0 && threads.find(currentThread) == threads.end()))
            return false;

        ee.m_threads = std::move(threads);
        ee.m_readyQueues = std::move(ready);
        ee.m_semaphores = std::move(semaphores);
        ee.m_eventFlags = std::move(flags);
        ee.m_alarms = std::move(alarms);
        ee.m_intcHandlers = std::move(intc);
        ee.m_dmacHandlers = std::move(dmac);
        int *dst[] = {&ee.m_nextThreadId, &ee.m_nextInvocationThreadId, &ee.m_nextSemaphoreId, &ee.m_nextEventFlagId,
                      &ee.m_nextAlarmId, &ee.m_nextIntcHandlerId, &ee.m_nextDmacHandlerId, &ee.m_intcHeadOrder,
                      &ee.m_intcTailOrder, &ee.m_dmacHeadOrder, &ee.m_dmacTailOrder};
        for (size_t i = 0; i < 11; ++i)
            *dst[i] = counters[i];
        ee.m_enabledIntcMask = intcMask;
        ee.m_enabledDmacMask = dmacMask;
        ee.m_pendingEeTimerInterrupts = timerIrqs;
        ee.m_eeCycle = eeCycle;
        ee.m_sliceEndCycle = sliceEnd;
        ee.m_syncHost = std::chrono::steady_clock::now(); // host timing: guest time carries on from here
        ee.m_syncRemainderNs = 0u;
        ee.m_sliceUsed = 0u;
        ee.m_invocationSequence = invocationSeq;
        ee.m_vsyncTick = vsyncTick;
        ee.m_vsyncFlagAddress = vsyncFlag;
        ee.m_vsyncTickAddress = vsyncTickAddr;
        ee.m_gsVSyncCallback = gsCb;
        ee.m_gsVSyncCallbackGp = gsCbGp;
        ee.m_gsVSyncCallbackSp = gsCbSp;
        ee.m_invocationStackTops = std::move(stackTops);
        ee.m_freeInvocationStackTops = std::move(freeTops);
        ee.m_currentThreadId = currentThread; // the thread that was running carries on where it was
        ee.m_rescheduleRequested = reschedule;
        ee.m_timeSliceExpired = sliceExpired;
        ee.m_insideInterrupt = false;
        {
            std::lock_guard lock(ee.m_eventMutex);
            const auto now = std::chrono::steady_clock::now();
            ee.m_events.clear(); // wake-ups meant for the machine as it was
            ee.m_pendingInvocations.clear();
            ee.m_deadlines.clear();
            for (const Deadline &d : deadlines)
            {
                // A state saved while the guest ran ahead of the host clock (unpaced, or fast-forwarding) carries host
                // deadlines far in the future; paced play would then wait for them with the guest clock stopped. Host
                // time to an event is at most the guest time left until its cycle.
                const uint64_t left = d.cycle > eeCycle ? d.cycle - eeCycle : 0u;
                const uint64_t hz = EeScheduler::kEeClockHz;
                const int64_t guestNs = static_cast<int64_t>(std::min<uint64_t>(
                    (left / hz) * 1000000000ull + (left % hz) * 1000000000ull / hz, static_cast<uint64_t>(std::numeric_limits<int64_t>::max() / 2)));
                const int64_t hostNs = std::clamp<int64_t>(d.hostNs, 0, guestNs);
                ee.m_deadlines.push_back({d.cycle, now + std::chrono::nanoseconds(hostNs), d.event, d.sequence});
            }
            ee.m_eventSequence = eventSeq;
            ee.updateNextDeadline();
        }
        return true;
    }

    // ---- runtime ------------------------------------------------------------------------------------------------------

    static void saveRuntime(PS2Runtime &rt, Writer &w)
    {
        w.pod(rt.m_cpuContext);
        {
            std::lock_guard lock(rt.m_guestHeapMutex);
            w.podVector(rt.m_guestHeapBlocks);
            for (uint32_t v : {rt.m_guestHeapBase, rt.m_guestHeapEnd, rt.m_guestHeapLimit, rt.m_guestHeapSuggestedBase,
                               rt.m_reservedRuntimeHeapBytes, rt.m_gameHeapBase, rt.m_gameHeapLimit})
                w.u32(v);
            w.pod(rt.m_guestHeapConfigured);
        }
        {
            std::lock_guard lock(rt.m_asyncCallbackStackMutex);
            w.u32(rt.m_asyncCallbackStackFloor);
            w.u32(rt.m_asyncCallbackStackTop);
        }
        std::lock_guard lock(rt.m_eeKernelStateMutex);
        w.u32(static_cast<uint32_t>(rt.m_eeExitHandlers.size()));
        for (const auto &[tid, list] : rt.m_eeExitHandlers)
        {
            w.pod(tid);
            w.podVector(list);
        }
        savePodMap(w, rt.m_eeSyscallOverrides);
        w.u32(static_cast<uint32_t>(rt.m_eeSyscallMirrorAddresses.size()));
        for (uint32_t a : rt.m_eeSyscallMirrorAddresses)
            w.u32(a);
    }

    static bool loadRuntime(PS2Runtime &rt, Reader &r)
    {
        R5900Context cpu = r.pod<R5900Context>();
        auto blocks = r.podVector<PS2Runtime::GuestHeapBlock>();
        uint32_t heap[7];
        for (uint32_t &v : heap)
            v = r.u32();
        const bool configured = r.pod<bool>();
        const uint32_t cbFloor = r.u32(), cbTop = r.u32();
        std::unordered_map<int, std::vector<PS2Runtime::EeExitHandlerRegistration>> exits;
        for (uint32_t n = r.u32(); n > 0 && !r.failed(); --n)
        {
            const int tid = r.pod<int>();
            exits[tid] = r.podVector<PS2Runtime::EeExitHandlerRegistration>();
        }
        auto overrides = loadPodMap<std::unordered_map<uint32_t, uint32_t>>(r);
        std::unordered_set<uint32_t> mirrors;
        for (uint32_t n = r.u32(); n > 0 && !r.failed(); --n)
            mirrors.insert(r.u32());
        if (r.failed())
            return false;
        rt.m_cpuContext = cpu;
        {
            std::lock_guard lock(rt.m_guestHeapMutex);
            // The heap split this boot chose (SetupHeap already ran when a state is loaded into a running game).
            const bool curConfigured = rt.m_guestHeapConfigured;
            const uint32_t curGuestBase = rt.m_guestHeapBase, curGuestLimit = rt.m_guestHeapLimit;
            const uint32_t curReserve = rt.m_reservedRuntimeHeapBytes;
            const uint32_t curGameBase = rt.m_gameHeapBase, curGameLimit = rt.m_gameHeapLimit;

            rt.m_guestHeapBlocks = std::move(blocks);
            uint32_t *dst[] = {&rt.m_guestHeapBase, &rt.m_guestHeapEnd, &rt.m_guestHeapLimit, &rt.m_guestHeapSuggestedBase,
                               &rt.m_reservedRuntimeHeapBytes, &rt.m_gameHeapBase, &rt.m_gameHeapLimit};
            for (size_t i = 0; i < 7; ++i)
                *dst[i] = heap[i];
            rt.m_guestHeapConfigured = configured;

            // States saved with another game heap end take this boot's split: the game's sbrk asks EndOfHeap every
            // time, so it simply sees the new limit. Older states had a 4 MB runtime reserve below 0x01F00000 (game
            // heap end 0x01B00000); states from the first stack-sized heap ended it at 0x01FC0000, over the
            // runtime's RPC/TLS pools (now 0x01FD0000) - those games had not grown sbrk near the top. The old
            // runtime region's blocks are dropped unless something long-lived (an EE invocation stack) sits in
            // it, in which case the saved split is kept.
            if (curConfigured && configured && rt.m_gameHeapBase == curGameBase && rt.m_gameHeapLimit != curGameLimit &&
                curGuestBase >= curGameLimit)
            {
                const uint32_t oldLo = rt.m_gameHeapLimit, oldHi = rt.m_guestHeapLimit;
                bool pinned = false;
                for (const auto &[key, top] : rt.m_eeScheduler->m_invocationStackTops)
                    pinned |= top >= oldLo && top < oldHi;
                for (uint32_t top : rt.m_eeScheduler->m_freeInvocationStackTops)
                    pinned |= top >= oldLo && top < oldHi;
                size_t dropped = 0;
                for (const auto &b : rt.m_guestHeapBlocks)
                    dropped += b.free ? 0u : 1u;
                if (pinned)
                {
                    std::cerr << "[savestate] kept the saved game heap end 0x" << std::hex << oldLo
                              << " (an EE invocation stack lives in the old runtime region)" << std::dec << std::endl;
                }
                else
                {
                    rt.m_guestHeapBlocks.clear();
                    rt.m_guestHeapBlocks.push_back({curGuestBase, curGuestLimit - curGuestBase, true});
                    rt.m_guestHeapBase = curGuestBase;
                    rt.m_guestHeapEnd = curGuestBase;
                    rt.m_guestHeapLimit = curGuestLimit;
                    rt.m_reservedRuntimeHeapBytes = curReserve;
                    rt.m_gameHeapLimit = curGameLimit;
                    std::cerr << "[savestate] game heap end 0x" << std::hex << oldLo << " -> 0x" << curGameLimit
                              << ", runtime heap 0x" << curGuestBase << "-0x" << curGuestLimit << std::dec << " ("
                              << dropped << " old runtime blocks dropped)" << std::endl;
                }
            }
        }
        {
            std::lock_guard lock(rt.m_asyncCallbackStackMutex);
            rt.m_asyncCallbackStackFloor = cbFloor;
            rt.m_asyncCallbackStackTop = cbTop;
        }
        std::lock_guard lock(rt.m_eeKernelStateMutex);
        rt.m_eeExitHandlers = std::move(exits);
        rt.m_eeSyscallOverrides = std::move(overrides);
        rt.m_eeSyscallMirrorAddresses = std::move(mirrors);
        return true;
    }

    // ---- memory, DMA, VIF, timers -----------------------------------------------------------------------------------

    static void saveGsRegs(Writer &w, const GSRegisters &g)
    {
        for (uint64_t v : {g.pmode, g.smode1, g.smode2, g.srfsh, g.synch1, g.synch2, g.syncv, g.dispfb1, g.display1,
                           g.dispfb2, g.display2, g.extbuf, g.extdata, g.extwrite, g.bgcolor,
                           g.csr.load(std::memory_order_acquire), g.vsyncTick.load(std::memory_order_acquire), g.imr,
                           g.busdir, g.siglblid})
            w.u64(v);
    }

    static void loadGsRegs(Reader &r, GSRegisters &g)
    {
        uint64_t v[20];
        for (uint64_t &x : v)
            x = r.u64();
        if (r.failed())
            return;
        uint64_t *plain[] = {&g.pmode, &g.smode1, &g.smode2, &g.srfsh, &g.synch1, &g.synch2, &g.syncv, &g.dispfb1,
                             &g.display1, &g.dispfb2, &g.display2, &g.extbuf, &g.extdata, &g.extwrite, &g.bgcolor};
        for (size_t i = 0; i < 15; ++i)
            *plain[i] = v[i];
        g.csr.store(v[15], std::memory_order_release);
        g.vsyncTick.store(v[16], std::memory_order_release);
        g.imr = v[17];
        g.busdir = v[18];
        g.siglblid = v[19];
    }

    static void saveMemory(PS2Runtime &rt, Writer &w)
    {
        PS2Memory &m = rt.m_memory;
        w.bytes(m.m_rdram, PS2_RAM_SIZE);
        w.bytes(m.m_scratchpad, PS2_SCRATCHPAD_SIZE);
        w.bytes(m.iop_ram, 2u * 1024u * 1024u);
        w.bytes(m.m_vu0Code, PS2_VU0_CODE_SIZE);
        w.bytes(m.m_vu0Data, PS2_VU0_DATA_SIZE);
        w.bytes(m.m_vu1Code, PS2_VU1_CODE_SIZE);
        w.bytes(m.m_vu1Data, PS2_VU1_DATA_SIZE);
        savePodMap(w, m.m_ioRegisters.toMap());
        saveGsRegs(w, m.gs_regs);
        w.pod(m.vif0_regs);
        w.pod(m.vif1_regs);
        w.pod(m.dma_regs);
        w.podVector(m.m_tlbEntries);
        w.pod(m.m_path3Masked);
        w.u32(m.m_vif1PendingPath2ImageQwc);
        w.pod(m.m_vif1PendingPath2DirectHl);
        w.blob(m.m_path3MaskedFifo);
        w.pod(m.m_eeTimers);
        w.u64(m.m_eeTimerPending);
        w.u64(m.m_eeTimerDeadline);
        std::lock_guard lock(m.m_completedDmacMutex);
        w.podVector(m.m_completedDmacCauses);
    }

    // Host-side work of the machine being replaced (a load may come in the middle of a movie or a transfer).
    static void dropInFlightWork(PS2Runtime &rt)
    {
        PS2Memory &m = rt.m_memory;
        m.m_pendingGifTransfers.clear();
        m.m_pendingVif0Transfers.clear();
        m.m_pendingVif1Transfers.clear();
        rt.m_gifArbiter.m_queue.clear();
        ps2_stubs::resetMpegStubState();
        ps2_stubs::memoryCardAbandon();
    }

    static bool loadMemory(PS2Runtime &rt, Reader &r)
    {
        PS2Memory &m = rt.m_memory;
        if (r.remaining() < PS2_RAM_SIZE + PS2_SCRATCHPAD_SIZE + 2u * 1024u * 1024u)
            return false;
        r.bytes(m.m_rdram, PS2_RAM_SIZE);
        r.bytes(m.m_scratchpad, PS2_SCRATCHPAD_SIZE);
        r.bytes(m.iop_ram, 2u * 1024u * 1024u);
        r.bytes(m.m_vu0Code, PS2_VU0_CODE_SIZE);
        r.bytes(m.m_vu0Data, PS2_VU0_DATA_SIZE);
        r.bytes(m.m_vu1Code, PS2_VU1_CODE_SIZE);
        r.bytes(m.m_vu1Data, PS2_VU1_DATA_SIZE);
        m.markVU0CodeModified();
        m.markVU1CodeModified();
        m.m_ioRegisters.assign(loadPodMap<std::unordered_map<uint32_t, uint32_t>>(r));
        m.ioRegistersReplaced();
        loadGsRegs(r, m.gs_regs);
        r.pod(m.vif0_regs);
        r.pod(m.vif1_regs);
        r.pod(m.dma_regs);
        m.m_tlbEntries = r.podVector<PS2Memory::TLBEntry>();
        r.pod(m.m_path3Masked);
        m.m_vif1PendingPath2ImageQwc = r.u32();
        r.pod(m.m_vif1PendingPath2DirectHl);
        m.m_path3MaskedFifo = r.blob();
        r.pod(m.m_eeTimers);
        m.m_eeTimerPending = r.u64();
        m.m_eeTimerDeadline = r.u64();
        {
            std::lock_guard lock(m.m_completedDmacMutex);
            m.m_completedDmacCauses = r.podVector<uint32_t>();
        }
        ps2xNoteDmacCausesRestored();
        return !r.failed();
    }

    // ---- GS -------------------------------------------------------------------------------------------------------------

    static void saveGs(PS2Runtime &rt, Writer &w)
    {
        GS &gs = rt.m_gs;
        std::vector<uint8_t> vram;
        std::array<uint16_t, 512> clut{};
        std::array<uint32_t, 2> clutCbp{};
        std::lock_guard lock(gs.m_stateMutex);
        {
            std::lock_guard backendLock(gs.m_backendLifetimeMutex);
            if (gs.m_backend)
                gs.m_backend->SaveLocalMemory(vram, clut, clutCbp);
        }
        if (vram.empty())
            vram.assign(gs.m_localMemoryStorage, gs.m_localMemoryStorage + gs.m_localMemorySize);
        w.blob(vram);
        w.pod(clut);
        w.pod(clutCbp);
        w.pod(gs.m_ctx);
        w.pod(gs.m_prim);
        w.pod(gs.m_primRegister);
        w.pod(gs.m_prmodeRegister);
        for (uint8_t v : {gs.m_curR, gs.m_curG, gs.m_curB, gs.m_curA, gs.m_curFog, gs.m_fogR, gs.m_fogG, gs.m_fogB})
            w.pod(v);
        w.pod(gs.m_curQ);
        w.pod(gs.m_curS);
        w.pod(gs.m_curT);
        w.pod(gs.m_curU);
        w.pod(gs.m_curV);
        w.pod(gs.m_prmodecont);
        w.pod(gs.m_pabe);
        for (uint64_t v : {gs.m_scanmsk, gs.m_dimx, gs.m_dthe, gs.m_colclamp})
            w.u64(v);
        w.pod(gs.m_texa);
        w.pod(gs.m_texclut);
        w.pod(gs.m_bitbltbuf);
        w.pod(gs.m_trxpos);
        w.pod(gs.m_trxreg);
        w.u32(gs.m_trxdir);
        w.pod(gs.m_vtxQueue);
        w.pod(gs.m_vtxCount);
        w.pod(gs.m_vtxIndex);
        w.u32(gs.m_lastDisplayBaseBytes);
        w.pod(gs.m_preferredDisplaySourceFrame);
        w.u32(gs.m_preferredDisplayDestFbp);
        w.pod(gs.m_hasPreferredDisplaySource);
    }

    static bool loadGs(PS2Runtime &rt, Reader &r, std::string &error)
    {
        GS &gs = rt.m_gs;
        std::vector<uint8_t> vram = r.blob();
        auto clut = r.pod<std::array<uint16_t, 512>>();
        auto clutCbp = r.pod<std::array<uint32_t, 2>>();
        if (r.failed() || vram.size() != gs.m_localMemorySize)
        {
            error = "GS local memory has the wrong size";
            return false;
        }
        std::lock_guard lock(gs.m_stateMutex);
        bool restored = false;
        {
            std::lock_guard backendLock(gs.m_backendLifetimeMutex);
            if (gs.m_backend)
                restored = gs.m_backend->RestoreLocalMemory(vram, clut, clutCbp);
        }
        if (!restored)
            std::memcpy(gs.m_localMemoryStorage, vram.data(), vram.size());
        r.pod(gs.m_ctx);
        r.pod(gs.m_prim);
        r.pod(gs.m_primRegister);
        r.pod(gs.m_prmodeRegister);
        for (uint8_t *v : {&gs.m_curR, &gs.m_curG, &gs.m_curB, &gs.m_curA, &gs.m_curFog, &gs.m_fogR, &gs.m_fogG, &gs.m_fogB})
            r.pod(*v);
        r.pod(gs.m_curQ);
        r.pod(gs.m_curS);
        r.pod(gs.m_curT);
        r.pod(gs.m_curU);
        r.pod(gs.m_curV);
        r.pod(gs.m_prmodecont);
        r.pod(gs.m_pabe);
        for (uint64_t *v : {&gs.m_scanmsk, &gs.m_dimx, &gs.m_dthe, &gs.m_colclamp})
            *v = r.u64();
        r.pod(gs.m_texa);
        r.pod(gs.m_texclut);
        r.pod(gs.m_bitbltbuf);
        r.pod(gs.m_trxpos);
        r.pod(gs.m_trxreg);
        gs.m_trxdir = r.u32();
        r.pod(gs.m_vtxQueue);
        r.pod(gs.m_vtxCount);
        r.pod(gs.m_vtxIndex);
        gs.m_lastDisplayBaseBytes = r.u32();
        r.pod(gs.m_preferredDisplaySourceFrame);
        gs.m_preferredDisplayDestFbp = r.u32();
        r.pod(gs.m_hasPreferredDisplaySource);
        gs.m_runVerts = 0u;
        return !r.failed();
    }

    // ---- VU -------------------------------------------------------------------------------------------------------------

    static void saveVu(VU1Interpreter &vu, Writer &w)
    {
        w.pod(vu.m_state);
        w.u64(vu.m_cycle);
    }

    static void loadVu(VU1Interpreter &vu, Reader &r)
    {
        r.pod(vu.m_state);
        vu.m_cycle = r.u64();
        vu.m_decodedCodeCacheValid = false;
    }

    // ---- whole machine --------------------------------------------------------------------------------------------------

    static std::vector<std::pair<std::string, std::vector<uint8_t>>> save(PS2Runtime &rt, const std::vector<Section> &sections)
    {
        std::vector<std::pair<std::string, std::vector<uint8_t>>> out;
        auto add = [&](const char *name, auto &&fn)
        {
            Writer w;
            fn(w);
            out.emplace_back(name, std::move(w.data()));
        };
        add("ee.kernel", [&](Writer &w) { saveScheduler(*rt.m_eeScheduler, w); });
        add("runtime", [&](Writer &w) { saveRuntime(rt, w); });
        add("memory", [&](Writer &w) { saveMemory(rt, w); });
        add("gs", [&](Writer &w) { saveGs(rt, w); });
        add("vu", [&](Writer &w) { saveVu(rt.m_vu0, w); saveVu(rt.m_vu1, w); });
        if (rt.m_iopSubsystem)
            add("iop.memory", [&](Writer &w) { rt.m_iopSubsystem->saveMemoryState(w.data()); });
        for (const Section &s : sections)
        {
            Writer w;
            s.save(w);
            out.emplace_back("x." + s.name, std::move(w.data()));
        }
        return out;
    }

    static bool load(PS2Runtime &rt, const std::map<std::string, std::vector<uint8_t>> &parts,
                     const std::vector<Section> &sections, std::string &error)
    {
        for (const char *name : {"ee.kernel", "runtime", "memory", "gs", "vu"})
            if (parts.find(name) == parts.end())
            {
                error = std::string("the file has no ") + name + " section";
                return false;
            }
        auto reader = [&](const char *name)
        {
            const auto &v = parts.at(name);
            return Reader(v.data(), v.size());
        };
        // Checked before anything changes: the state must be from this build.
        {
            auto it = parts.find("#build");
            uint64_t h = 0;
            if (it != parts.end() && it->second.size() == sizeof(h))
                std::memcpy(&h, it->second.data(), sizeof(h));
            if (h != codeHash(rt))
            {
                error = "the state is from another game or another build of this one";
                return false;
            }
        }
        // From here on the machine is being replaced: a failure leaves it part restored.
        dropInFlightWork(rt);
        {
            Reader r = reader("memory");
            if (!loadMemory(rt, r))
            {
                error = "memory section does not fit";
                return false;
            }
        }
        {
            Reader r = reader("ee.kernel");
            if (!loadScheduler(*rt.m_eeScheduler, r))
            {
                error = "EE kernel section does not fit";
                return false;
            }
        }
        {
            Reader r = reader("runtime");
            if (!loadRuntime(rt, r))
            {
                error = "runtime section does not fit";
                return false;
            }
        }
        {
            Reader r = reader("gs");
            if (!loadGs(rt, r, error))
            {
                if (error.empty())
                    error = "GS section does not fit";
                return false;
            }
        }
        {
            Reader r = reader("vu");
            loadVu(rt.m_vu0, r);
            loadVu(rt.m_vu1, r);
            if (r.failed())
            {
                error = "VU section does not fit";
                return false;
            }
        }
        if (auto it = parts.find("iop.memory"); it != parts.end() && rt.m_iopSubsystem)
            if (!rt.m_iopSubsystem->loadMemoryState(it->second))
            {
                error = "IOP memory section does not fit";
                return false;
            }
        for (const Section &s : sections)
        {
            auto it = parts.find("x." + s.name);
            if (it == parts.end())
                continue; // a section added after the state was made keeps its current contents
            Reader r(it->second.data(), it->second.size());
            if (!s.load(r))
            {
                error = s.name + " section does not fit";
                return false;
            }
        }
        rt.m_eeScheduler->publishSnapshot();
        return true;
    }

    static uint64_t codeHashFor(PS2Runtime &rt) { return codeHash(rt); }
};

namespace ps2x::savestate
{
    namespace
    {
        bool writeFile(const std::string &path, const std::vector<std::pair<std::string, std::vector<uint8_t>>> &parts,
                       uint64_t codeHash, std::string &error)
        {
            Writer payload;
            for (const auto &[name, data] : parts)
            {
                payload.str(name);
                payload.blob(data);
            }
            std::vector<uint8_t> &raw = payload.data();
            uint32_t flags = 0;
            std::vector<uint8_t> body;
#if PS2X_HAS_ZSTD
            body.resize(ZSTD_compressBound(raw.size()));
            const size_t n = ZSTD_compress(body.data(), body.size(), raw.data(), raw.size(), 3);
            if (!ZSTD_isError(n))
            {
                body.resize(n);
                flags |= kFlagZstd;
            }
            else
                body.clear();
#endif
            const std::vector<uint8_t> &stored = (flags & kFlagZstd) ? body : raw;
            Writer header;
            header.bytes(kMagic, sizeof(kMagic));
            header.u32(kVersion);
            header.u32(flags);
            header.u64(codeHash);
            header.u64(raw.size());
            header.u64(fnv1a(raw.data(), raw.size()));

            std::error_code ec;
            const std::filesystem::path p(path);
            if (p.has_parent_path())
                std::filesystem::create_directories(p.parent_path(), ec);
            const std::string tmp = path + ".tmp";
            {
                // Unbuffered, two writes (see readFile: the web build pays for each buffered chunk).
                std::FILE *f = std::fopen(tmp.c_str(), "wb");
                if (!f)
                {
                    error = "cannot write " + tmp;
                    return false;
                }
                std::setvbuf(f, nullptr, _IONBF, 0);
                const bool ok = std::fwrite(header.data().data(), 1, header.data().size(), f) == header.data().size() &&
                                std::fwrite(stored.data(), 1, stored.size(), f) == stored.size();
                if (std::fclose(f) != 0 || !ok)
                {
                    error = "writing " + tmp + " failed";
                    return false;
                }
            }
            std::filesystem::rename(tmp, p, ec);
            if (ec)
            {
                error = "cannot replace " + path + ": " + ec.message();
                return false;
            }
            return true;
        }

        bool readFile(const std::string &path, std::map<std::string, std::vector<uint8_t>> &parts, std::string &error)
        {
            // One read of the whole file. In the web build each buffered read of an ifstream is its own trip to the
            // browser's storage (a few KB at a time), which made loading a 47 MB state take 15 seconds.
            std::FILE *f = std::fopen(path.c_str(), "rb");
            if (!f)
            {
                error = "no state in " + path;
                return false;
            }
            std::setvbuf(f, nullptr, _IONBF, 0);
            std::vector<uint8_t> file;
            if (std::fseek(f, 0, SEEK_END) == 0)
            {
                const long size = std::ftell(f);
                std::fseek(f, 0, SEEK_SET);
                if (size > 0)
                {
                    file.resize(static_cast<size_t>(size));
                    file.resize(std::fread(file.data(), 1, file.size(), f));
                }
            }
            std::fclose(f);
            Reader h(file.data(), file.size());
            char magic[8];
            h.bytes(magic, sizeof(magic));
            const uint32_t version = h.u32();
            const uint32_t flags = h.u32();
            const uint64_t build = h.u64();
            const uint64_t rawSize = h.u64();
            const uint64_t rawHash = h.u64();
            if (h.failed() || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0)
            {
                error = path + " is not a save state";
                return false;
            }
            if (version != kVersion)
            {
                error = path + " is a state of another format version";
                return false;
            }
            const uint8_t *body = file.data() + (file.size() - h.remaining());
            const size_t bodySize = h.remaining();
            std::vector<uint8_t> raw;
            if (flags & kFlagZstd)
            {
#if PS2X_HAS_ZSTD
                if (rawSize > (1ull << 32))
                {
                    error = path + " is damaged";
                    return false;
                }
                raw.resize(static_cast<size_t>(rawSize));
                const size_t n = ZSTD_decompress(raw.data(), raw.size(), body, bodySize);
                if (ZSTD_isError(n) || n != rawSize)
                {
                    error = path + " is damaged";
                    return false;
                }
#else
                error = path + " is compressed and this build has no zstd";
                return false;
#endif
            }
            else
                raw.assign(body, body + bodySize);
            if (raw.size() != rawSize || fnv1a(raw.data(), raw.size()) != rawHash)
            {
                error = path + " is damaged";
                return false;
            }
            Reader r(raw.data(), raw.size());
            while (r.remaining() > 0)
            {
                std::string name = r.str();
                std::vector<uint8_t> data = r.blob();
                if (r.failed())
                {
                    error = path + " is damaged";
                    return false;
                }
                parts[std::move(name)] = std::move(data);
            }
            parts["#build"].assign(reinterpret_cast<const uint8_t *>(&build), reinterpret_cast<const uint8_t *>(&build) + sizeof(build));
            return true;
        }

        // PS2X_STATE_LOAD / PS2X_STATE_SAVE: one request each, after their delay (wall seconds), or for the save, from
        // vsync PS2X_STATE_SAVE_AT on (exact in deterministic runs, for cutting a movie into states).
        void scriptedRequests(uint64_t tick)
        {
            static const auto s_start = std::chrono::steady_clock::now();
            static bool s_loadDone = false, s_saveDone = false;
            const auto elapsed = std::chrono::steady_clock::now() - s_start;
            auto due = [&](const char *delayVar)
            {
                const char *d = std::getenv(delayVar);
                return elapsed >= std::chrono::duration<double>(d ? std::atof(d) : 0.0);
            };
            if (!s_loadDone)
                if (const char *p = std::getenv("PS2X_STATE_LOAD"); p && *p && due("PS2X_STATE_LOAD_DELAY"))
                {
                    s_loadDone = true;
                    request(Op::Load, p, true);
                    return;
                }
            if (!s_saveDone)
                if (const char *p = std::getenv("PS2X_STATE_SAVE"); p && *p &&
                    (std::getenv("PS2X_STATE_SAVE_AT") ? tick >= std::strtoull(std::getenv("PS2X_STATE_SAVE_AT"), nullptr, 10)
                                                        : due("PS2X_STATE_SAVE_DELAY")))
                {
                    s_saveDone = true;
                    request(Op::Save, p, true);
                }
        }
    }

    bool serviceAtIdle(PS2Runtime &runtime)
    {
        static const bool s_scripted = std::getenv("PS2X_STATE_LOAD") || std::getenv("PS2X_STATE_SAVE");
        if (!s_scripted && !g_hasPending.load(std::memory_order_acquire))
            return false; // called between every two guest functions: this is the common path
        // A waiting request looks at the machine at one call in 64 and at least once a frame, not at every call (that
        // made the game crawl); in some scenes the game makes only a few calls here per frame.
        static uint32_t s_calls = 0;
        static uint64_t s_tick = ~0ull;
        const uint64_t tick = runtime.memory().gs().vsyncTick.load(std::memory_order_relaxed);
        if ((++s_calls & 63u) != 0u && tick == s_tick)
            return false;
        s_tick = tick;
        if (s_scripted && !g_hasPending.load(std::memory_order_acquire))
            scriptedRequests(tick);
        if (!g_hasPending.load(std::memory_order_acquire))
            return false;

        Pending job;
        std::vector<Section> sections;
        {
            std::lock_guard lock(g_mutex);
            if (g_queue.empty())
                return false;
            job.op = g_queue.front().op;
            job.path = g_queue.front().path;
            job.since = g_queue.front().since;
            sections = g_sections;
        }
        // VIF1/VU1/GIF work handed to the VU1 thread finishes first: a save must hold it, a load replaces its state.
        ps2x::vu1thread::sync(ps2x::vu1thread::Wait::SaveState);
        // A load can happen anywhere: it replaces every thread, so whatever was half done is dropped with them, and
        // the host-side work around it is reset in PS2SaveStateAccess::load(). Only a save needs a quiet moment.
        const std::string busy = job.op == Op::Save ? PS2SaveStateAccess::busyReason(runtime, sections) : std::string();
        if (!busy.empty())
        {
            std::string mostOften = busy;
            bool giveUp = false;
            {
                std::lock_guard lock(g_mutex);
                Pending &front = g_queue.front();
                ++front.busy[busy];
                int best = 0;
                for (const auto &[why, n] : front.busy)
                    if (n > best)
                    {
                        best = n;
                        mostOften = why;
                    }
                if (!front.patient && std::chrono::steady_clock::now() - job.since > kGiveUpAfter)
                {
                    giveUp = true;
                    popFront();
                }
            }
            if (giveUp)
                setMessage(std::string(job.op == Op::Save ? "Save" : "Load") + " not possible now: " + mostOften);
            return false;
        }
        {
            std::lock_guard lock(g_mutex);
            popFront();
        }

        const auto t0 = std::chrono::steady_clock::now();
        std::string error;
        const std::string name = std::filesystem::path(job.path).filename().string();
        if (job.op == Op::Save)
        {
            auto parts = PS2SaveStateAccess::save(runtime, sections);
            if (writeFile(job.path, parts, PS2SaveStateAccess::codeHashFor(runtime), error))
            {
                const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
                setMessage("Saved " + name + " (" + std::to_string(ms) + " ms)");
            }
            else
                setMessage("Save failed: " + error);
        }
        else if (job.op == Op::Load)
        {
            std::map<std::string, std::vector<uint8_t>> parts;
            if (!readFile(job.path, parts, error))
                setMessage("Load failed: " + error);
            else if (!PS2SaveStateAccess::load(runtime, parts, sections, error))
                setMessage("Load failed: " + error);
            else
            {
                const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
                setMessage("Loaded " + name + " (" + std::to_string(ms) + " ms)");
                return true;
            }
        }
        return false;
    }
}
