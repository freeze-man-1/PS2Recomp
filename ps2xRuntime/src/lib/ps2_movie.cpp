#include "runtime/ps2_movie.h"

#include "Kernel/Stubs/Pad.h"
#include "runtime/ps2_savestate.h"
#include "ps2_runtime.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <iostream>
#include <mutex>
#include <vector>
// PS2X_CTL frame control and its write watch use POSIX signals and FIFOs, and the watch steps one x86-64 instruction
// with the trap flag: Linux on x86-64 only.
#if defined(__linux__) && defined(__x86_64__)
#define PS2X_MOVIE_CTL 1
#endif
#if defined(PS2X_MOVIE_CTL)
#include <csignal>
#include <dlfcn.h>
#include <execinfo.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#endif

namespace ps2x::movie
{
    namespace
    {
        const char *env(const char *name)
        {
            const char *v = std::getenv(name);
            return v && *v ? v : nullptr;
        }

        struct Entry
        {
            uint64_t tick;
            uint16_t buttons; // active-high
            uint8_t lx, ly, rx, ry;
        };

        struct State
        {
            bool loaded = false;
            std::vector<Entry> play;
            size_t next = 0;
            bool ended = false;
            std::FILE *record = nullptr;
            std::string recordPath;
            std::vector<Entry> recorded; // everything in the record file, to rewrite it on a rewind
            uint64_t prevTick = 0;
            unsigned rerecords = 0;
            bool haveLast = false;
            Entry last{};
            std::FILE *hashLog = nullptr;
            uint64_t hashEvery = 1;
            std::vector<std::function<void(uint64_t)>> hooks;
        };

        std::atomic<uint64_t> g_tick{0};
        std::mutex g_mutex;

        // The pad as the game sees it for the current frame: active-low buttons, then rx ry lx ly (pad report order).
        struct Latch
        {
            uint16_t buttons = 0xFFFFu;
            uint8_t axes[4] = {0x80, 0x80, 0x80, 0x80};
        };
        std::mutex g_latchMutex;
        Latch g_latch;

        void writeEntry(std::FILE *f, const Entry &e)
        {
            if (e.lx == 0x80 && e.ly == 0x80 && e.rx == 0x80 && e.ry == 0x80)
                std::fprintf(f, "%llu %04x\n", static_cast<unsigned long long>(e.tick), e.buttons);
            else
                std::fprintf(f, "%llu %04x %02x %02x %02x %02x\n", static_cast<unsigned long long>(e.tick), e.buttons,
                             e.lx, e.ly, e.rx, e.ry);
        }

        bool rewriteRecord(State &s)
        {
            if (s.record)
                std::fclose(s.record);
            s.record = std::fopen(s.recordPath.c_str(), "w");
            if (!s.record)
                return false;
            std::fprintf(s.record, "PS2XMOV 1\n");
            for (const Entry &e : s.recorded)
                writeEntry(s.record, e);
            std::fflush(s.record);
            return true;
        }

        State &state()
        {
            static State s;
            return s;
        }

        void loadMovie(State &s, const char *path)
        {
            std::FILE *f = std::fopen(path, "r");
            if (!f)
            {
                std::cerr << "[movie] cannot open " << path << std::endl;
                return;
            }
            char line[256];
            unsigned lineNo = 0;
            while (std::fgets(line, sizeof(line), f))
            {
                ++lineNo;
                if (char *hash = std::strchr(line, '#'))
                    *hash = 0;
                if (std::strncmp(line, "PS2XMOV", 7) == 0)
                    continue;
                unsigned long long tick = 0;
                unsigned buttons = 0, lx = 0x80, ly = 0x80, rx = 0x80, ry = 0x80;
                const int n = std::sscanf(line, "%llu %x %x %x %x %x", &tick, &buttons, &lx, &ly, &rx, &ry);
                if (n <= 0)
                    continue;
                if (n < 2 || (!s.play.empty() && tick < s.play.back().tick))
                {
                    std::cerr << "[movie] " << path << ":" << lineNo << ": bad line, ignored" << std::endl;
                    continue;
                }
                s.play.push_back({tick, static_cast<uint16_t>(buttons), static_cast<uint8_t>(lx),
                                  static_cast<uint8_t>(ly), static_cast<uint8_t>(rx), static_cast<uint8_t>(ry)});
            }
            std::fclose(f);
            std::cerr << "[movie] playing " << path << " (" << s.play.size() << " input changes, last at vsync "
                      << (s.play.empty() ? 0 : s.play.back().tick) << ")" << std::endl;
        }

        State &loaded()
        {
            State &s = state();
            if (s.loaded)
                return s;
            s.loaded = true;
            // The frame's input is part of the machine: a state loaded mid-frame reads what the saved run read.
            ps2x::savestate::registerSection({
                "movie.pad",
                [] { return std::string(); },
                [](ps2x::savestate::Writer &w) {
                    std::lock_guard lock(g_latchMutex);
                    w.pod(g_latch.buttons);
                    w.bytes(g_latch.axes, 4);
                },
                [](ps2x::savestate::Reader &r) {
                    Latch l;
                    l.buttons = r.pod<uint16_t>();
                    r.bytes(l.axes, 4);
                    if (r.failed())
                        return false;
                    std::lock_guard lock(g_latchMutex);
                    g_latch = l;
                    return true;
                },
            });
            if (const char *path = env("PS2X_MOVIE_PLAY"))
                loadMovie(s, path);
            if (const char *path = env("PS2X_MOVIE_RECORD"))
            {
                s.recordPath = path;
                // Playing and recording at once: the played movie is the start of the new one.
                s.recorded = s.play;
                if (rewriteRecord(s))
                    std::cerr << "[movie] recording to " << path << std::endl;
                if (!s.record)
                    std::cerr << "[movie] cannot write " << path << std::endl;
            }
            if (const char *path = env("PS2X_MOVIE_HASHLOG"))
            {
                s.hashLog = std::fopen(path, "w");
                if (const char *every = env("PS2X_MOVIE_HASH_EVERY"))
                    s.hashEvery = std::max<uint64_t>(1u, std::strtoull(every, nullptr, 10));
            }
            return s;
        }

        // Word-wise multiply-xor hash of EE RAM: a few ms for 32 MB, enough to spot the first frame two runs differ.
        uint64_t hashRam(const uint8_t *rdram, size_t size = PS2_RAM_SIZE)
        {
            uint64_t h = 0x9E3779B97F4A7C15ull;
            const uint64_t *w = reinterpret_cast<const uint64_t *>(rdram);
            for (size_t i = 0; i < size / 8u; ++i)
            {
                h ^= w[i];
                h *= 0x100000001B3ull;
                h ^= h >> 29;
            }
            return h;
        }

        void apply(const Entry &e)
        {
            std::lock_guard lock(g_latchMutex);
            g_latch.buttons = static_cast<uint16_t>(~e.buttons);
            g_latch.axes[0] = e.rx;
            g_latch.axes[1] = e.ry;
            g_latch.axes[2] = e.lx;
            g_latch.axes[3] = e.ly;
        }
    }

    void latchedPad(uint16_t &buttons, uint8_t axes[4])
    {
        std::lock_guard lock(g_latchMutex);
        buttons = g_latch.buttons;
        std::memcpy(axes, g_latch.axes, 4);
    }

    bool deterministic()
    {
        static const bool on = [] {
            const char *v = env("PS2X_DETERMINISTIC");
            return (v && std::strcmp(v, "0") != 0) || env("PS2X_MOVIE_PLAY") || env("PS2X_MOVIE_RECORD");
        }();
        return on;
    }

    bool paced()
    {
        static const bool on = [] {
            const char *v = env("PS2X_DET_PACE");
            return !v || std::strcmp(v, "0") != 0;
        }();
        return on;
    }

    void addVBlankHook(std::function<void(uint64_t)> hook)
    {
        std::lock_guard lock(g_mutex);
        state().hooks.push_back(std::move(hook));
    }

    int64_t guestUnixTime()
    {
        static const int64_t base = [] {
            const char *v = env("PS2X_DET_TIME");
            return v ? static_cast<int64_t>(std::strtoll(v, nullptr, 10)) : int64_t{1117627200}; // 2005-06-01 12:00 UTC
        }();
        return base + static_cast<int64_t>(g_tick.load(std::memory_order_relaxed) * 1001u / 60000u);
    }

    namespace
    {
        void onVBlankLocked(PS2Runtime &runtime, uint64_t tick, uint64_t eeCycle);

        // PS2X_CTL=<path>: frame-by-frame control for tools. The runtime reads commands from the FIFO <path>.in and
        // answers each with one line on <path>.out. It stops at the first vertical blank and then runs only on request:
        //   step N            run N frames, stop again; answers "ok <vsync>"
        //   pad B [lx ly rx ry]  hold these buttons (hex, movie bit order) from the frame about to run; "pad -" hands the
        //                     pad back to the movie or the player
        //   peek ADDR N       N bytes of EE RAM from ADDR (hex), answered as hex
        //   hash [ADDR LEN]   a 64-bit hash of EE RAM, or of that range (hex) (did a press change anything?)
        //   dump FILE         all of EE RAM to FILE
        //   save FILE / load FILE   run until the state is saved or loaded, stop at the next vertical blank
        //   watch ADDR LEN [r]  log every write (r: every read too) into that EE RAM range (see watch:: below); unwatch; hits prints them
        //   go                stop controlling; the game runs free

#if defined(PS2X_MOVIE_CTL)
        // Write watch (ctl "watch ADDR LEN"): the EE RAM pages holding [ADDR, ADDR+LEN) are made read-only. A write
        // there faults; the handler notes the host instruction (its offset in the executable: addr2line -f names the
        // recompiled function, FUN_xxxxxxxx_0x...), lets that one instruction run with the page writable (x86 trap
        // flag) and protects the page again. Writes to the same pages outside the range are let through unlogged.
        // Host code that writes guest RAM through a system call (file reads into RAM) would get EFAULT instead, so
        // watch only while needed ("unwatch").
        namespace watch
        {
            struct Hit
            {
                uint64_t tick;
                uintptr_t rip;
                uint32_t addr;
                uint32_t value;
                void *stack[6]; // callers of the writing function, innermost first
            };
            constexpr size_t kMax = 4096;
            Hit g_hits[kMax];
            std::atomic<size_t> g_count{0};
            std::atomic<uint64_t> g_tick{0};
            uint8_t *g_ram = nullptr;
            uint32_t g_lo = 0, g_hi = 0;          // watched guest range
            uintptr_t g_pageLo = 0, g_pageHi = 0; // protected host pages
            thread_local uintptr_t t_reprotect = 0;
            thread_local uint32_t t_addr = 0;
            thread_local bool t_log = false;
            thread_local uintptr_t t_rip = 0;
            thread_local void *t_stack[8];
            thread_local int t_depth = 0;
            int g_prot = PROT_READ; // PROT_NONE to log reads as well
            struct sigaction g_oldSegv{}, g_oldTrap{};
            bool g_installed = false;

            void protect(bool on)
            {
                if (g_pageHi > g_pageLo)
                    mprotect(reinterpret_cast<void *>(g_pageLo), g_pageHi - g_pageLo, on ? g_prot : PROT_READ | PROT_WRITE);
            }

            void onSegv(int sig, siginfo_t *si, void *uc)
            {
                const uintptr_t a = reinterpret_cast<uintptr_t>(si->si_addr);
                if (a < g_pageLo || a >= g_pageHi)
                {
                    // not ours: hand it on
                    if (g_oldSegv.sa_flags & SA_SIGINFO && g_oldSegv.sa_sigaction)
                        return g_oldSegv.sa_sigaction(sig, si, uc);
                    std::signal(SIGSEGV, SIG_DFL);
                    return;
                }
                auto *ctx = static_cast<ucontext_t *>(uc);
                const uintptr_t page = a & ~uintptr_t(4095);
                mprotect(reinterpret_cast<void *>(page), 4096, PROT_READ | PROT_WRITE);
                t_reprotect = page;
                const uint32_t ga = static_cast<uint32_t>(a - reinterpret_cast<uintptr_t>(g_ram));
                t_log = ga + 16 > g_lo && ga < g_hi; // a write of up to 16 bytes from here can touch the range
                t_addr = ga;
                t_rip = static_cast<uintptr_t>(ctx->uc_mcontext.gregs[REG_RIP]);
                t_depth = t_log ? backtrace(t_stack, 8) : 0; // [0] handler, [1] signal frame, [2] the faulting function's caller...
                ctx->uc_mcontext.gregs[REG_EFL] |= 0x100; // trap after this instruction
            }

            void onTrap(int sig, siginfo_t *si, void *uc)
            {
                auto *ctx = static_cast<ucontext_t *>(uc);
                if (!t_reprotect)
                {
                    if (g_oldTrap.sa_flags & SA_SIGINFO && g_oldTrap.sa_sigaction)
                        return g_oldTrap.sa_sigaction(sig, si, uc);
                    return;
                }
                ctx->uc_mcontext.gregs[REG_EFL] &= ~0x100;
                if (t_log)
                {
                    const size_t i = g_count.fetch_add(1);
                    if (i < kMax)
                    {
                        uint32_t v = 0;
                        const uint32_t at = std::max(t_addr, g_lo) & ~3u;
                        std::memcpy(&v, g_ram + at, 4);
                        g_hits[i] = Hit{g_tick.load(), t_rip, t_addr, v, {}};
                        for (int k = 0; k < 6; ++k)
                            g_hits[i].stack[k] = k + 2 < t_depth ? t_stack[k + 2] : nullptr;
                    }
                }
                if (g_pageHi > g_pageLo)
                    mprotect(reinterpret_cast<void *>(t_reprotect), 4096, g_prot);
                t_reprotect = 0;
            }

            void start(uint8_t *ram, uint32_t addr, uint32_t len, bool reads)
            {
                protect(false);
                g_prot = reads ? PROT_NONE : PROT_READ;
                g_ram = ram;
                g_lo = addr;
                g_hi = addr + std::max<uint32_t>(len, 1);
                g_pageLo = (reinterpret_cast<uintptr_t>(ram) + g_lo) & ~uintptr_t(4095);
                g_pageHi = ((reinterpret_cast<uintptr_t>(ram) + g_hi) + 4095) & ~uintptr_t(4095);
                if (!g_installed)
                {
                    struct sigaction sa{};
                    sa.sa_flags = SA_SIGINFO | SA_NODEFER;
                    sa.sa_sigaction = onSegv;
                    sigaction(SIGSEGV, &sa, &g_oldSegv);
                    sa.sa_sigaction = onTrap;
                    sigaction(SIGTRAP, &sa, &g_oldTrap);
                    g_installed = true;
                }
                protect(true);
            }

            void stop()
            {
                protect(false);
                g_pageLo = g_pageHi = 0;
            }
        }

        struct Control
        {
            std::FILE *in = nullptr, *out = nullptr;
            bool on = false, override = false, waitState = false;
            uint64_t stopAt = 0;
            Entry pad{};
        };

        Control &control()
        {
            static Control c = [] {
                Control c;
                if (const char *p = env("PS2X_CTL"))
                {
                    c.in = std::fopen((std::string(p) + ".in").c_str(), "r");
                    c.out = std::fopen((std::string(p) + ".out").c_str(), "w");
                    c.on = c.in && c.out;
                    // Unbuffered: in long runs a byte of the stdio read buffer was found with its low five bits
                    // cleared (a path "start.state" arrived as "start.stat`"), a stray write elsewhere in the
                    // runtime. Commands are short, so reading them byte by byte costs nothing.
                    if (c.in)
                        std::setvbuf(c.in, nullptr, _IONBF, 0);
                    std::cerr << "[ctl] " << (c.on ? "connected to " : "cannot open ") << p << std::endl;
                }
                return c;
            }();
            return c;
        }

        void serveControl(PS2Runtime &runtime, uint64_t tick)
        {
            Control &c = control();
            if (!c.on)
                return;
            if (c.waitState)
            {
                if (savestate::pending())
                    return;
                c.waitState = false;
                c.stopAt = tick;
            }
            watch::g_tick = tick;
            if (tick < c.stopAt)
                return;
            std::fprintf(c.out, "ok %" PRIu64 "\n", tick);
            std::fflush(c.out);
            char line[1024];
            while (std::fgets(line, sizeof line, c.in))
            {
                if (std::strchr(line, '`'))
                    std::fprintf(stderr, "[ctl] odd byte in command: %s", line);
                char cmd[16] = {}, arg[1000] = {};
                std::sscanf(line, "%15s %999[^\n]", cmd, arg);
                const std::string k = cmd;
                if (k == "step")
                {
                    c.stopAt = tick + std::max<uint64_t>(1, std::strtoull(arg, nullptr, 10));
                    return;
                }
                if (k == "go")
                {
                    c.on = false;
                    return;
                }
                if (k == "save" || k == "load")
                {
                    k == "save" ? savestate::requestSave(arg) : savestate::requestLoad(arg);
                    c.waitState = true;
                    return;
                }
                if (k == "pad")
                {
                    unsigned b = 0, lx = 0x80, ly = 0x80, rx = 0x80, ry = 0x80;
                    c.override = arg[0] != '-' && std::sscanf(arg, "%x %x %x %x %x", &b, &lx, &ly, &rx, &ry) >= 1;
                    c.pad = Entry{tick, static_cast<uint16_t>(b), static_cast<uint8_t>(lx), static_cast<uint8_t>(ly),
                                  static_cast<uint8_t>(rx), static_cast<uint8_t>(ry)};
                    std::fprintf(c.out, "ok %" PRIu64 "\n", tick);
                }
                else if (k == "peek")
                {
                    unsigned addr = 0, n = 0;
                    std::sscanf(arg, "%x %u", &addr, &n);
                    addr &= PS2_RAM_SIZE - 1;
                    n = std::min<unsigned>(n, PS2_RAM_SIZE - addr);
                    const uint8_t *ram = runtime.memory().getRDRAM();
                    for (unsigned i = 0; i < n; ++i)
                        std::fprintf(c.out, "%02x", ram[addr + i]);
                    std::fprintf(c.out, "\n");
                }
                else if (k == "hash")
                {
                    const uint8_t *ram = runtime.memory().getRDRAM();
                    unsigned from = 0, len = PS2_RAM_SIZE;
                    std::sscanf(arg, "%x %x", &from, &len);
                    from &= (PS2_RAM_SIZE - 1) & ~7u;
                    len = std::min<unsigned>(len, PS2_RAM_SIZE - from) & ~7u;
                    uint64_t h = 0xcbf29ce484222325ull;
                    for (uint32_t i = from; i < from + len; i += 8)
                    {
                        uint64_t w;
                        std::memcpy(&w, ram + i, 8);
                        h = (h ^ w) * 0x100000001b3ull;
                    }
                    std::fprintf(c.out, "%016" PRIx64 "\n", h);
                }
                else if (k == "watch")
                {
                    unsigned addr = 0, n = 4;
                    char mode[4] = {};
                    std::sscanf(arg, "%x %x %3s", &addr, &n, mode);
                    watch::start(runtime.memory().getRDRAM(), addr & (PS2_RAM_SIZE - 1), n, mode[0] == 'r');
                    std::fprintf(c.out, "ok %" PRIu64 "\n", tick);
                }
                else if (k == "unwatch")
                {
                    watch::stop();
                    std::fprintf(c.out, "ok %" PRIu64 "\n", tick);
                }
                else if (k == "hits")
                {
                    // one line per logged write: <vsync> <host offset of the writing instruction> <addr> <value>,
                    // then "end"; the log is cleared
                    Dl_info info{};
                    uintptr_t base = 0;
                    if (dladdr(reinterpret_cast<void *>(&watch::start), &info))
                        base = reinterpret_cast<uintptr_t>(info.dli_fbase);
                    const size_t n = std::min(watch::g_count.load(), watch::kMax);
                    for (size_t i = 0; i < n; ++i)
                    {
                        const auto &h = watch::g_hits[i];
                        std::fprintf(c.out, "%" PRIu64 " %zx %x %x", h.tick, h.rip - base, h.addr, h.value);
                        for (void *f : h.stack)
                            if (f)
                                std::fprintf(c.out, " %zx", reinterpret_cast<uintptr_t>(f) - base);
                        std::fprintf(c.out, "\n");
                    }
                    watch::g_count = 0;
                    std::fprintf(c.out, "end\n");
                }
                else if (k == "dump")
                {
                    if (std::FILE *f = std::fopen(arg, "wb"))
                    {
                        std::fwrite(runtime.memory().getRDRAM(), 1, PS2_RAM_SIZE, f);
                        std::fclose(f);
                    }
                    std::fprintf(c.out, "ok %" PRIu64 "\n", tick);
                }
                else
                    std::fprintf(c.out, "err %s\n", cmd);
                std::fflush(c.out);
            }
            c.on = false; // the tool went away
        }
#else
        void serveControl(PS2Runtime &, uint64_t) {} // PS2X_CTL is Linux x86-64 only
#endif
    }

    void onVBlank(PS2Runtime &runtime, uint64_t tick, uint64_t eeCycle)
    {
        g_tick.store(tick, std::memory_order_relaxed);
        {
            std::lock_guard lock(g_mutex);
            onVBlankLocked(runtime, tick, eeCycle);
        }
        serveControl(runtime, tick);
#if defined(PS2X_MOVIE_CTL)
        Control &c = control();
        if (c.on && c.override)
            apply(c.pad);
#endif
    }

    namespace
    {
    void onVBlankLocked(PS2Runtime &runtime, uint64_t tick, uint64_t eeCycle)
    {
        State &s = loaded();
        for (const auto &hook : s.hooks)
            hook(tick);

        if (!s.play.empty() && !s.ended)
        {
            // A state loaded mid-movie can move the tick backwards or forwards: find the line in force.
            if (s.next > 0 && s.play[s.next - 1].tick > tick)
                s.next = 0;
            while (s.next < s.play.size() && s.play[s.next].tick <= tick)
                ++s.next;
            if (s.next > 0)
                apply(s.play[s.next - 1]);
            else
                apply(Entry{tick, 0, 0x80, 0x80, 0x80, 0x80});
            if (s.next == s.play.size() && tick > s.play.back().tick)
            {
                // Past the last line: hand the pad back to the player (and, when recording too, record from here).
                s.ended = true;
                s.haveLast = true;
                s.last = s.play.back();
                std::cerr << "[movie] ended at vsync " << tick << "; live input from here" << std::endl;
            }
        }
        if (s.play.empty() || s.ended)
        {
            uint16_t buttons = 0xFFFF;
            uint8_t lx = 0x80, ly = 0x80, rx = 0x80, ry = 0x80;
            ps2_stubs::readLivePadInput(&runtime, buttons, lx, ly, rx, ry);
            const Entry e{tick, static_cast<uint16_t>(~buttons), lx, ly, rx, ry};
            // The game sees exactly what is written down: the sampled input holds for the whole frame.
            apply(e);
            if (s.record && s.prevTick != 0 && tick <= s.prevTick)
            {
                // A state from earlier in the run was loaded (F7): the movie goes back with it, and what was
                // recorded after that point is dropped (re-recording).
                while (!s.recorded.empty() && s.recorded.back().tick >= tick)
                    s.recorded.pop_back();
                rewriteRecord(s);
                s.haveLast = !s.recorded.empty();
                if (s.haveLast)
                    s.last = s.recorded.back();
                std::cerr << "[movie] rewound to vsync " << tick << " (rerecord " << ++s.rerecords << ")" << std::endl;
            }
            if (s.record && (!s.haveLast || e.buttons != s.last.buttons || e.lx != s.last.lx || e.ly != s.last.ly ||
                e.rx != s.last.rx || e.ry != s.last.ry))
            {
                writeEntry(s.record, e);
                std::fflush(s.record);
                s.recorded.push_back(e);
                s.last = e;
                s.haveLast = true;
            }
        }
        s.prevTick = tick;

        // PS2X_MOVIE_DUMP=<tick>,<tick>...: EE RAM at those vblanks to ram_<tick>.bin (for finding where runs part).
        static const std::vector<uint64_t> s_dumps = [] {
            std::vector<uint64_t> v;
            if (const char *d = env("PS2X_MOVIE_DUMP"))
                for (const char *p = d; *p;)
                {
                    char *end = nullptr;
                    v.push_back(std::strtoull(p, &end, 10));
                    if (end == p)
                        break;
                    p = *end == ',' ? end + 1 : end;
                }
            return v;
        }();
        for (const uint64_t at : s_dumps)
            if (at == tick)
                if (std::FILE *f = std::fopen(("ram_" + std::to_string(tick) + ".bin").c_str(), "wb"))
                {
                    std::fwrite(runtime.memory().getRDRAM(), 1, PS2_RAM_SIZE, f);
                    std::fclose(f);
                }

        if (s.hashLog && tick % s.hashEvery == 0u)
        {
            // "<vsync> <EE RAM hash> <EE cycle> <scratchpad hash> <IOP RAM hash>": the first column pair is what runs
            // are compared on; the rest says which part of the machine parted first.
            PS2Memory &m = runtime.memory();
            std::fprintf(s.hashLog, "%llu %016llx %llu %016llx %016llx\n", static_cast<unsigned long long>(tick),
                         static_cast<unsigned long long>(hashRam(m.getRDRAM())), static_cast<unsigned long long>(eeCycle),
                         static_cast<unsigned long long>(hashRam(m.getScratchpad(), PS2_SCRATCHPAD_SIZE)),
                         static_cast<unsigned long long>(m.getIOPRAM() ? hashRam(m.getIOPRAM(), 2u * 1024u * 1024u) : 0u));
            std::fflush(s.hashLog);
        }
    }
    }
}
