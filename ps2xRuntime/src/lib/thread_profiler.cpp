// Minimal sampling profiler for one thread (Linux), for environments where perf is not
// available. PS2X_PROFILE=1 samples the calling thread's instruction pointer 1000 times per
// second of wall time (so time blocked in syscalls shows up too) and every
// PS2X_PROFILE_EVERY seconds (default 20) prints the hottest functions of that interval,
// resolved with dladdr + addr2line. PS2X_PROFILE_CALLERS=1 also reports who called the hottest leaf
// functions (memcpy, memcmp, memset, memmove): their return address is still on top of the stack.
// PS2X_PROFILE_STACK=1 instead reports the caller of every hot function: the first word on the interrupted
// stack that points just after a call instruction in the executable (no unwinding, safe in the handler).
// PS2X_PROFILE_OUTER=1 names each sample by the function its code was inlined into (by default the innermost
// inlined function, so a resize() inlined in several places shows as one std::vector function).
#include <dlfcn.h>
#include <link.h>
#include <signal.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace ps2x::perf
{
    extern std::atomic<uint64_t> profileVblank; // EeScheduler.cpp
}

namespace
{
    constexpr size_t kSlots = 1u << 16;
    std::atomic<uintptr_t> g_pcs[kSlots];
    std::atomic<uint32_t> g_counts[kSlots];
    std::atomic<uint64_t> g_dropped{0};
    std::atomic<uint64_t> g_samples{0};
    bool g_callers = false;
    // PS2X_PROFILE_RAW=<file>: every sample as (vertical blank, pc, caller), written at each report, to profile
    // heavy frames apart from the others (match with the [ft] lines of PS2X_FRAME_TRACE=1).
    struct RawSample
    {
        uint64_t vblank, pc, caller, caller2;
    };
    constexpr size_t kRawMax = 1u << 20;
    RawSample *g_raw = nullptr;
    std::atomic<size_t> g_rawCount{0};
    size_t g_rawWritten = 0;
    FILE *g_rawFile = nullptr;
    bool g_stack = false; // callers by stack scan, for every function
    bool g_outer = false; // PS2X_PROFILE_OUTER=1: name samples by the function code was inlined into
    uintptr_t g_textLo = 0, g_textHi = 0; // the executable's code

    bool afterCall(uintptr_t r)
    {
        if (r < g_textLo + 8 || r >= g_textHi)
            return false;
        const auto *b = reinterpret_cast<const uint8_t *>(r);
        if (b[-5] == 0xE8)
            return true; // call rel32
        // call r/m64 (FF /2) in its usual encodings: register, [reg], [reg+d8], [reg+d32], with a REX or SIB byte
        for (int len = 2; len <= 8; ++len)
            if (b[-len] == 0xFF && ((b[-len + 1] >> 3) & 7) == 2)
            {
                const uint8_t mod = b[-len + 1] >> 6, rm = b[-len + 1] & 7;
                const int want = 2 + (mod != 3 && rm == 4) + (mod == 1 ? 1 : mod == 2 ? 4 : (mod == 0 && rm == 5) ? 4 : 0);
                if (want == len)
                    return true;
            }
        return false;
    }
    constexpr size_t kCallerSlots = 1u << 14;
    std::atomic<uintptr_t> g_callerPc[kCallerSlots], g_callerRet[kCallerSlots];
    std::atomic<uint32_t> g_callerCounts[kCallerSlots];

    void countCaller(uintptr_t pc, uintptr_t ret)
    {
        size_t i = ((pc ^ (ret << 1)) >> 2) * 0x9E3779B97F4A7C15ull >> 50;
        for (size_t probe = 0; probe < 32; ++probe, i = (i + 1) & (kCallerSlots - 1))
        {
            uintptr_t cur = g_callerPc[i].load(std::memory_order_relaxed);
            if (cur == 0 && g_callerPc[i].compare_exchange_strong(cur, pc, std::memory_order_relaxed))
            {
                g_callerRet[i].store(ret, std::memory_order_relaxed);
                g_callerCounts[i].fetch_add(1, std::memory_order_relaxed);
                return;
            }
            if (cur == pc && g_callerRet[i].load(std::memory_order_relaxed) == ret)
            {
                g_callerCounts[i].fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
    }

    void onSample(int, siginfo_t *, void *ucv)
    {
        auto *uc = static_cast<ucontext_t *>(ucv);
#if defined(__x86_64__)
        const uintptr_t pc = static_cast<uintptr_t>(uc->uc_mcontext.gregs[REG_RIP]);
#elif defined(__aarch64__)
        const uintptr_t pc = static_cast<uintptr_t>(uc->uc_mcontext.pc);
#else
        const uintptr_t pc = 0;
#endif
        g_samples.fetch_add(1, std::memory_order_relaxed);
#if defined(__x86_64__)
        if (g_stack || g_raw)
        {
            const auto *sp = reinterpret_cast<const uintptr_t *>(uc->uc_mcontext.gregs[REG_RSP]);
            uintptr_t caller = 0, caller2 = 0;
            int k = 0;
            for (; k < 96 && caller == 0; ++k)
                if (afterCall(sp[k]))
                    caller = sp[k];
            if (g_raw)
                for (; k < 160 && caller2 == 0; ++k)
                    if (afterCall(sp[k]))
                        caller2 = sp[k];
            if (g_stack)
                countCaller(pc, caller);
            if (g_raw)
            {
                const size_t n = g_rawCount.load(std::memory_order_relaxed);
                if (n < kRawMax)
                {
                    g_raw[n] = {ps2x::perf::profileVblank.load(std::memory_order_relaxed), pc, caller, caller2};
                    g_rawCount.store(n + 1u, std::memory_order_release);
                }
            }
        }
        else if (g_callers)
            countCaller(pc, *reinterpret_cast<const uintptr_t *>(uc->uc_mcontext.gregs[REG_RSP]));
#endif
        size_t i = (pc >> 2) * 0x9E3779B97F4A7C15ull >> 48;
        for (size_t probe = 0; probe < 64; ++probe, i = (i + 1) & (kSlots - 1))
        {
            uintptr_t cur = g_pcs[i].load(std::memory_order_relaxed);
            if (cur == 0)
            {
                if (g_pcs[i].compare_exchange_strong(cur, pc, std::memory_order_relaxed) || cur == pc)
                {
                    g_counts[i].fetch_add(1, std::memory_order_relaxed);
                    return;
                }
            }
            if (cur == pc)
            {
                g_counts[i].fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
        g_dropped.fetch_add(1, std::memory_order_relaxed);
    }

    // Function name for each pc: dladdr for exported symbols, addr2line for the rest.
    // outer: the function an address is in, not the innermost function inlined there (callers).
    std::unordered_map<uintptr_t, std::string> resolve(const std::vector<uintptr_t> &pcs, bool outer = false)
    {
        std::unordered_map<uintptr_t, std::string> out;
        std::map<std::string, std::vector<std::pair<uintptr_t, uintptr_t>>> byModule; // file -> (pc, offset)
        // Names from another module get its file name: in a stripped library (the GL driver) its own code is named
        // after whatever symbol it exports before it (libgallium: __vaDriverInit_1_23, and its own
        // std::vector<unsigned int>::_M_default_append), which reads like code of ours.
        Dl_info self{};
        const std::string selfFile = dladdr(reinterpret_cast<void *>(&g_stack), &self) && self.dli_fname ? self.dli_fname : "";
        auto label = [&](std::string name, const char *file) {
            if (file && selfFile != file)
            {
                const char *slash = std::strrchr(file, '/');
                name += std::string(" [") + (slash ? slash + 1 : file) + "]";
            }
            return name;
        };
        for (uintptr_t pc : pcs)
        {
            Dl_info info{};
            if (dladdr(reinterpret_cast<void *>(pc), &info) == 0 || !info.dli_fname)
            {
                out[pc] = "?";
                continue;
            }
            if (info.dli_sname)
            {
                out[pc] = label(info.dli_sname, info.dli_fname);
                continue;
            }
            byModule[info.dli_fname].emplace_back(pc, pc - reinterpret_cast<uintptr_t>(info.dli_fbase));
        }
        for (auto &[file, list] : byModule)
        {
            char tmpl[] = "/tmp/ps2x_prof_XXXXXX";
            const int fd = mkstemp(tmpl);
            if (fd < 0)
                continue;
            FILE *f = fdopen(fd, "w");
            for (const auto &[pc, off] : list)
                std::fprintf(f, "0x%lx\n", static_cast<unsigned long>(off));
            std::fclose(f);
            const std::string cmd = std::string(outer ? "addr2line -a -i -f -C -e '" : "addr2line -f -C -e '") + file + "' < " + tmpl;
            if (outer)
            {
                // -a: each address line, then its inline chain innermost first; the last name is the function.
                if (FILE *p = popen(cmd.c_str(), "r"))
                {
                    char line[1024];
                    size_t k = 0;
                    std::string last;
                    bool have = false, nameNext = false;
                    auto finish = [&] { if (have && k < list.size()) out[list[k++].first] = last == "??" || last.empty() ? "?" : label(last, file.c_str()); };
                    while (std::fgets(line, sizeof(line), p))
                    {
                        std::string s(line);
                        while (!s.empty() && (s.back() == '\n' || s.back() == '\r'))
                            s.pop_back();
                        if (s.rfind("0x", 0) == 0 && s.find(':') == std::string::npos)
                        {
                            finish();
                            have = true;
                            last.clear();
                            nameNext = true;
                            continue;
                        }
                        if (nameNext)
                            last = s;
                        nameNext = !nameNext;
                    }
                    finish();
                    pclose(p);
                }
                unlink(tmpl);
                continue;
            }
            if (FILE *p = popen(cmd.c_str(), "r"))
            {
                char fn[1024], loc[1024];
                for (const auto &[pc, off] : list)
                {
                    if (!std::fgets(fn, sizeof(fn), p) || !std::fgets(loc, sizeof(loc), p))
                        break;
                    std::string name(fn);
                    while (!name.empty() && (name.back() == '\n' || name.back() == '\r'))
                        name.pop_back();
                    if (name == "??")
                    {
                        const char *slash = std::strrchr(file.c_str(), '/');
                        name = std::string("[") + (slash ? slash + 1 : file.c_str()) + "]";
                    }
                    else
                        name = label(name, file.c_str());
                    out[pc] = name;
                }
                pclose(p);
            }
            unlink(tmpl);
        }
        return out;
    }

    void reporter(unsigned everySec)
    {
        std::vector<uint32_t> last(kSlots, 0u);
        uint64_t lastSamples = 0;
        for (;;)
        {
            std::this_thread::sleep_for(std::chrono::seconds(everySec));
            std::vector<std::pair<uintptr_t, uint32_t>> delta;
            for (size_t i = 0; i < kSlots; ++i)
            {
                const uintptr_t pc = g_pcs[i].load(std::memory_order_relaxed);
                const uint32_t c = g_counts[i].load(std::memory_order_relaxed);
                if (pc != 0 && c != last[i])
                    delta.emplace_back(pc, c - last[i]);
                last[i] = c;
            }
            if (g_raw && g_rawFile)
            {
                const size_t end = g_rawCount.load(std::memory_order_acquire);
                std::vector<uintptr_t> rawPcs;
                for (size_t k = g_rawWritten; k < end; ++k)
                {
                    rawPcs.push_back(g_raw[k].pc);
                    if (g_raw[k].caller)
                        rawPcs.push_back(g_raw[k].caller - 1u);
                    if (g_raw[k].caller2)
                        rawPcs.push_back(g_raw[k].caller2 - 1u);
                }
                const auto rawNames = resolve(rawPcs);
                auto nameOf = [&](uintptr_t pc) { auto it = rawNames.find(pc); return it != rawNames.end() ? it->second : std::string("?"); };
                for (size_t k = g_rawWritten; k < end; ++k)
                    std::fprintf(g_rawFile, "%llu\t%s\t%s\t%s\n", (unsigned long long)g_raw[k].vblank, nameOf(g_raw[k].pc).c_str(),
                                 g_raw[k].caller ? nameOf(g_raw[k].caller - 1u).c_str() : "-",
                                 g_raw[k].caller2 ? nameOf(g_raw[k].caller2 - 1u).c_str() : "-");
                std::fflush(g_rawFile);
                g_rawWritten = end;
            }
            const uint64_t samples = g_samples.load();
            const uint64_t n = samples - lastSamples;
            lastSamples = samples;
            std::vector<uintptr_t> pcs;
            for (const auto &d : delta)
                pcs.push_back(d.first);
            const auto names = resolve(pcs, g_outer);
            std::unordered_map<std::string, uint64_t> byName;
            for (const auto &[pc, c] : delta)
                byName[names.count(pc) ? names.at(pc) : "?"] += c;
            std::vector<std::pair<uint64_t, std::string>> top;
            for (auto &[name, c] : byName)
                top.emplace_back(c, name);
            std::sort(top.rbegin(), top.rend());
            std::fprintf(stderr, "[profile] last %us: %llu samples (dropped total %llu)\n", everySec,
                         static_cast<unsigned long long>(n), static_cast<unsigned long long>(g_dropped.load()));
            for (size_t i = 0; i < top.size() && i < 30; ++i)
                std::fprintf(stderr, "[profile] %5.1f%% %s\n", n ? 100.0 * static_cast<double>(top[i].first) / static_cast<double>(n) : 0.0,
                             top[i].second.substr(0, 160).c_str());
            if (!g_callers)
                continue;
            static std::vector<uint32_t> lastCallers(kCallerSlots, 0u);
            std::vector<std::pair<uintptr_t, uintptr_t>> pairs;
            std::vector<uint32_t> counts;
            std::vector<uintptr_t> callerPcs;
            for (size_t i = 0; i < kCallerSlots; ++i)
            {
                const uintptr_t pc = g_callerPc[i].load(std::memory_order_relaxed);
                const uint32_t c = g_callerCounts[i].load(std::memory_order_relaxed);
                if (pc != 0 && c != lastCallers[i])
                {
                    pairs.emplace_back(pc, g_callerRet[i].load(std::memory_order_relaxed));
                    counts.push_back(c - lastCallers[i]);
                    callerPcs.push_back(pc);
                    callerPcs.push_back(pairs.back().second);
                }
                lastCallers[i] = c;
            }
            const auto callerNames = resolve(callerPcs);
            std::vector<uintptr_t> rets;
            for (const auto &pr : pairs)
                rets.push_back(pr.second);
            const auto outerNames = resolve(rets, true);
            std::unordered_map<std::string, uint64_t> byPair;
            for (size_t k = 0; k < pairs.size(); ++k)
            {
                const std::string fn = callerNames.count(pairs[k].first) ? callerNames.at(pairs[k].first) : "?";
                if (!g_stack && fn.find("memcpy") == std::string::npos && fn.find("memcmp") == std::string::npos &&
                    fn.find("memset") == std::string::npos && fn.find("memmove") == std::string::npos)
                    continue;
                const std::string caller = outerNames.count(pairs[k].second) ? outerNames.at(pairs[k].second) : "?";
                byPair[fn.substr(0, 70) + " <- " + caller.substr(0, 110)] += counts[k];
            }
            std::vector<std::pair<uint64_t, std::string>> topPairs;
            for (auto &[name, c] : byPair)
                topPairs.emplace_back(c, name);
            std::sort(topPairs.rbegin(), topPairs.rend());
            for (size_t i = 0; i < topPairs.size() && i < (g_stack ? 40u : 15u); ++i)
                std::fprintf(stderr, "[profile:caller] %5.1f%% %s\n", n ? 100.0 * static_cast<double>(topPairs[i].first) / static_cast<double>(n) : 0.0,
                             topPairs[i].second.c_str());
        }
    }
}

namespace ps2x
{
    // Starts sampling the calling thread when PS2X_PROFILE is set and PS2X_PROFILE_THREAD names this thread
    // ("game", the default, or "gs" for the GPU command thread). Only one thread is sampled per run.
    void startThreadProfiler(const char *thread)
    {
        const char *env = std::getenv("PS2X_PROFILE");
        if (!env || !*env || env[0] == '0')
            return;
        const char *which = std::getenv("PS2X_PROFILE_THREAD");
        if (std::strcmp(which && *which ? which : "game", thread) != 0)
            return;
        g_stack = std::getenv("PS2X_PROFILE_STACK") != nullptr;
        g_outer = std::getenv("PS2X_PROFILE_OUTER") != nullptr;
        if (const char *raw = std::getenv("PS2X_PROFILE_RAW"); raw && *raw)
        {
            g_rawFile = std::fopen(raw, "w");
            if (g_rawFile)
                g_raw = new RawSample[kRawMax];
        }
        g_callers = g_stack || std::getenv("PS2X_PROFILE_CALLERS") != nullptr;
        if (g_stack || g_raw)
            dl_iterate_phdr([](dl_phdr_info *info, size_t, void *) -> int {
                if (info->dlpi_name && info->dlpi_name[0])
                    return 0; // the executable comes first, with an empty name
                for (int k = 0; k < info->dlpi_phnum; ++k)
                    if (info->dlpi_phdr[k].p_type == PT_LOAD && (info->dlpi_phdr[k].p_flags & PF_X))
                    {
                        g_textLo = info->dlpi_addr + info->dlpi_phdr[k].p_vaddr;
                        g_textHi = g_textLo + info->dlpi_phdr[k].p_memsz;
                    }
                return 1;
            }, nullptr);
        unsigned every = 20;
        if (const char *e = std::getenv("PS2X_PROFILE_EVERY"))
            every = std::max(1, std::atoi(e));
        struct sigaction sa{};
        sa.sa_sigaction = &onSample;
        sa.sa_flags = SA_SIGINFO | SA_RESTART;
        sigemptyset(&sa.sa_mask);
        sigaction(SIGPROF, &sa, nullptr);
        sigevent sev{};
        sev.sigev_notify = SIGEV_THREAD_ID;
        sev.sigev_signo = SIGPROF;
        sev._sigev_un._tid = static_cast<pid_t>(syscall(SYS_gettid));
        timer_t timer;
        if (timer_create(CLOCK_MONOTONIC, &sev, &timer) != 0)
        {
            std::fprintf(stderr, "[profile] timer_create failed\n");
            return;
        }
        itimerspec its{};
        its.it_interval.tv_nsec = 1000000; // 1 kHz
        its.it_value.tv_nsec = 1000000;
        timer_settime(timer, 0, &its, nullptr);
        std::thread(reporter, every).detach();
        std::fprintf(stderr, "[profile] sampling the %s thread at 1 kHz, report every %us\n", thread, every);
    }
}
