// PS2X_VU1_LOG=1: catalogue of VU1 micro-memory uploads and entry points.
#include "ps2_vu1_native.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace ps2x::vu1
{
    namespace
    {
        struct EntryStats
        {
            uint64_t runs = 0, cycles = 0;
            double micros = 0.0;
        };
        std::map<std::tuple<uint32_t, uint32_t, uint64_t>, uint64_t> s_uploads; // dest, bytes, hash -> count
        std::map<std::tuple<uint64_t, uint32_t, bool>, EntryStats> s_entries;   // image, pc, resumed
        std::map<uint64_t, uint64_t> s_images;
        uint64_t s_generation = ~0ull, s_imageHash = 0, s_events = 0;
        uint64_t s_runTotal = 0;
        double s_microsTotal = 0;

        void report()
        {
            std::fprintf(stderr, "[vu1-log] uploads=%zu images=%zu runs=%llu ms=%.1f\n", s_uploads.size(),
                         s_images.size(), (unsigned long long)s_runTotal, s_microsTotal / 1000.0);
            for (const auto &[key, count] : s_uploads)
                std::fprintf(stderr, "[vu1-log] upload dest=0x%04x bytes=%u hash=%016llx count=%llu\n",
                             std::get<0>(key), std::get<1>(key), (unsigned long long)std::get<2>(key),
                             (unsigned long long)count);
            std::vector<std::pair<decltype(s_entries)::key_type, EntryStats>> rows(s_entries.begin(), s_entries.end());
            std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) { return a.second.micros > b.second.micros; });
            for (const auto &[key, stats] : rows)
                std::fprintf(stderr, "[vu1-log] entry image=%016llx pc=0x%04x %s runs=%llu cycles=%llu ms=%.1f\n",
                             (unsigned long long)std::get<0>(key), std::get<1>(key),
                             std::get<2>(key) ? "MSCNT" : "MSCAL", (unsigned long long)stats.runs,
                             (unsigned long long)stats.cycles, stats.micros / 1000.0);
        }
    }

    uint64_t hashBytes(const uint8_t *data, uint32_t bytes)
    {
        uint64_t hash = 0xcbf29ce484222325ull; // FNV-1a 64
        for (uint32_t i = 0; i < bytes; ++i)
            hash = (hash ^ data[i]) * 0x100000001b3ull;
        return hash;
    }

    bool logEnabled()
    {
        static const bool enabled = std::getenv("PS2X_VU1_LOG") != nullptr;
        return enabled;
    }

    void logUpload(uint32_t dest, const uint8_t *data, uint32_t bytes)
    {
        uint64_t &count = s_uploads[{dest, bytes, hashBytes(data, bytes)}];
        if (count++ == 0)
            std::fprintf(stderr, "[vu1-log] first upload dest=0x%04x bytes=%u hash=%016llx afterRuns=%llu\n", dest, bytes,
                         (unsigned long long)hashBytes(data, bytes), (unsigned long long)s_runTotal);
    }

    void logEntry(const uint8_t *code, uint32_t codeSize, uint64_t generation,
                  uint32_t pc, bool resumed, uint32_t, uint64_t cycles, double micros)
    {
        if (generation != s_generation)
        {
            s_generation = generation;
            s_imageHash = hashBytes(code, codeSize);
            if (s_images[s_imageHash]++ == 0)
            {
                char name[64];
                std::snprintf(name, sizeof(name), "vu1_%016llx.bin", (unsigned long long)s_imageHash);
                if (std::FILE *f = std::fopen(name, "wb"))
                {
                    std::fwrite(code, 1, codeSize, f);
                    std::fclose(f);
                }
                std::fprintf(stderr, "[vu1-log] new image %s afterRuns=%llu\n", name, (unsigned long long)s_runTotal);
            }
        }
        EntryStats &stats = s_entries[{s_imageHash, pc, resumed}];
        ++stats.runs;
        stats.cycles += cycles;
        stats.micros += micros;
        ++s_runTotal;
        s_microsTotal += micros;
        if ((++s_events % 20000u) == 0)
            report();
    }
}
