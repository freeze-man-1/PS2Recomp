// Runs every translated VU1 program and the interpreter on the same inputs and compares the results.
//   ps2x_vu1check imagesDir rounds [dump...]
// imagesDir: NN.bin from tools/vu1/extract_mpg.py. dump: PS2X_VU1_DUMP records of real runs. Programs of one family share
// their memory layout, so the records are valid inputs for all of them; they are also perturbed (positions, flags).
#include "runtime/gs/gs_frontend.h"
#include "runtime/ps2_memory.h"
#include "runtime/ps2_vu1.h"
#include "vu/programs/auto_common.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace ps2x::vu1;
namespace ps2x::vu1
{
#define X(name) const AutoProgram &name##Program();
#include "vu/programs/program_list.inc"
#undef X
}

namespace
{
    struct Record
    {
        uint32_t head[4]; // tag, pc, top, itop
        float vf[32][4];
        int32_t vi[16];
        uint8_t data[16384];
    };
    std::vector<uint8_t> readFile(const std::string &path)
    {
        std::vector<uint8_t> bytes;
        if (std::FILE *f = std::fopen(path.c_str(), "rb"))
        {
            std::fseek(f, 0, SEEK_END);
            bytes.resize(size_t(std::ftell(f)));
            std::rewind(f);
            if (std::fread(bytes.data(), 1, bytes.size(), f) != bytes.size())
                bytes.clear();
            std::fclose(f);
        }
        return bytes;
    }
    std::vector<std::vector<uint8_t>> *s_packets = nullptr;
}

int main(int argc, char **argv)
{
    if (argc < 3)
        return 2;
    const int rounds = std::atoi(argv[2]);
    std::vector<Record> records;
    for (int a = 3; a < argc; ++a)
    {
        const std::vector<uint8_t> bytes = readFile(argv[a]);
        for (size_t at = 16384; at + sizeof(Record) <= bytes.size(); at += sizeof(Record))
        {
            Record r;
            std::memcpy(&r, bytes.data() + at, sizeof(r));
            if ((r.head[0] & 0xFFu) != 'E')
                records.push_back(r);
        }
    }
    std::fprintf(stderr, "records %zu\n", records.size());
    // Which program made each record; 'S' and the resumes after it form a sequence.
    std::vector<std::string> recordName(records.size());
    {
        const AutoProgram *const all[] = {
#define X(name) &name##Program(),
#include "vu/programs/program_list.inc"
#undef X
        };
        std::map<uint32_t, std::string> byHash;
        for (size_t n = 0; n < std::size(all); ++n)
        {
            char name[32];
            std::snprintf(name, sizeof(name), "/%02zu.bin", n);
            const std::vector<uint8_t> image = readFile(std::string(argv[1]) + name);
            if (image.size() == 16384)
                byHash[uint32_t(hashBytes(image.data(), 0x200u)) << 8] = all[n]->name;
        }
        std::map<std::string, int> counts;
        for (size_t i = 0; i < records.size(); ++i)
        {
            recordName[i] = byHash[records[i].head[0] & ~0xFFu];
            if (recordName[i].empty()) // only the 2D programs are smaller than the hashed part
                recordName[i] = "im2dTriangle";
            records[i].head[0] &= 0xFFu;
            ++counts[recordName[i]];
        }
        for (const auto &[name, count] : counts)
            std::fprintf(stderr, "  %s: %d\n", name.c_str(), count);
    }
    const auto layout = [](const std::string &name) -> std::string
    {
        for (const char *prefix : {"im2d", "ptankQuad", "ptank", "skin", "nullStub"})
            if (name.rfind(prefix, 0) == 0)
                return prefix;
        return "mesh"; // position, UV, colour, normal
    };
    auto memory = std::make_unique<PS2Memory>();
    memory->initialize();
    memory->setGifPacketCallback([](const uint8_t *d, uint32_t n) { if (s_packets) s_packets->emplace_back(d, d + n); });
    auto gs = std::make_unique<GS>();
    const AutoProgram *const programs[] = {
#define X(name) &name##Program(),
#include "vu/programs/program_list.inc"
#undef X
    };
    static std::vector<std::vector<uint8_t>> images; // kept: the program lookup is keyed by address
    std::mt19937 rng(12345);
    int failedPrograms = 0;
    for (size_t n = 0; n < std::size(programs); ++n)
    {
        const AutoProgram &program = *programs[n];
        if (const char *only = std::getenv("VU1CHECK_ONLY")) // "part/parts"
        {
            unsigned part = 0, parts = 1;
            std::sscanf(only, "%u/%u", &part, &parts);
            if (n % parts != part)
            {
                images.emplace_back();
                continue;
            }
        }
        char name[32];
        std::snprintf(name, sizeof(name), "/%02zu.bin", n);
        images.push_back(readFile(std::string(argv[1]) + name));
        std::vector<uint8_t> &code = images.back();
        if (code.size() != 16384)
        {
            std::fprintf(stderr, "no image %zu\n", n);
            return 2;
        }
        if (findAuto(code.data(), 16384, 0, program.entries[0]) != &program)
        {
            std::printf("%-26s NOT FOUND\n", program.name);
            ++failedPrograms;
            continue;
        }
        auto nativeVu = std::make_unique<VU1Interpreter>(), interpVu = std::make_unique<VU1Interpreter>(), traceVu = std::make_unique<VU1Interpreter>();
        uint32_t runs = 0, compared = 0, mismatched = 0, endless = 0, kicks = 0, bailed = 0, badPacket = 0;
        std::string first;
        std::set<uint32_t> covered;
        std::vector<size_t> own; // records whose vertex layout fits this program, in order
        for (size_t i = 0; i < records.size(); ++i)
            if (layout(recordName[i]) == layout(program.name))
                own.push_back(i);
        if (own.size() > 600u) // from three parts of the recording
        {
            std::vector<size_t> some;
            for (size_t i = 0; i < own.size(); ++i)
                if (i < 200u || (i >= own.size() / 2u && i < own.size() / 2u + 200u) || i + 200u >= own.size())
                    some.push_back(own[i]);
            own = some;
        }
        const int passes = own.empty() ? 1 : 1 + rounds / 100;
        const int total = own.empty() ? rounds * 10 : int(own.size()) * passes;
        Record state{}; // what the previous run of the sequence left
        bool haveState = false;
        uint32_t statePc = 0, overflowed = 0;
        std::map<uint32_t, uint32_t> stuckAt;
        for (int k = 0; k < total; ++k)
        {
            Record r;
            const bool real = !own.empty();
            const bool perturb = k >= int(own.size());
            if (real)
            {
                r = records[own[size_t(k) % own.size()]];
                const bool same = recordName[own[size_t(k) % own.size()]] == program.name;
                if (r.head[0] == 'S')
                    haveState = false;
                else if (!same || perturb)
                {
                    if (!haveState)
                        continue;
                    // keep the registers and constants this program set up, take the new input buffer
                    std::memcpy(state.data + r.head[2] * 16u, r.data + r.head[2] * 16u,
                                std::min<size_t>(0x114u, 0x3c0u - std::min(r.head[2], 0x3c0u)) * 16u);
                    std::memcpy(state.head, r.head, sizeof(r.head));
                    r = state;
                }
                {
                    // Batch limits and input buffer size of the pipeline (vertices, qwords), from its attribute descriptor.
                    const std::string name = program.name;
                    const auto starts = [&](const char *part) { return name.rfind(part, 0) == 0; };
                    uint32_t limit = 0, size = 0;
                    if (starts("skin") && !starts("skinPersp") && !starts("skinIso"))
                        limit = 0x24, size = 0xb4;
                    else if (starts("bump") || starts("env") || starts("dual") || starts("lightmap"))
                        limit = 0x38, size = 0xe0;
                    else if (starts("uvTransform"))
                        limit = 0x44, size = 0x110;
                    else if (starts("multiPass"))
                        limit = 0x3c, size = 0xb4;
                    if (!same && limit)
                    {
                        const uint32_t top = r.head[2] ? size : 0u;
                        std::memmove(r.data + top * 16u, r.data + r.head[2] * 16u, size * 16u);
                        r.head[2] = top;
                        r.head[3] = std::min(r.head[3], limit);
                    }
                }
                if (!same && r.head[0] == 'S')
                {
                    for (uint32_t w = 0x3b8u; w < 0x3d0u; ++w)
                        for (uint32_t c = 0; c < 4u; ++c)
                        {
                            const float f = (float(rng() % 2001u) - 1000.0f) / 1000.0f;
                            std::memcpy(r.data + w * 16u + c * 4u, &f, 4);
                        }
                    // The effect's GIF tags, where its handler (0x269260 ... 0x26c028, 0x267558) uploads them.
                    const std::string name = program.name;
                    const auto has = [&](const char *part) { return name.find(part) != std::string::npos; };
                    const auto registers = [&](uint32_t at, uint64_t count)
                    {
                        const uint64_t tag[2] = {0x1000000000008000ull | count, 0xEull};
                        std::memcpy(r.data + at * 16u, tag, 16);
                    };
                    const auto vertices = [&](uint32_t at) { std::memcpy(r.data + at * 16u, r.data + 0x3fau * 16u, 16); };
                    if (has("ump") && has("Env"))
                        registers(0x3bd, 4), registers(0x3c2, 2), registers(0x3c8, 2);
                    else if (has("ump"))
                        registers(0x3bd, 2), registers(0x3c0, 2);
                    else if (has("env") || has("Env"))
                        registers(0x3bc, 2), registers(0x3bf, 2);
                    else if (has("ual"))
                        vertices(0x3bc), registers(0x3bd, 2), registers(0x3c0, 2);
                    else if (has("lightmap"))
                        vertices(0x3c8), vertices(0x3c9), registers(0x3ca, 2), registers(0x3cd, 2);
                }
                if (std::string(program.name).rfind("multiPass", 0) == 0 && r.head[0] == 'S') // 0x2ff: pass count; 0x300: 5 qwords per pass
                {
                    for (uint32_t q = 0x2ffu; q < 0x300u + 20u; ++q)
                    {
                        float f[4];
                        for (float &x : f)
                            x = (float(rng() % 2001u) - 1000.0f) / 500.0f;
                        std::memcpy(r.data + q * 16u, f, 16);
                        if (q >= 0x300u)
                        {
                            const uint32_t flag = rng() % 2u, kind = rng() % 4u;
                            if ((q - 0x300u) % 5u == 0u)
                                std::memcpy(r.data + q * 16u + 8u, &flag, 4);
                            if ((q - 0x300u) % 5u == 3u)
                                std::memcpy(r.data + q * 16u + 12u, &kind, 4);
                        }
                    }
                    const uint32_t passes[4] = {1u + rng() % 4u, 0u, 0u, 0u};
                    std::memcpy(r.data + 0x2ffu * 16u, passes, 16);
                }
                if (std::string(program.name) == "patchPersp") // 16 control points per patch; 0x3b9: t^3, t^2, t, steps
                {
                    const int32_t steps = 2 + int32_t(rng() % 5u);
                    const float t = 1.0f / float(steps - 1);
                    const float c[3] = {t * t * t, t * t, t};
                    if (r.head[0] == 'S')
                    {
                        std::memcpy(r.data + 0x3b9u * 16u, c, 12);
                        std::memcpy(r.data + 0x3b9u * 16u + 12u, &steps, 4);
                        std::memcpy(r.data + 0x3bau * 16u, r.data + 0x3fdu * 16u, 32);
                    }
                    r.head[3] = 16u * (1u + rng() % 4u);
                }
            }
            else
            {
                std::memset(&r, 0, sizeof(r));
                for (uint32_t q = 0; q < 1024; ++q)
                    for (uint32_t c = 0; c < 4; ++c)
                    {
                        uint32_t w;
                        const float f = (float(rng() % 20001u) - 10000.0f) / float(1u << (rng() % 14u));
                        std::memcpy(&w, &f, 4);
                        if (rng() % 8u == 0u)
                            w = rng() % 16u;
                        std::memcpy(r.data + q * 16 + c * 4, &w, 4);
                    }
                for (auto &v : r.vf)
                    for (float &f : v)
                        f = (float(rng() % 2001u) - 1000.0f) / 16.0f;
                r.vf[0][0] = r.vf[0][1] = r.vf[0][2] = 0.0f;
                r.vf[0][3] = 1.0f;
                r.head[2] = (rng() % 3u) * 0x100u;
                r.head[3] = 1u + rng() % 60u;
                r.head[0] = 'S';
                if (std::string(program.name).rfind("ptankVerts", 0) == 0) // the pipeline's double buffer and batch size
                    r.head[2] = (rng() % 2u) * 0xd4u, r.head[3] = 1u + rng() % 0x35u;
                if (std::string(program.name).rfind("ptankPoints", 0) == 0)
                    r.head[2] = (rng() % 2u) * 0xf0u, r.head[3] = 1u + rng() % 0x50u;
                for (uint32_t i = 1; i < 16; ++i) // plausible addresses and counts
                    r.vi[i] = int32_t(rng() % (i & 1u ? 1024u : 64u));
                for (int q = 0; q < 3; ++q) // GIF tags where the programs keep them
                {
                    const uint64_t tag[2] = {(3ull << 60) | 0x8000u, 0x412u};
                    if (rng() % 2u)
                        std::memcpy(r.data + (0x3fau + uint32_t(q)) * 16u, tag, 16);
                }
            }
            if (perturb && rng() % 3u)
            {
                if (rng() % 2u) // fog, clip and list flags (last qword of the constants)
                {
                    const uint32_t flags = (rng() % 16u) | (rng() % 2u ? 2u : 0u);
                    std::memcpy(r.data + 0x3ffu * 16u, &flags, 4);
                }
                if (real && r.head[0] == 'S') // another view: scale and shift the matrix, so that meshes cross the clip planes
                    for (uint32_t w = 0x3f0u * 4u; w < 0x3f4u * 4u; ++w)
                    {
                        float f;
                        std::memcpy(&f, r.data + w * 4u, 4);
                        if (w >= 0x3f3u * 4u)
                            f *= 1.0f + (float(rng() % 2001u) - 1000.0f) / 400.0f;
                        else if (rng() % 3u == 0u)
                            f *= (float(rng() % 2001u) - 1000.0f) / 300.0f;
                        std::memcpy(r.data + w * 4u, &f, 4);
                    }
                if (rng() % 4u == 0u) // move or scale vertices so that they cross the clip planes
                {
                    const float scale = float(1u << (rng() % 6u)) / 4.0f;
                    const uint32_t base = rng() % 800u, count = 4u + rng() % 200u;
                    for (uint32_t q = base; q < std::min(base + count, 0x3c0u); ++q)
                        for (uint32_t c = 0; c < 3; ++c)
                        {
                            float f;
                            std::memcpy(&f, r.data + q * 16 + c * 4, 4);
                            if (std::fabs(f) > 1e-20f && std::fabs(f) < 1e15f)
                                f *= rng() % 8u == 0u ? -scale : scale;
                            std::memcpy(r.data + q * 16 + c * 4, &f, 4);
                        }
                }
            }
            uint32_t pc = program.entries[0];
            if (real && r.head[0] == 'R')
                pc = haveState ? statePc : r.head[1];
            else if (!real)
                pc = program.entries[rng() % program.entryCount];
            std::vector<uint8_t> dataA(r.data, r.data + 16384), dataB = dataA;
            std::vector<std::vector<uint8_t>> packetsA, packetsB;
            const auto run = [&](VU1Interpreter &vu, std::vector<uint8_t> &data, std::vector<std::vector<uint8_t>> &packets, uint32_t budget)
            {
                vu.reset();
                std::memcpy(vu.state().vf, r.vf, sizeof(r.vf));
                std::memcpy(vu.state().vi, r.vi, sizeof(r.vi));
                vu.state().pc = pc;
                s_packets = &packets;
                vu.resume(code.data(), 16384, data.data(), 16384, *gs, memory.get(), r.head[2], r.head[3], budget);
                s_packets = nullptr;
            };
            ++runs;
            run(*interpVu, dataB, packetsB, 65535u);
            if (interpVu->state().cycles >= 65000u)
            {
                ++stuckAt[interpVu->state().pc];
                ++endless; // not a valid input for this program
                haveState = false;
                ++stuckAt[interpVu->state().pc];
                continue;
            }
            autoBailed = false;
            run(*nativeVu, dataA, packetsA, 65536u);
            bailed += autoBailed;
            if (!autoBailed && std::find(program.entries, program.entries + program.entryCount, nativeVu->state().pc) == program.entries + program.entryCount)
            {
                haveState = false;
                ++badPacket; // kicked something that is not a GIF packet: not a valid input either
                continue;
            }
            // A packet longer than VU1's memory has a garbage tag: it wraps around and the program overwrites it while it is sent.
            if (std::any_of(packetsB.begin(), packetsB.end(), [](const auto &packet) { return packet.size() > 16384u; }))
            {
                haveState = false;
                ++badPacket;
                continue;
            }
            ++compared;
            kicks += packetsB.size();
            const VU1State &a = nativeVu->state(), &b = interpVu->state();
            std::memcpy(state.vf, b.vf, sizeof(b.vf));
            std::memcpy(state.vi, b.vi, sizeof(b.vi));
            std::memcpy(state.data, dataB.data(), 16384);
            haveState = real;
            statePc = b.pc;
            std::string what;
            const auto check = [&](const char *label, const void *x, const void *y, uint32_t words)
            {
                for (uint32_t i = 0; i < words && what.size() < 160u; ++i)
                {
                    uint32_t u, v;
                    std::memcpy(&u, static_cast<const uint8_t *>(x) + i * 4, 4);
                    std::memcpy(&v, static_cast<const uint8_t *>(y) + i * 4, 4);
                    if (u != v)
                    {
                        char text[80];
                        std::snprintf(text, sizeof(text), " %s[%u] %08x/%08x", label, i, u, v);
                        what += text;
                    }
                }
            };
            if (packetsA != packetsB)
            {
                what += " packets " + std::to_string(packetsA.size()) + "/" + std::to_string(packetsB.size());
                for (size_t i = 0; i < std::min(packetsA.size(), packetsB.size()); ++i)
                {
                    if (packetsA[i].size() != packetsB[i].size())
                        what += " #" + std::to_string(i) + " size " + std::to_string(packetsA[i].size()) + "/" + std::to_string(packetsB[i].size());
                    else if (packetsA[i] != packetsB[i])
                        what += " #" + std::to_string(i) + " differs at " + std::to_string(std::mismatch(packetsA[i].begin(), packetsA[i].end(), packetsB[i].begin()).first - packetsA[i].begin()) + " of " + std::to_string(packetsA[i].size());
                }
                what += " top " + std::to_string(r.head[2]) + " itop " + std::to_string(r.head[3]);
            }
            check("data", dataA.data(), dataB.data(), 4096);
            check("pc", &a.pc, &b.pc, 1);
            check("vi", a.vi, b.vi, 16);
            check("vf", a.vf, b.vf, 128);
            check("acc", a.acc, b.acc, 4);
            check("q", &a.q, &b.q, 1);
            check("p", &a.p, &b.p, 1);
            check("clip", &a.clip, &b.clip, 1);
            // The two differ in the last bit or the sign when a product overflows; the game's own data never does that.
            if (!what.empty())
            {
                const auto saturated = [&](const void *x, const void *before, uint32_t words)
                {
                    for (uint32_t i = 0; i < words; ++i)
                    {
                        uint32_t u, v;
                        std::memcpy(&u, static_cast<const uint8_t *>(x) + i * 4, 4);
                        std::memcpy(&v, static_cast<const uint8_t *>(before) + i * 4, 4);
                        if (u != v && (u & 0x7FFFFFFFu) == 0x7F7FFFFFu)
                            return true;
                    }
                    return false;
                };
                if (saturated(dataB.data(), r.data, 4096) || saturated(b.vf, r.vf, 128))
                {
                    ++overflowed;
                    what.clear();
                }
            }
            if (!what.empty())
            {
                ++mismatched;
                if (first.size() < 600u)
                    first += "\n      run " + std::to_string(k) + (real ? " real" : " random") + " pc " + std::to_string(pc) + ":" + what;
            }
            if (compared % 8u == 1u) // which instructions do the inputs reach?
            {
                traceVu->reset();
                std::memcpy(traceVu->state().vf, r.vf, sizeof(r.vf));
                std::memcpy(traceVu->state().vi, r.vi, sizeof(r.vi));
                traceVu->state().pc = pc;
                std::vector<uint8_t> data(r.data, r.data + 16384);
                for (uint32_t step = 0; step < 20000u; ++step)
                {
                    covered.insert(traceVu->state().pc);
                    traceVu->resume(code.data(), 16384, data.data(), 16384, *gs, memory.get(), r.head[2], r.head[3], 1u);
                    if (traceVu->state().ebit == false && step && traceVu->state().pc == b.pc && traceVu->state().cycles >= b.cycles - 40u)
                        break;
                }
            }
        }
        uint32_t pairs = 0;
        for (uint32_t i = 0; i < program.rangeCount; ++i)
            pairs += program.ranges[i].bytes / 8u;
        std::printf("%-26s compared %5u kicks %6u bailed %u endless %u badpacket %u overflow %u mismatched %u  reached %zu of %u pairs%s\n", program.name, compared,
                    kicks, bailed, endless, badPacket, overflowed, mismatched, covered.size(), pairs, first.c_str());
        for (const auto &[at, count] : stuckAt)
            if (count > 20u)
                std::printf("      endless at 0x%x: %u\n", at, count);
        std::fflush(stdout);
        failedPrograms += mismatched != 0u;
    }
    std::printf("programs with differences: %d\n", failedPrograms);
    return failedPrograms != 0;
}
