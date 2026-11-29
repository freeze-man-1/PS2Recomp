// Dispatch of VU1 microprograms by (program hash, start PC). See docs/vu1-microprograms.md.
//
// Environment:
//   PS2X_VU1_INTERP=all | name[,name...]   run these programs in the interpreter
//   PS2X_VU1_VERIFY=1                      run native and interpreter, report mismatches
#include "ps2_vu1_native.h"
#include "programs/auto_common.h"
#include "runtime/ps2_vu1.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

namespace ps2x::vu1
{
// programs/program_list.inc and the vu1_*.cpp it names are made from the game's own VU1 code on the player's machine
// (tools/vu1/lift_all.py); without them every program runs in the interpreter.
#if __has_include("programs/program_list.inc")
#define PS2X_HAVE_VU1_PROGRAMS 1
#endif

#define X(name) const AutoProgram &name##Program();
#ifdef PS2X_HAVE_VU1_PROGRAMS
#include "programs/program_list.inc"
#endif
#undef X

    namespace
    {
        // One wrapper per program. A wrapper for a program that is not ported only calls
        // invocation.interpret(); a ported one runs the native code when it covers the input.
        void runSpriteTriangles(Invocation &invocation)
        {
            if (!invocation.program.accepts(invocation.context.state))
                invocation.interpret(invocation);
            else if (verifyEnabled())
                invocation.verify(invocation);
            else
                invocation.native(invocation);
        }

        constexpr Program kPrograms[] = {
            {"sprite_triangles", 0xb8208de1e1872327ull, 0x0000u, 376u, 0x0000u,
             runSpriteTriangles, nativeSpriteTriangles, acceptsSpriteTriangles},
        };
        constexpr uint32_t kProgramCount = sizeof(kPrograms) / sizeof(kPrograms[0]);

        bool forcedToInterpreter(const char *name)
        {
            const char *list = std::getenv("PS2X_VU1_INTERP");
            if (!list)
                return false;
            const size_t length = std::strlen(name);
            while (*list)
            {
                const size_t item = std::strcspn(list, ",");
                if ((item == 3u && std::strncmp(list, "all", 3u) == 0) ||
                    (item == length && std::strncmp(list, name, length) == 0))
                    return true;
                list += item;
                if (*list == ',')
                    ++list;
            }
            return false;
        }

        bool enabled(uint32_t index)
        {
            static const auto flags = []
            {
                struct
                {
                    bool on[kProgramCount];
                } result{};
                for (uint32_t i = 0; i < kProgramCount; ++i)
                {
                    result.on[i] = !forcedToInterpreter(kPrograms[i].name);
                    std::fprintf(stderr, "[vu1] program %s hash=%016llx pc=0x%04x: %s\n", kPrograms[i].name,
                                 (unsigned long long)kPrograms[i].hash, kPrograms[i].startPc,
                                 !result.on[i] || !kPrograms[i].native ? "interpreter"
                                 : verifyEnabled()                     ? "native + verify"
                                                                       : "native");
                }
                return result;
            }();
            return flags.on[index];
        }
    }

    bool verifyEnabled()
    {
        static const bool value = []
        {
            const char *text = std::getenv("PS2X_VU1_VERIFY");
            return text && *text && std::strcmp(text, "0") != 0;
        }();
        return value;
    }

    const Program *findProgram(const uint8_t *code, uint32_t codeSize, uint64_t generation, uint32_t startPc)
    {
        // Hash each candidate once per micro-memory generation.
        struct Match
        {
            uint64_t generation = ~0ull;
            const uint8_t *code = nullptr;
            bool present = false;
        };
        static Match matches[kProgramCount];
        for (uint32_t i = 0; i < kProgramCount; ++i)
        {
            const Program &program = kPrograms[i];
            if (program.startPc != startPc || !enabled(i))
                continue;
            Match &match = matches[i];
            if (match.generation != generation || match.code != code)
            {
                match.generation = generation;
                match.code = code;
                match.present = program.codeStart + program.codeBytes <= codeSize &&
                                hashBytes(code + program.codeStart, program.codeBytes) == program.hash;
            }
            if (match.present)
                return &program;
        }
        return nullptr;
    }

    thread_local bool autoBailed = false;

    const AutoProgram *findAuto(const uint8_t *code, uint32_t codeSize, uint64_t generation, uint32_t pc)
    {
        static const AutoProgram *const programs[] = {
#define X(name) forcedToInterpreter(#name) ? nullptr : &name##Program(),
#ifdef PS2X_HAVE_VU1_PROGRAMS
#include "programs/program_list.inc"
#endif
#undef X
            nullptr, // keeps the array non-empty without generated programs
        };
        static const bool off = forcedToInterpreter("auto");
        static uint64_t seen = ~0ull;
        static const uint8_t *seenCode = nullptr;
        static const AutoProgram *present = nullptr;
        if (off)
            return nullptr;
        if (seen != generation || seenCode != code)
        {
            seen = generation;
            seenCode = code;
            // Micro memory images seen before are looked up by a fast hash of the whole image.
            static std::unordered_map<uint64_t, const AutoProgram *> images;
            uint64_t image = codeSize;
            for (uint32_t i = 0; i + 8u <= codeSize; i += 8u)
            {
                uint64_t word;
                std::memcpy(&word, code + i, 8u);
                image = (image ^ word) * 0x9e3779b97f4a7c15ull;
                image ^= image >> 29;
            }
            const auto [found, isNew] = images.try_emplace(image, nullptr);
            for (const AutoProgram *program : programs)
            {
                if (!isNew)
                    break;
                if (!program)
                    continue;
                uint64_t hash = 0xcbf29ce484222325ull;
                for (uint32_t r = 0; r < program->rangeCount; ++r)
                {
                    const CodeRange &range = program->ranges[r];
                    if (range.start + range.bytes > codeSize)
                        break;
                    for (uint32_t i = 0; i < range.bytes; ++i)
                        hash = (hash ^ code[range.start + i]) * 0x100000001b3ull;
                }
                if (hash == program->hash)
                {
                    found->second = program;
                    if (logEnabled())
                        std::fprintf(stderr, "[vu1] image %016llx: %s\n", (unsigned long long)image, program->name);
                    break;
                }
            }
            present = found->second;
        }
        if (present)
            for (uint32_t i = 0; i < present->entryCount; ++i)
                if (present->entries[i] == pc)
                    return present;
        // Not translated: say so once per program and entry, the interpreter is far slower.
        static std::unordered_map<uint64_t, bool> reported;
        if (reported.try_emplace(hashBytes(code, codeSize < 0x200u ? codeSize : 0x200u) ^ pc, true).second && reported.size() <= 64u)
            std::fprintf(stderr, "[vu1] interpreting %s at pc=0x%04x\n", present ? present->name : "an unknown program", pc);
        return nullptr;
    }
}
