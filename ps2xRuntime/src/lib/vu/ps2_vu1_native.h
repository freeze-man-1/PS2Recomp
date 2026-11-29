#ifndef PS2_VU1_NATIVE_H
#define PS2_VU1_NATIVE_H

// VU1 microprogram catalogue (see docs/vu1-microprograms.md). Kept out of
// ps2_vu1.h / ps2_runtime.h so that changes here only rebuild the VU sources.

#include <cstdint>
#include <vector>

struct VU1State;

namespace ps2x::vu1
{
    // PS2X_VU1_LOG=1: log micro-memory uploads and entry points, and dump every distinct
    // micro-memory image to vu1_<hash>.bin in the working directory.
    bool logEnabled();
    void logUpload(uint32_t dest, const uint8_t *data, uint32_t bytes);
    void logEntry(const uint8_t *code, uint32_t codeSize, uint64_t generation,
                  uint32_t pc, bool resumed, uint32_t pairs, uint64_t cycles, double micros);

    uint64_t hashBytes(const uint8_t *data, uint32_t bytes);

    // What a native program may touch. Programs run with SSE rounding toward zero, like the
    // interpreter, and must leave every field of `state` (except `cycles`) as the interpreter would.
    struct NativeContext
    {
        VU1State &state;
        uint8_t *data;       // VU1 data memory
        uint32_t dataSize;   // power of two
        void *owner;
        // Parses and submits the PATH1 packet at `qwordAddress`. Returns its length in qwords,
        // or 0 for a malformed packet (already reported; the program must return at once).
        uint32_t (*kick)(void *owner, uint32_t qwordAddress);
    };

    // Returns the number of VU cycles the interpreter would have spent, including the final flush.
    using NativeFn = uint64_t (*)(NativeContext &context);
    // Whether the native version covers this input (checked before anything is modified).
    using AcceptFn = bool (*)(const VU1State &state);

    struct Invocation;
    using RunFn = void (*)(Invocation &invocation);

    // One row per known (program hash, start PC).
    struct Program
    {
        const char *name;
        uint64_t hash;       // FNV-1a 64 of micro memory [codeStart, codeStart + codeBytes)
        uint32_t codeStart;
        uint32_t codeBytes;
        uint32_t startPc;
        RunFn run;
        NativeFn native;     // nullptr until ported
        AcceptFn accepts;
    };

    struct Invocation
    {
        const Program &program;
        NativeContext context;
        void (*interpret)(Invocation &invocation);      // unchanged interpreter run
        void (*native)(Invocation &invocation);         // program.native + state bookkeeping
        void (*verify)(Invocation &invocation);         // both, compare; interpreter result wins
        uint8_t *code;
        uint32_t codeSize;
        uint32_t maxCycles;
        void *gs;
        void *memory;
    };

    // nullptr when micro memory does not hold a catalogued program for this start PC.
    const Program *findProgram(const uint8_t *code, uint32_t codeSize, uint64_t generation, uint32_t startPc);

    // Automatically translated programs (tools/vu1/lift_vu1.py): the one present in micro memory with an entry at pc.
    struct AutoProgram;
    const AutoProgram *findAuto(const uint8_t *code, uint32_t codeSize, uint64_t generation, uint32_t pc);

    // PS2X_VU1_VERIFY=1: run native and interpreter on the same input and report mismatches.
    bool verifyEnabled();

    uint64_t nativeSpriteTriangles(NativeContext &context);
    bool acceptsSpriteTriangles(const VU1State &state);
}

#endif
