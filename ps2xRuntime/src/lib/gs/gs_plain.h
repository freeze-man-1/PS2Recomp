#pragma once
// plainPersp, the game's rigid-mesh VU1 microprogram (27, 0x2ab8 bytes; scenery and props), in C++, and the record that
// carries one call of it to the GS thread (on unless PS2X_GPU_PLAIN=0; docs/web-renderer-plan.md, section E).
// It is skinPersp (gs_skin.h) without bones, from the same RenderWare pipeline:
//   1. vertex i is 4 qwords at xtop + 4i: P (xyz), UV, colour (ints), normal (ints / 128).
//   2. light: the list at 980 as in skinPersp (2 ambient, 1 directional, 0 ends it), with the normal as it is;
//      colour = min(colour, 255) * 1019. With an empty list: colour = colour * 1019, no clamp.
//   3. project (vi12 from the flags at 1023): 458 with fog (skinPersp's 548), 608 with guard-band clipping
//      (skinPersp's 698; only its path with every vertex inside the band is here).
//   4. XGKICK a GIF packet at vi14 (tag from 1018, ST RGBA XYZF2 per vertex); vi13 and vi14 swap. MSCAL at 0 runs the
//      setup first (vi13 552, vi14 764); MSCNT continues at 0x2aa8.
// Covered: no morph (1020.w == 0), light types 1 and 2 or none, 458, and 608 with every vertex inside the guard band.
// Bit-exact against the lifted program with the VU's rounding (toward zero, FTZ/DAZ); PS2X_PLAIN_REFCHECK=1 compares
// every covered call in the game.
#include <cstdint>
#include <vector>

#include "gs_skin.h"

namespace ps2x::plain
{
    using skin::Setup;
    using skin::V4;

    // The setup block (0x0000..0x0130), from VU memory. Writes vi12 to 1023.y as the program does.
    Setup setupFromMemory(uint8_t *m);

    // Everything one call reads besides its vertices. Trivially copyable (the GS ring carries it).
    struct Call
    {
        Setup s;
        V4 c1014, c1018, c1019, c1020, c1021, c1022;
        struct Light
        {
            uint32_t type; // 1 directional, 2 ambient
            V4 colour;     // already scaled by 1020.z / 1020.x
            V4 dir;        // directional: direction scaled by -979.w
        } lights[8];
        uint32_t lightCount;
        uint32_t n; // vertices (itop)
    };

    // Reads the light list and constants. False when the call takes a path not covered here.
    bool prepare(const uint8_t *m, const Setup &s, uint32_t n, Call &c);

    // 608: clip coordinates of vertex i (z is 0, as the program keeps it) and whether it is inside the guard band.
    V4 clipCoords(const Setup &s, const uint8_t *v, uint32_t i);
    bool insideGuardBand(const Call &c, const V4 &cc);
    // 608: every vertex inside the guard band (the program's no-clip path). Always true for 458.
    bool allInside(const Call &c, const uint8_t *v);

    // Packet qwords of vertices [first, first + count) (3 each: ST, RGBA, XYZF) at `out`. `v` is vertex 0's first
    // qword (4 qwords per vertex).
    void vertexRange(const uint8_t *v, const Call &c, uint32_t first, uint32_t count, uint8_t *out);

    // The GIF tag the program writes at the packet's start.
    void packetTag(const Call &c, uint8_t *out);

    // ---- The GS ring record: Call, then 4n vertex qwords ---------------------------------------------------------
    void buildRecord(const uint8_t *m, uint32_t top, const Call &c, std::vector<uint8_t> &out);
    inline size_t recordSize(const Call &c) { return sizeof(Call) + 64u * size_t(c.n); }
    void writeRecord(const uint8_t *m, uint32_t top, const Call &c, uint8_t *out);
    // Fills `packet` (3 qwords per vertex, no tag) from a record.
    bool decodeRecord(const uint8_t *rec, size_t bytes, std::vector<uint8_t> &packet);
}
