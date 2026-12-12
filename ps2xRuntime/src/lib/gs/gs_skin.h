#pragma once
// skinPersp, the game's skinned-mesh VU1 microprogram (49, 0x2d88 bytes), in C++, and the record that carries one call
// of it to the GS thread (PS2X_GPU_SKIN, docs/web-renderer-plan.md "GPU skinning").
//
// What the program does, per call (MSCAL at 0 runs the setup block first; MSCNT continues at 0x2d78):
//   1. skin: vertex i is 5 qwords at xtop + 5i: P (xyz), UV, colour (ints), normal (ints / 128) and a bone word whose
//      lanes are float weights with the bone's palette offset (4 * bone) in their low 16 bits. The palette is at
//      qword 696: rows X, Y, Z, translation per bone. P' = T + X P.x + Y P.y + Z P.z, N' = X N.x + Y N.y + Z N.z with
//      each row blended over the four bones.
//   2. light: the list at 980 (type in w): 2 ambient adds q0 * 1020.x; 1 directional adds q0 * 1020.z * max(N'.L, 0),
//      L = the light matrix (976..978) times q1, scaled by -979.w; 0 ends it. Then colour = min(colour, 255) * 1019.
//   3. project (vi12, chosen by the setup from the flags at 1023): 548 with fog, 512 without, 698 with guard-band
//      clipping (only its no-clip path is here: every vertex inside the band; see unwrappedXYW and vertexRange
//      for the others).
//   4. XGKICK a GIF packet at vi14: tag (NLOOP = itop, EOP, 1018's PRIM, REGS ST RGBA XYZF2) and per vertex
//      ST (s/w, t/w, 1/w floats), RGBA (ints), XYZF (12.4 fixed point); swap vi13 and vi14.
// Covered: lighting on, no morph (1020.w == 0), light types 1 and 2. Bit-exact against the lifted program with the
// VU's rounding (toward zero, FTZ/DAZ); PS2X_SKIN_REFCHECK=1 compares every call in the game.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "runtime/gs/gs_words.h"

namespace ps2x::skin
{
    struct V4
    {
        float x, y, z, w;
    };
    inline float lane(const V4 &v, int i) { return (&v.x)[i]; }
    inline V4 ld(const uint8_t *m, uint32_t qa)
    {
        V4 v;
        std::memcpy(&v, m + (qa & 0x3FFu) * 16u, 16u);
        return v;
    }
    inline int32_t ldi(const uint8_t *m, uint32_t qa, int l)
    {
        int32_t w;
        std::memcpy(&w, m + (qa & 0x3FFu) * 16u + l * 4, 4u);
        return w;
    }
    inline uint16_t lo16(const uint8_t *m, uint32_t qa, int l) { return static_cast<uint16_t>(ldi(m, qa, l)); }
    // Denormal operands are zero on the VU (DAZ natively; WebAssembly has no DAZ). Bone words with weight 0 are
    // denormals: the index bits alone.
    inline float daz(float f)
    {
        uint32_t b;
        std::memcpy(&b, &f, 4u);
        if ((b & 0x7F800000u) == 0u)
            b &= 0x80000000u;
        std::memcpy(&f, &b, 4u);
        return f;
    }
    // NaN gives INT32_MIN, as x86's conversion does (a plain cast of NaN is undefined: 0 on ARM, which puts a vertex
    // at the origin and stretches its triangles across the screen at low camera angles).
    inline int32_t ftoi4(float f)
    {
        const double d = static_cast<double>(f) * 16.0;
        return d >= 2147483647.0 ? INT32_MAX : !(d > -2147483648.0) ? INT32_MIN : static_cast<int32_t>(d);
    }
    inline int32_t ftoi0(float f) { return f >= 2147483647.0f ? INT32_MAX : !(f > -2147483648.0f) ? INT32_MIN : static_cast<int32_t>(f); }

    struct Setup // registers the setup block leaves; they persist into MSCNT continuations
    {
        V4 r28, r29, r30, r31, r2;
        uint32_t vi12;
    };

    // The setup block (0x0000..0x0130), from VU memory. Writes vi12 to 1023.y as the program does.
    Setup setupFromMemory(uint8_t *m);
    Setup setupFromRegisters(const float (&vf)[32][4], const uint8_t *m);

    // Everything one call reads besides the vertices and the bone palette. Trivially copyable (the GS ring carries it).
    struct Call
    {
        Setup s;
        V4 c1014, c1018, c1019, c1020, c1021, c1022;
        struct Light
        {
            uint32_t type; // 1 directional, 2 ambient
            V4 colour;     // already scaled by 1020.z / 1020.x
            V4 dir;        // directional: model-space direction scaled by -979.w
        } lights[8];
        uint32_t lightCount;
        uint32_t n;   // vertices (itop)
        uint32_t top; // first vertex qword
    };

    // Reads the light list and constants. False when the call takes a path not covered here.
    bool prepare(const uint8_t *m, const Setup &s, uint32_t top, uint32_t n, Call &c);

    struct Skinned
    {
        V4 p, uv, colour, n;
    };

    // Steps 1 and 2 for vertex i.
    Skinned skinVertex(const uint8_t *m, const Call &c, uint32_t i);

    // 698: clip coordinates of a skinned position, and whether it is inside the guard band (the program clips
    // primitives with a vertex outside, and drops calls with every vertex outside one plane).
    V4 clipCoords(const Setup &s, const V4 &P);
    bool insideGuardBand(const Call &c, const V4 &cc);

    // Step 3 for one vertex: its three packet qwords (ST, RGBA, XYZF).
    void projectVertex(const Call &c, const Skinned &v, uint8_t *out);

    void vertexPacket(const uint8_t *m, const Call &c, uint32_t i, uint8_t *out);

    // 698 without the program's clipping: the screen position before it is put in 12.4 fixed point (it would wrap
    // outside 0..4096) and the clip w. {x, y, w}.
    void unwrappedXYW(const Call &c, const Skinned &v, float out[3]);

    // Packet vertices [first, first + count) at `out`. For 698, a triangle with a vertex outside the guard band (or
    // behind the camera) gets ADC on its last vertex: not drawn, where the program would have clipped it. For the
    // paths that can only hand the GS a packet; the GS thread draws those triangles unclipped instead.
    void vertexRange(const uint8_t *m, const Call &c, uint32_t first, uint32_t count, uint8_t *out);

    // The GIF tag the program writes at the packet's start.
    void packetTag(const Call &c, uint8_t *out);

    // ---- The GS ring record --------------------------------------------------------------------------------------
    // Call (top = 0), then the palette qwords [boneLo, boneHi) (absolute VU addresses), then 5n vertex qwords.
    struct RecordHeader
    {
        Call call;
        uint32_t boneLo, boneHi;
    };

    // False when the palette rows are not where a record can carry them (above the vertices).
    bool buildRecord(const uint8_t *m, const Call &c, std::vector<uint8_t> &out);
    // The same in two steps, so the record can be written where it goes (the GS ring): its size (0 when buildRecord()
    // would fail; `boneLo` / `boneHi` are for writeRecord()), then its bytes.
    size_t recordSize(const uint8_t *m, const Call &c, uint32_t &boneLo, uint32_t &boneHi);
    void writeRecord(const uint8_t *m, const Call &c, uint32_t boneLo, uint32_t boneHi, uint8_t *out);

    // Fills `packet` (3 qwords per vertex, no tag) from a record. `scratch` is a 16 KB VU memory image.
    // `xyw`, when given, gets unwrappedXYW() per vertex for 698 records (emptied for the others).
    bool decodeRecord(const uint8_t *rec, size_t bytes, uint8_t *scratch, std::vector<uint8_t> &packet,
                      std::vector<float> *xyw = nullptr);

    // Decodes the first `count` vertices of a record (3 packet qwords each) into `out`.
    // `xyw` (3 floats per vertex), when given, gets unwrappedXYW() for 698 records; returns false for none.
    bool decodeVertices(const uint8_t *rec, size_t bytes, uint8_t *scratch, uint32_t count, uint8_t *out,
                        float *xyw = nullptr);

    // ---- The shader path (PS2X_GPU_SKIN_SHADER, GS thread) -------------------------------------------------------
    // A record in the layout the skinning shader reads (gs_gpu_backend.cpp kSkinVertexShader), in texels of four
    // 32-bit words: kGpuHeaderTexels of header (setup registers 28-31 and 2, 1014, 1019, then vi12, the light count,
    // the palette's texel minus boneLo and OFX | OFY << 16, then two texels per light), the palette rows, and 5 texels
    // per vertex. Each strip triangle gets three slots (its vertices' first texel, the header's texel).
    constexpr uint32_t kGpuHeaderTexels = 8u + 2u * 8u;

    using Words = GSWords; // gs_words.h: resize() does not zero-fill

    // Appends the record to `data` and its slots to `slots`; returns the number of slots (3 per triangle, 0 when the
    // record cannot be read).
    uint32_t appendGpu(const uint8_t *rec, size_t bytes, uint32_t ofx, uint32_t ofy, Words &data, Words &slots);

    // Bounds of every vertex the record draws, in GS pixels (the packet's X / 16 and Y / 16): each bone's model-space
    // box of the vertices it weighs, through that bone, scaled by the weights' smallest and largest sum (the index
    // bits make them miss 1 by up to a few per cent), through the projection.
    //   kBounded: `out` holds them.
    //   kInvisible (698): every corner of the world box is outside one of the guard band's planes, so every vertex
    //     is, and the program draws nothing. Each plane test against |w| is two linear ones (x > w and x > -w), which
    //     hold for the whole box when they hold at its corners.
    //   kUnbounded: a negative weight, corners on both sides of the camera, or coordinates that would wrap.
    enum Bounds
    {
        kUnbounded,
        kBounded,
        kInvisible,
    };
    Bounds screenBounds(const uint8_t *rec, size_t bytes, float out[4]);

    // ---- Hand-over from the VU1 thread to the GS front end ---------------------------------------------------------
    // The VU1 thread writes the packet's tag and its last vertices (the ones the front end replays for its registers)
    // and kicks it with `pending` set. The front end either sends the record to the GS thread, or calls fill() first:
    // then the whole packet is computed into the bytes it is about to read, exactly as the program would have.
    struct Pending
    {
        const uint8_t *vu;   // VU data memory
        const void *call;    // skin::Call or plain::Call
        uint32_t n;          // vertices
        uint32_t out;        // packet qword address
        // The record that stands for the packet, written straight into the GS ring when it is sent.
        uint32_t recordBytes;
        void (*writeRecord)(const void *pending, uint8_t *out);
        const void *recordSource; // what writeRecord() reads besides vu and call
        void (*compute)(const Pending &, uint8_t *loops);
        uint32_t top = 0u;   // plainPersp: the vertices' qword address
        bool plain = false;  // a plainPersp record (gs_plain.h), not a skinPersp one
        bool used = false;   // the front end saw the packet (sent the record or filled it)
        bool sent = false;

        void fill(uint8_t *loops) // the packet's loops, wherever the front end reads them
        {
            compute(*this, loops);
            used = true;
        }
    };
    inline thread_local Pending *g_pending = nullptr;
    inline uint64_t g_why[8]; // diagnostics: why the front end filled a skinned packet in (1 run flags, 2 prim, 3 queue, 4 no state, 5 backend, 6 submit)

    // The pending skinned packet, when `nloop` loops of ST RGBA XYZF2 at `loops` are it (its tail matches).
    inline Pending *claim(const uint8_t *loops, const uint8_t *regs, uint32_t nreg, uint32_t nloop)
    {
        Pending *p = g_pending;
        if (!p || p->used || nloop != p->n || nreg != 3u || regs[0] != 2u || regs[1] != 1u || regs[2] != 4u)
            return nullptr;
        const uint32_t tail = std::min<uint32_t>(nloop, 4u);
        const uint8_t *mine = p->vu + (p->out + 1u + 3u * (nloop - tail)) * 16u;
        if (std::memcmp(loops + (nloop - tail) * 48u, mine, tail * 48u) != 0)
            return nullptr;
        return p;
    }
}
