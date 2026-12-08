#include "runtime/gs/gs_cpu_backend.h"
#include "gs_local_memory_detail.h"
#include "runtime/gs/ps2_gs_common.h"
#include "runtime/gs/ps2_gs_psmct16.h"
#include "runtime/gs/ps2_gs_psmct32.h"
#include "runtime/gs/ps2_gs_psmt4.h"
#include "runtime/gs/ps2_gs_psmt8.h"
#include "runtime/gs/ps2_gs_memory.h"
#include "ps2_log.h"
#include <atomic>
#if defined(__SSE4_1__)
#include <smmintrin.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace GSMem // ps2_gs_memory.cpp
{
    void WriteRowCT32(u8 *data, u32 bp, u32 bw, u32 x, u32 y, u32 n, const u8 *src);
    void WriteRowP8(u8 *data, u32 bp, u32 bw, u32 x, u32 y, u32 n, const u8 *src);
    bool ReadTextureRow(TexturePageCache &cache, const u8 *data, u32 psm, u32 bp, u32 bw, u32 x, u32 y, u32 n, u32 *out);
}

using namespace GSInternal;

using namespace GSLocalMemoryDetail;

#if defined(__GNUC__) || defined(__clang__)
#define PS2X_GS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define PS2X_GS_INLINE __forceinline
#else
#define PS2X_GS_INLINE inline
#endif

namespace
{
    // The swizzle of the frame and Z buffer formats, as GSMem stores them: for each of the 32 block offsets a
    // page can start at, the pixel address of every (x, y) inside a page. Read back once from GSMem's own pixel
    // reads, so the addresses are its addresses by construction.
    struct SwizzleLayout
    {
        uint32_t eyShift = 0;       // page height 2^eyShift (width is always 64)
        uint32_t pixelsPerPage = 0;
        std::vector<uint16_t> table; // [block % 32][y % height][x % 64]
    };

    enum : uint32_t
    {
        kLayoutC32,
        kLayoutZ32,
        kLayoutC16,
        kLayoutC16S,
        kLayoutZ16,
        kLayoutZ16S,
        kLayoutCount
    };

    const SwizzleLayout *swizzleLayouts()
    {
        static const std::vector<SwizzleLayout> layouts = []
        {
            using ReadFn = u32 (*)(u8 *, u32, u32, u32, u32);
            struct Probe
            {
                ReadFn read;
                uint32_t eyShift;
                uint32_t bits;
            };
            const Probe probes[kLayoutCount] = {
                {GSMem::ReadCT32, 5u, 32u}, {GSMem::ReadZ32, 5u, 32u},  {GSMem::ReadCT16, 6u, 16u},
                {GSMem::ReadCT16S, 6u, 16u}, {GSMem::ReadZ16, 6u, 16u}, {GSMem::ReadZ16S, 6u, 16u},
            };
            // Every pixel of the first pages holds its own address; a read then returns the address it used.
            std::vector<uint8_t> mem32(GSMem::MEMORY_SIZE), mem16(GSMem::MEMORY_SIZE);
            for (uint32_t i = 0; i < GSMem::MEMORY_SIZE / 4u; ++i)
                std::memcpy(&mem32[i * 4u], &i, 4u);
            for (uint32_t i = 0; i < GSMem::MEMORY_SIZE / 2u; ++i)
            {
                const uint16_t v = static_cast<uint16_t>(i);
                std::memcpy(&mem16[i * 2u], &v, 2u);
            }
            std::vector<SwizzleLayout> out(kLayoutCount);
            for (uint32_t l = 0; l < kLayoutCount; ++l)
            {
                const Probe &p = probes[l];
                SwizzleLayout &layout = out[l];
                const uint32_t height = 1u << p.eyShift;
                layout.eyShift = p.eyShift;
                layout.pixelsPerPage = 64u * height;
                layout.table.resize(32u * height * 64u);
                uint8_t *mem = p.bits == 32u ? mem32.data() : mem16.data();
                // Blocks 0..31 with a one-page-wide buffer: the page index is 0, so the address is the table entry.
                for (uint32_t block = 0; block < 32u; ++block)
                    for (uint32_t y = 0; y < height; ++y)
                        for (uint32_t x = 0; x < 64u; ++x)
                            layout.table[(block * height + y) * 64u + x] = static_cast<uint16_t>(p.read(mem, block, 1u, x, y));
            }
            return out;
        }();
        return layouts.data();
    }

    // A frame or Z buffer: direct address math for the formats the draw paths use, GSMem's per-pixel functions
    // for the rest.
    struct Surface
    {
        enum Kind : uint8_t
        {
            Generic,
            Bits32,
            Bits24,
            Bits16
        };
        Kind kind = Generic;
        uint32_t psm = 0, bp = 0, bw = 0;
        const uint16_t *table = nullptr; // layout rows for bp % 32
        uint32_t basePage = 0, eyShift = 0, eyMask = 0, pixelsPerPage = 0;

        void setup(uint32_t psmIn, uint32_t bpIn, uint32_t bwIn)
        {
            psm = psmIn & 0x3Fu;
            bp = bpIn;
            bw = bwIn;
            uint32_t layout = kLayoutCount;
            switch (psm)
            {
            case GS_PSM_CT32: kind = Bits32; layout = kLayoutC32; break;
            case GS_PSM_CT24: kind = Bits24; layout = kLayoutC32; break;
            case GS_PSM_Z32: kind = Bits32; layout = kLayoutZ32; break;
            case GS_PSM_Z24: kind = Bits24; layout = kLayoutZ32; break;
            case GS_PSM_CT16: kind = Bits16; layout = kLayoutC16; break;
            case GS_PSM_CT16S: kind = Bits16; layout = kLayoutC16S; break;
            case GS_PSM_Z16: kind = Bits16; layout = kLayoutZ16; break;
            case GS_PSM_Z16S: kind = Bits16; layout = kLayoutZ16S; break;
            default: kind = Generic; return;
            }
            const SwizzleLayout &l = swizzleLayouts()[layout];
            eyShift = l.eyShift;
            eyMask = (1u << l.eyShift) - 1u;
            pixelsPerPage = l.pixelsPerPage;
            table = l.table.data() + static_cast<size_t>(bp % 32u) * (static_cast<size_t>(1u) << l.eyShift) * 64u;
            basePage = bp / 32u;
        }

        // Byte offset of pixel (x, y) in local memory: GSMem's Address() and the wrap of its Read/Write, in the
        // same u32 arithmetic (the page row is bw pages: 64-pixel-wide pages).
        PS2X_GS_INLINE uint32_t offset(uint32_t x, uint32_t y) const
        {
            const uint32_t page = basePage + (y >> eyShift) * bw + (x >> 6u);
            const uint32_t pixel = page * pixelsPerPage + table[((y & eyMask) << 6u) | (x & 63u)];
            if (kind == Bits16)
                return ((pixel * 16u) / 8u) & (GSMem::MEMORY_SIZE - 2u);
            return ((pixel * 32u) / 8u) & (GSMem::MEMORY_SIZE - 4u);
        }

        PS2X_GS_INLINE uint32_t read(const uint8_t *vram, uint32_t off) const
        {
            if (kind == Bits16)
            {
                uint16_t v;
                std::memcpy(&v, vram + off, 2u);
                return v;
            }
            uint32_t v;
            std::memcpy(&v, vram + off, 4u);
            return kind == Bits24 ? (v & 0x00FFFFFFu) : v;
        }

        PS2X_GS_INLINE void write(uint8_t *vram, uint32_t off, uint32_t value) const
        {
            if (kind == Bits16)
            {
                const uint16_t v = static_cast<uint16_t>(value);
                std::memcpy(vram + off, &v, 2u);
                return;
            }
            if (kind == Bits24)
            {
                uint32_t old;
                std::memcpy(&old, vram + off, 4u);
                value = (old & 0xFF000000u) | (value & 0x00FFFFFFu);
            }
            std::memcpy(vram + off, &value, 4u);
        }
    };
}

struct GSCpuBackend::PixelPipe
{
    // What one alpha-test outcome (pass or fail) means for the pixel.
    struct Outcome
    {
        bool writesAnything = false;
        bool writesFramebuffer = false;
        bool readsFramebuffer = false;   // the old frame value is needed (blend, mask, kept alpha, DATE)
        bool preserveDestinationAlpha = false;
        bool forceAlphaMsb = false;      // FBA
        bool writesDepth = false;        // ZMSK applied
    };

    int scissorX0 = 0, scissorX1 = 0, scissorY0 = 0, scissorY1 = 0;
    uint64_t test = 0;
    Outcome pass, fail;
    bool fog = false;
    uint8_t fogR = 0, fogG = 0, fogB = 0;
    bool destinationAlphaTest = false; // DATE on a format with destination alpha
    uint32_t destinationAlphaShift = 0;
    bool destinationAlphaMode = false; // DATM
    uint32_t ztest = 0;
    bool blend = false, pabe = false;
    uint8_t asel = 0, bsel = 0, csel = 0, dsel = 0, fix = 0;
    bool frame16 = false, frame24 = false;
    bool dither = false;
    uint64_t dimx = 0;
    uint32_t fbmsk = 0;
    Surface frame, depth;
};

void GSCpuBackend::SetupPixelPipe(const GSDrawState &state, PixelPipe &pipe) const
{
    const auto &ctx = state.context;
    pipe.scissorX0 = ctx.scissor.x0;
    pipe.scissorX1 = ctx.scissor.x1;
    pipe.scissorY0 = ctx.scissor.y0;
    pipe.scissorY1 = ctx.scissor.y1;
    pipe.test = ctx.test;
    pipe.fog = state.prim.fge;
    pipe.fogR = state.fogR;
    pipe.fogG = state.fogG;
    pipe.fogB = state.fogB;

    const u32 fbw = std::max<u32>(ctx.frame.fbw, 1u);
    const u32 fpsm = ctx.frame.psm;
    pipe.frame.setup(fpsm, GSInternal::framePageBaseToBlock(ctx.frame.fbp), fbw);
    pipe.depth.setup(ctx.zbuf.psm, GSInternal::framePageBaseToBlock(ctx.zbuf.zbp), fbw);
    pipe.frame16 = bitsPerPixel(static_cast<uint8_t>(fpsm)) == 16;
    pipe.frame24 = fpsm == GS_PSM_CT24;

    pipe.ztest = static_cast<uint32_t>((ctx.test >> 17) & 3u);
    pipe.blend = state.prim.abe;
    pipe.pabe = state.pabe;
    const uint64_t alphaReg = ctx.alpha;
    pipe.asel = alphaReg & 3;
    pipe.bsel = (alphaReg >> 2) & 3;
    pipe.csel = (alphaReg >> 4) & 3;
    pipe.dsel = (alphaReg >> 6) & 3;
    pipe.fix = static_cast<uint8_t>((alphaReg >> 32) & 0xFF);
    pipe.fbmsk = ctx.frame.fbmsk;
    pipe.dither = (state.dthe & 1u) != 0u && pipe.frame16;
    pipe.dimx = state.dimx;

    // passesDestinationAlphaTest() with the per-primitive part worked out.
    const bool date = ((ctx.test >> 14) & 0x1u) != 0u;
    pipe.destinationAlphaMode = ((ctx.test >> 15) & 0x1u) != 0u;
    const uint8_t fpsm8 = static_cast<uint8_t>(fpsm);
    pipe.destinationAlphaTest = date && (fpsm8 == GS_PSM_CT32 || fpsm8 == GS_PSM_CT16 || fpsm8 == GS_PSM_CT16S);
    pipe.destinationAlphaShift = fpsm8 == GS_PSM_CT32 ? 31u : 15u;
    const bool destinationAlphaTestNeedsRead = date && (fpsm == GS_PSM_CT32 || fpsm == GS_PSM_CT16 || fpsm == GS_PSM_CT16S);

    auto outcome = [&](const PixelWriteMask &writeMask)
    {
        PixelPipe::Outcome o;
        o.writesAnything = writeMask.writesAnything();
        o.writesFramebuffer = writeMask.writesFramebuffer();
        o.preserveDestinationAlpha = writeMask.writeRgb && !writeMask.writeAlpha && fpsm == GS_PSM_CT32;
        o.readsFramebuffer = destinationAlphaTestNeedsRead ||
                             (writeMask.writesFramebuffer() && ((ctx.frame.fbmsk != 0) || state.prim.abe || o.preserveDestinationAlpha));
        o.forceAlphaMsb = writeMask.writeAlpha && (ctx.fba & 0x1ull) != 0ull && ctx.frame.psm != GS_PSM_CT24;
        o.writesDepth = writeMask.writeDepth && !ctx.zbuf.zmask;
        return o;
    };
    pipe.pass = outcome(PixelWriteMask{});
    pipe.fail = outcome(alphaFailMask(ctx.test, fpsm8));
}

PS2X_GS_INLINE void GSCpuBackend::WritePixel(const PixelPipe &pipe, int x, int y, int z, uint8_t r, uint8_t g, uint8_t b, uint8_t a, uint8_t fog)
{
    if (x < pipe.scissorX0 || x > pipe.scissorX1 || y < pipe.scissorY0 || y > pipe.scissorY1)
        return;

    if (pipe.fog)
    {
        const uint32_t inverseFog = 255u - fog;
        auto applyFog = [&](uint8_t input, uint8_t fogColor) -> uint8_t
        {
            return static_cast<uint8_t>(((static_cast<uint32_t>(fog) * input) >> 8) + ((inverseFog * fogColor) >> 8));
        };

        r = applyFog(r, pipe.fogR);
        g = applyFog(g, pipe.fogG);
        b = applyFog(b, pipe.fogB);
    }

    const PixelPipe::Outcome &out = passesAlphaTest(pipe.test, a) ? pipe.pass : pipe.fail;
    if (!out.writesAnything)
        return;

    const Surface &frame = pipe.frame;
    const Surface &depth = pipe.depth;
    const u32 ux = static_cast<u32>(x), uy = static_cast<u32>(y);
    // One address per buffer for its read and its write.
    const bool frameDirect = frame.kind != Surface::Generic;
    const u32 frameOffset = (frameDirect && (out.readsFramebuffer || out.writesFramebuffer)) ? frame.offset(ux, uy) : 0u;

    u32 rawFramebufferPixel = 0;
    u32 fbrgba = 0;
    if (out.readsFramebuffer)
    {
        rawFramebufferPixel = frameDirect ? frame.read(m_vram, frameOffset)
                                          : m_readVramFuncs[frame.psm](m_vram, frame.bp, frame.bw, ux, uy);
        fbrgba = rawFramebufferPixel;

        if (pipe.frame16)
        {
            fbrgba = Rgba5551ToRgba8888(fbrgba);
        }
        else if (pipe.frame24)
        {
            // The GS supplies 0x80 as destination alpha for RGB24 blending.
            fbrgba |= 0x80000000u;
        }
    }

    if (pipe.destinationAlphaTest &&
        (((rawFramebufferPixel >> pipe.destinationAlphaShift) & 0x1u) != 0u) != pipe.destinationAlphaMode)
    {
        return;
    }

    const bool depthDirect = depth.kind != Surface::Generic;
    const u32 depthOffset = (depthDirect && (pipe.ztest >= 2u || out.writesDepth)) ? depth.offset(ux, uy) : 0u;
    if (pipe.ztest != 1u)
    {
        if (pipe.ztest == 0u)
            return;
        const uint32_t storedZ = depthDirect ? depth.read(m_vram, depthOffset)
                                             : m_readVramFuncs[depth.psm](m_vram, depth.bp, depth.bw, ux, uy);
        const bool zpass = pipe.ztest == 2u ? static_cast<uint32_t>(z) >= storedZ : static_cast<uint32_t>(z) > storedZ;
        if (!zpass)
            return;
    }

    if (out.writesFramebuffer)
    {
        if (pipe.blend)
        {
            uint8_t dr = fbrgba & 0xFF;
            uint8_t dg = (fbrgba >> 8) & 0xFF;
            uint8_t db = (fbrgba >> 16) & 0xFF;
            uint8_t da = (fbrgba >> 24) & 0xFF;

            // PABE disables alpha blending when the source alpha MSB is clear.
            if (!(pipe.pabe && (a & 0x80u) == 0u))
            {
                auto pickRGB = [&](uint8_t sel, int cs, int cd) -> int
                {
                    if (sel == 0)
                        return cs;
                    if (sel == 1)
                        return cd;
                    return 0;
                };
                int cAlpha = (pipe.csel == 0) ? a : (pipe.csel == 1) ? da
                                                                     : pipe.fix;

                r = clampU8(((pickRGB(pipe.asel, r, dr) - pickRGB(pipe.bsel, r, dr)) * cAlpha >> 7) + pickRGB(pipe.dsel, r, dr));
                g = clampU8(((pickRGB(pipe.asel, g, dg) - pickRGB(pipe.bsel, g, dg)) * cAlpha >> 7) + pickRGB(pipe.dsel, g, dg));
                b = clampU8(((pickRGB(pipe.asel, b, db) - pickRGB(pipe.bsel, b, db)) * cAlpha >> 7) + pickRGB(pipe.dsel, b, db));
            }
        }

        if (out.forceAlphaMsb)
        {
            a = static_cast<uint8_t>(a | 0x80u);
        }

        if (pipe.dither)
        {
            const int cell = static_cast<int>((pipe.dimx >> ((((y & 3) * 4) + (x & 3)) * 4)) & 7u);
            const int d = cell >= 4 ? cell - 8 : cell;
            r = clampU8(r + d);
            g = clampU8(g + d);
            b = clampU8(b + d);
        }

        u32 pixel = pack32(r, g, b, a);

        if (pipe.fbmsk != 0)
        {
            pixel = (pixel & ~pipe.fbmsk) | (fbrgba & pipe.fbmsk);
        }

        if (out.preserveDestinationAlpha)
        {
            pixel = (pixel & 0x00FFFFFFu) | (fbrgba & 0xFF000000u);
        }

        // format conversion
        if (pipe.frame16)
        {
            pixel = Rgba8888ToRgba5551(pixel);
        }

        if (frameDirect)
            frame.write(m_vram, frameOffset, pixel);
        else
            m_writeVramFuncs[frame.psm](m_vram, frame.bp, frame.bw, ux, uy, pixel);
    }

    if (out.writesDepth)
    {
        if (depthDirect)
            depth.write(m_vram, depthOffset, static_cast<u32>(z));
        else
            m_writeVramFuncs[depth.psm](m_vram, depth.bp, depth.bw, ux, uy, static_cast<u32>(z));
    }
}

void GSCpuBackend::Submit(const GSPrimitiveBatch &batch)
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_vram || batch.vertexCount == 0u)
        return;
    DrawPrimitive(batch);
}

void GSCpuBackend::Flush()
{
    // CPU backend is immediate. GPU backends may submit command buffers here.
}

void GSCpuBackend::Sync(GSSyncReason)
{
    // CPU backend is immediate. GPU backends may wait on fences/readbacks here.
}

void GSCpuBackend::DrawPrimitive(const GSPrimitiveBatch &batch)
{
    const GSDrawState &state = batch.state;
    const auto &ctx = state.context;
    PS2_IF_AGRESSIVE_LOGS({
        const uint32_t primitiveIndex = s_debugPrimitiveCount.fetch_add(1u, std::memory_order_relaxed);
        if (primitiveIndex < 64u)
        {
            std::cout << "[gs:prim] idx=" << primitiveIndex
                      << " type=" << static_cast<uint32_t>(state.prim.type)
                      << " tme=" << static_cast<uint32_t>(state.prim.tme)
                      << " abe=" << static_cast<uint32_t>(state.prim.abe)
                      << " fst=" << static_cast<uint32_t>(state.prim.fst)
                      << " ctxt=" << static_cast<uint32_t>(state.prim.ctxt)
                      << " fbp=" << ctx.frame.fbp
                      << " fbw=" << ctx.frame.fbw
                      << " psm=0x" << std::hex << static_cast<uint32_t>(ctx.frame.psm) << std::dec
                      << " tex0=("
                      << "tbp0=" << ctx.tex0.tbp0
                      << " tbw=" << static_cast<uint32_t>(ctx.tex0.tbw)
                      << " psm=0x" << std::hex << static_cast<uint32_t>(ctx.tex0.psm) << std::dec
                      << " tw=" << static_cast<uint32_t>(ctx.tex0.tw)
                      << " th=" << static_cast<uint32_t>(ctx.tex0.th)
                      << " tcc=" << static_cast<uint32_t>(ctx.tex0.tcc)
                      << " tfx=" << static_cast<uint32_t>(ctx.tex0.tfx)
                      << " cbp=" << ctx.tex0.cbp
                      << " cpsm=0x" << std::hex << static_cast<uint32_t>(ctx.tex0.cpsm) << std::dec
                      << " csm=" << static_cast<uint32_t>(ctx.tex0.csm)
                      << " csa=" << static_cast<uint32_t>(ctx.tex0.csa)
                      << ")"
                      << " texclut=("
                      << "cbw=" << static_cast<uint32_t>(state.texclut.cbw)
                      << " cou=" << static_cast<uint32_t>(state.texclut.cou)
                      << " cov=" << state.texclut.cov
                      << ")"
                      << " ofx=" << (ctx.xyoffset.ofx >> 4)
                      << " ofy=" << (ctx.xyoffset.ofy >> 4)
                      << " scissor=(" << ctx.scissor.x0
                      << "," << ctx.scissor.y0
                      << ")-(" << ctx.scissor.x1
                      << "," << ctx.scissor.y1 << ")"
                      << " test=0x" << std::hex << ctx.test
                      << " alpha=0x" << ctx.alpha
                      << std::dec
                      << " v0=(" << batch.vertices[0].x << "," << batch.vertices[0].y << ")"
                      << " uv0=(" << (batch.vertices[0].u >> 4) << "," << (batch.vertices[0].v >> 4) << ")"
                      << " stq0=(" << batch.vertices[0].s << "," << batch.vertices[0].t << "," << batch.vertices[0].q << ")"
                      << " v1=(" << batch.vertices[1].x << "," << batch.vertices[1].y << ")"
                      << " uv1=(" << (batch.vertices[1].u >> 4) << "," << (batch.vertices[1].v >> 4) << ")"
                      << " stq1=(" << batch.vertices[1].s << "," << batch.vertices[1].t << "," << batch.vertices[1].q << ")"
                      << " v2=(" << batch.vertices[2].x << "," << batch.vertices[2].y << ")"
                      << " uv2=(" << (batch.vertices[2].u >> 4) << "," << (batch.vertices[2].v >> 4) << ")"
                      << " stq2=(" << batch.vertices[2].s << "," << batch.vertices[2].t << "," << batch.vertices[2].q << ")"
                      << " rgba0=(" << static_cast<uint32_t>(batch.vertices[0].r) << ","
                      << static_cast<uint32_t>(batch.vertices[0].g) << ","
                      << static_cast<uint32_t>(batch.vertices[0].b) << ","
                      << static_cast<uint32_t>(batch.vertices[0].a) << ")"
                      << " rgba1=(" << static_cast<uint32_t>(batch.vertices[1].r) << ","
                      << static_cast<uint32_t>(batch.vertices[1].g) << ","
                      << static_cast<uint32_t>(batch.vertices[1].b) << ","
                      << static_cast<uint32_t>(batch.vertices[1].a) << ")"
                      << " rgba2=(" << static_cast<uint32_t>(batch.vertices[2].r) << ","
                      << static_cast<uint32_t>(batch.vertices[2].g) << ","
                      << static_cast<uint32_t>(batch.vertices[2].b) << ","
                      << static_cast<uint32_t>(batch.vertices[2].a) << ")"
                      << std::endl;
        }
    });

    PS2_IF_AGRESSIVE_LOGS({
        if ((state.prim.ctxt != 0u || ctx.frame.fbp == 150u) &&
            s_debugContext1PrimitiveCount.fetch_add(1u, std::memory_order_relaxed) < 32u)
        {
            std::cout << "[gs:copy-prim]"
                      << " type=" << static_cast<uint32_t>(state.prim.type)
                      << " tme=" << static_cast<uint32_t>(state.prim.tme)
                      << " abe=" << static_cast<uint32_t>(state.prim.abe)
                      << " fst=" << static_cast<uint32_t>(state.prim.fst)
                      << " ctxt=" << static_cast<uint32_t>(state.prim.ctxt)
                      << " fbp=" << ctx.frame.fbp
                      << " fbw=" << ctx.frame.fbw
                      << " psm=0x" << std::hex << static_cast<uint32_t>(ctx.frame.psm) << std::dec
                      << " tex0=("
                      << "tbp0=" << ctx.tex0.tbp0
                      << " tbw=" << static_cast<uint32_t>(ctx.tex0.tbw)
                      << " psm=0x" << std::hex << static_cast<uint32_t>(ctx.tex0.psm) << std::dec
                      << " tcc=" << static_cast<uint32_t>(ctx.tex0.tcc)
                      << " tfx=" << static_cast<uint32_t>(ctx.tex0.tfx)
                      << " cbp=" << ctx.tex0.cbp
                      << " cpsm=0x" << std::hex << static_cast<uint32_t>(ctx.tex0.cpsm) << std::dec
                      << " csm=" << static_cast<uint32_t>(ctx.tex0.csm)
                      << " csa=" << static_cast<uint32_t>(ctx.tex0.csa)
                      << ")"
                      << " texclut=("
                      << "cbw=" << static_cast<uint32_t>(state.texclut.cbw)
                      << " cou=" << static_cast<uint32_t>(state.texclut.cou)
                      << " cov=" << state.texclut.cov
                      << ")"
                      << " ofx=" << (ctx.xyoffset.ofx >> 4)
                      << " ofy=" << (ctx.xyoffset.ofy >> 4)
                      << " scissor=(" << ctx.scissor.x0
                      << "," << ctx.scissor.y0
                      << ")-(" << ctx.scissor.x1
                      << "," << ctx.scissor.y1 << ")"
                      << " test=0x" << std::hex << ctx.test
                      << " alpha=0x" << ctx.alpha
                      << std::dec << std::endl;
        }
    });

    PixelPipe pipe;
    SetupPixelPipe(state, pipe);
    // ZTST NEVER, or an alpha test that keeps nothing either way: no pixel can be written.
    if (pipe.ztest == 0u || (!pipe.pass.writesAnything && !pipe.fail.writesAnything))
        return;

    if (state.prim.tme)
        SetupTextureSampler(state);
    PrepareTextureRegion(batch);
    switch (state.prim.type)
    {
    case GS_PRIM_SPRITE:
        DrawSprite(batch, pipe);
        break;
    case GS_PRIM_TRIANGLE:
    case GS_PRIM_TRISTRIP:
    case GS_PRIM_TRIFAN:
        DrawTriangle(batch, pipe);
        break;
    case GS_PRIM_LINE:
    case GS_PRIM_LINESTRIP:
        DrawLine(batch, pipe);
        break;
    case GS_PRIM_POINT:
    {
        const GSVertex &v = batch.vertices[0];
        const auto &ctx = state.context;
        int px = static_cast<int>(v.x) - (ctx.xyoffset.ofx >> 4);
        int py = static_cast<int>(v.y) - (ctx.xyoffset.ofy >> 4);
        WritePixel(pipe, px, py, static_cast<u32>(v.z), v.r, v.g, v.b, v.a, v.fog);
        break;
    }
    default:
        break;
    }
}

void GSCpuBackend::SetupTextureSampler(const GSDrawState &state)
{
    const uint64_t clamp = state.context.clamp;
    TextureSampler &ts = m_sampler;
    ts.texW = state.textureWidth;
    ts.texH = state.textureHeight;
    ts.texWf = static_cast<float>(ts.texW);
    ts.texHf = static_cast<float>(ts.texH);
    ts.wrapU = static_cast<uint8_t>(clamp & 0x3u);
    ts.wrapV = static_cast<uint8_t>((clamp >> 2) & 0x3u);
    ts.minU = static_cast<uint16_t>((clamp >> 4) & 0x3FFu);
    ts.maxU = static_cast<uint16_t>((clamp >> 14) & 0x3FFu);
    ts.minV = static_cast<uint16_t>((clamp >> 24) & 0x3FFu);
    ts.maxV = static_cast<uint16_t>((clamp >> 34) & 0x3FFu);
    ts.fixedUv = state.prim.fst;
    ts.linear = state.linearFilter;
}

// Kept out of line: the draw loops call it per pixel, and its float code must stay as it is (inlined, the compiler
// could fuse its multiplies with the callers' arithmetic differently).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
uint32_t GSCpuBackend::SampleTexture(const GSDrawState &state, float s, float t, float q, uint16_t u, uint16_t v)
{
    const TextureSampler &ts = m_sampler;
    const int texW = ts.texW;
    const int texH = ts.texH;
    const uint8_t wrapU = ts.wrapU;
    const uint8_t wrapV = ts.wrapV;
    const uint16_t minU = ts.minU;
    const uint16_t maxU = ts.maxU;
    const uint16_t minV = ts.minV;
    const uint16_t maxV = ts.maxV;

    float texUf, texVf;
    if (ts.fixedUv)
    {
        texUf = static_cast<float>(u) / 16.0f;
        texVf = static_cast<float>(v) / 16.0f;
    }
    else
    {
        const float invQ = 1.0f / fabsQ(q);
        texUf = s * invQ * ts.texWf;
        texVf = t * invQ * ts.texHf;
    }

    const bool regionValid = m_region.valid;
    const int regionU0 = m_region.u0, regionV0 = m_region.v0;
    const uint32_t regionW = static_cast<uint32_t>(m_region.w), regionH = static_cast<uint32_t>(m_region.h);
    const uint32_t *regionTexels = m_region.texels.data();
    auto samplePoint = [&](int sampleU, int sampleV) -> uint32_t
    {
        sampleU = wrapTextureCoordinate(sampleU, texW, wrapU, minU, maxU);
        sampleV = wrapTextureCoordinate(sampleV, texH, wrapV, minV, maxV);

        const uint32_t ru = static_cast<uint32_t>(sampleU - regionU0);
        const uint32_t rv = static_cast<uint32_t>(sampleV - regionV0);
        if (regionValid && ru < regionW && rv < regionH)
            return regionTexels[static_cast<size_t>(rv) * static_cast<size_t>(regionW) + ru];
        return TexelUnlocked(state, static_cast<uint32_t>(sampleU), static_cast<uint32_t>(sampleV));
    };

    if (!ts.linear)
    {
        return samplePoint(static_cast<int>(texUf), static_cast<int>(texVf));
    }

    const float sampleU = texUf - 0.5f;
    const float sampleV = texVf - 0.5f;
    const int u0 = static_cast<int>(std::floor(sampleU));
    const int v0 = static_cast<int>(std::floor(sampleV));
    const int u1 = u0 + 1;
    const int v1 = v0 + 1;
    const float fx = sampleU - static_cast<float>(u0);
    const float fy = sampleV - static_cast<float>(v0);

    const uint32_t c00 = samplePoint(u0, v0);
    const uint32_t c10 = samplePoint(u1, v0);
    const uint32_t c01 = samplePoint(u0, v1);
    const uint32_t c11 = samplePoint(u1, v1);

#if defined(__SSE4_1__)
    // The four channels of lerpChannel() at once: the same float operations in the same order, so the same result.
    const __m128 vfx = _mm_set1_ps(fx);
    const __m128 vfy = _mm_set1_ps(fy);
    const __m128 f00 = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(c00))));
    const __m128 f10 = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(c10))));
    const __m128 f01 = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(c01))));
    const __m128 f11 = _mm_cvtepi32_ps(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(static_cast<int>(c11))));
    const __m128 top = _mm_add_ps(f00, _mm_mul_ps(_mm_sub_ps(f10, f00), vfx));
    const __m128 bottom = _mm_add_ps(f01, _mm_mul_ps(_mm_sub_ps(f11, f01), vfx));
    const __m128 mixed = _mm_add_ps(_mm_add_ps(top, _mm_mul_ps(_mm_sub_ps(bottom, top), vfy)), _mm_set1_ps(0.5f));
    const __m128i ints = _mm_cvttps_epi32(mixed);
    const __m128i words = _mm_packus_epi32(ints, ints);
    return static_cast<uint32_t>(_mm_cvtsi128_si32(_mm_packus_epi16(words, words)));
#else
    const uint8_t r = lerpChannel(static_cast<uint8_t>(c00 & 0xFFu),
                                  static_cast<uint8_t>(c10 & 0xFFu),
                                  static_cast<uint8_t>(c01 & 0xFFu),
                                  static_cast<uint8_t>(c11 & 0xFFu),
                                  fx, fy);
    const uint8_t g = lerpChannel(static_cast<uint8_t>((c00 >> 8) & 0xFFu),
                                  static_cast<uint8_t>((c10 >> 8) & 0xFFu),
                                  static_cast<uint8_t>((c01 >> 8) & 0xFFu),
                                  static_cast<uint8_t>((c11 >> 8) & 0xFFu),
                                  fx, fy);
    const uint8_t b = lerpChannel(static_cast<uint8_t>((c00 >> 16) & 0xFFu),
                                  static_cast<uint8_t>((c10 >> 16) & 0xFFu),
                                  static_cast<uint8_t>((c01 >> 16) & 0xFFu),
                                  static_cast<uint8_t>((c11 >> 16) & 0xFFu),
                                  fx, fy);
    const uint8_t a = lerpChannel(static_cast<uint8_t>((c00 >> 24) & 0xFFu),
                                  static_cast<uint8_t>((c10 >> 24) & 0xFFu),
                                  static_cast<uint8_t>((c01 >> 24) & 0xFFu),
                                  static_cast<uint8_t>((c11 >> 24) & 0xFFu),
                                  fx, fy);

    return static_cast<uint32_t>(r) |
           (static_cast<uint32_t>(g) << 8) |
           (static_cast<uint32_t>(b) << 16) |
           (static_cast<uint32_t>(a) << 24);
#endif
}

void GSCpuBackend::PrepareTextureRegion(const GSPrimitiveBatch &batch)
{
    m_region.valid = false;
    const GSDrawState &state = batch.state;
    if (!state.prim.tme)
        return;
    int count = 0;
    switch (state.prim.type)
    {
    case GS_PRIM_SPRITE:
        count = 2;
        break;
    case GS_PRIM_TRIANGLE:
    case GS_PRIM_TRISTRIP:
    case GS_PRIM_TRIFAN:
        count = 3;
        break;
    default:
        return;
    }
    const int texW = state.textureWidth;
    const int texH = state.textureHeight;
    if (texW <= 0 || texH <= 0)
        return;

    // Texel bounds from the vertices: inside a primitive the coordinates (s/q and t/q too) stay between the
    // vertices' values. One texel more on each side covers bilinear filtering and rounding; anything outside the
    // region (wrapped coordinates, say) is still decoded per sample, so the bounds only decide what is cached.
    float uMin = 1e30f, uMax = -1e30f, vMin = 1e30f, vMax = -1e30f;
    float xMin = 1e30f, xMax = -1e30f, yMin = 1e30f, yMax = -1e30f;
    for (int i = 0; i < count; ++i)
    {
        const GSVertex &vx = batch.vertices[static_cast<size_t>(i)];
        float u, v;
        if (state.prim.fst)
        {
            u = static_cast<float>(vx.u) / 16.0f;
            v = static_cast<float>(vx.v) / 16.0f;
        }
        else
        {
            const float q = fabsQ(vx.q);
            u = vx.s / q * static_cast<float>(texW);
            v = vx.t / q * static_cast<float>(texH);
        }
        if (!std::isfinite(u) || !std::isfinite(v))
            return;
        uMin = std::min(uMin, u);
        uMax = std::max(uMax, u);
        vMin = std::min(vMin, v);
        vMax = std::max(vMax, v);
        xMin = std::min(xMin, vx.x);
        xMax = std::max(xMax, vx.x);
        yMin = std::min(yMin, vx.y);
        yMax = std::max(yMax, vx.y);
    }
    const float clampLo = -4.0f, clampHi = 4096.0f;
    const int u0 = std::max(0, static_cast<int>(std::floor(std::clamp(uMin, clampLo, clampHi))) - 1);
    const int v0 = std::max(0, static_cast<int>(std::floor(std::clamp(vMin, clampLo, clampHi))) - 1);
    const int u1 = std::min(texW - 1, static_cast<int>(std::ceil(std::clamp(uMax, clampLo, clampHi))) + 1);
    const int v1 = std::min(texH - 1, static_cast<int>(std::ceil(std::clamp(vMax, clampLo, clampHi))) + 1);
    if (u0 > u1 || v0 > v1)
        return;
    const int64_t texels = static_cast<int64_t>(u1 - u0 + 1) * (v1 - v0 + 1);
    // Only worth it when the primitive takes at least as many samples as the region has texels.
    // Screen bounds clipped to the scissor (vertex x/y are pixels plus the window offset).
    const auto &ctx = state.context;
    const float ofx = static_cast<float>(ctx.xyoffset.ofx >> 4), ofy = static_cast<float>(ctx.xyoffset.ofy >> 4);
    const float sx0 = std::max(xMin - ofx, static_cast<float>(ctx.scissor.x0));
    const float sx1 = std::min(xMax - ofx, static_cast<float>(ctx.scissor.x1));
    const float sy0 = std::max(yMin - ofy, static_cast<float>(ctx.scissor.y0));
    const float sy1 = std::min(yMax - ofy, static_cast<float>(ctx.scissor.y1));
    if (!(sx1 >= sx0) || !(sy1 >= sy0))
        return;
    const int64_t pixels = static_cast<int64_t>(sx1 - sx0 + 1.0f) * static_cast<int64_t>(sy1 - sy0 + 1.0f);
    const int64_t samples = pixels * (state.linearFilter ? 4 : 1) / (count == 3 ? 2 : 1);
    if (texels > samples || texels > (int64_t{1} << 20))
        return;

    m_region.u0 = u0;
    m_region.v0 = v0;
    m_region.w = u1 - u0 + 1;
    m_region.h = v1 - v0 + 1;
    m_region.texels.resize(static_cast<size_t>(texels));
    uint32_t *dst = m_region.texels.data();
    for (int y = v0; y <= v1; ++y)
        for (int x = u0; x <= u1; ++x)
            *dst++ = TexelUnlocked(state, static_cast<uint32_t>(x), static_cast<uint32_t>(y));
    m_region.valid = true;
}

void GSCpuBackend::DrawSprite(const GSPrimitiveBatch &batch, const PixelPipe &pipe)
{
    const GSDrawState &state = batch.state;
    const GSVertex &v0 = batch.vertices[0];
    const GSVertex &v1 = batch.vertices[1];
    const auto &ctx = state.context;

    int ofx = ctx.xyoffset.ofx >> 4;
    int ofy = ctx.xyoffset.ofy >> 4;

    int x0 = static_cast<int>(v0.x) - ofx;
    int y0 = static_cast<int>(v0.y) - ofy;
    int x1 = static_cast<int>(v1.x) - ofx;
    int y1 = static_cast<int>(v1.y) - ofy;
    u32 z1 = static_cast<u32>(v1.z);

    if (x0 > x1)
        std::swap(x0, x1);
    if (y0 > y1)
        std::swap(y0, y1);

    const int unclippedX0 = x0;
    const int unclippedY0 = y0;
    const int spanX = std::max(1, x1 - x0);
    const int spanY = std::max(1, y1 - y0);
    const int unclippedX1 = unclippedX0 + spanX - 1;
    const int unclippedY1 = unclippedY0 + spanY - 1;

    // If the sprite rectangle is fully outside scissor, nothing should render.
    if (unclippedX1 < ctx.scissor.x0 || unclippedX0 > ctx.scissor.x1 ||
        unclippedY1 < ctx.scissor.y0 || unclippedY0 > ctx.scissor.y1)
        return;

    const int drawX0 = clampInt(unclippedX0, ctx.scissor.x0, ctx.scissor.x1);
    const int drawY0 = clampInt(unclippedY0, ctx.scissor.y0, ctx.scissor.y1);
    const int drawX1 = clampInt(unclippedX1, ctx.scissor.x0, ctx.scissor.x1);
    const int drawY1 = clampInt(unclippedY1, ctx.scissor.y0, ctx.scissor.y1);

    const uint64_t alphaReg = ctx.alpha;
    const uint8_t alphaMode = static_cast<uint8_t>(alphaReg & 0xFFu);
    const uint8_t alphaFix = static_cast<uint8_t>((alphaReg >> 32) & 0xFFu);

    uint8_t r = v1.r, g = v1.g, b = v1.b, a = v1.a;

    if (state.prim.tme)
    {
        const auto &tex = ctx.tex0;
        const int texW = state.textureWidth;
        const int texH = state.textureHeight;

        float u0f, v0f, u1f, v1f;
        if (state.prim.fst)
        {
            u0f = static_cast<float>(v0.u >> 4);
            v0f = static_cast<float>(v0.v >> 4);
            u1f = static_cast<float>(v1.u >> 4);
            v1f = static_cast<float>(v1.v >> 4);
        }
        else
        {
            const float q0 = fabsQ(v0.q);
            const float q1 = fabsQ(v1.q);
            u0f = (v0.s / q0) * static_cast<float>(texW);
            v0f = (v0.t / q0) * static_cast<float>(texH);
            u1f = (v1.s / q1) * static_cast<float>(texW);
            v1f = (v1.t / q1) * static_cast<float>(texH);
        }

        float spriteW = static_cast<float>(spanX);
        float spriteH = static_cast<float>(spanY);
        if (spriteW < 1.0f)
            spriteW = 1.0f;
        if (spriteH < 1.0f)
            spriteH = 1.0f;

        // The texture coordinate of a column is the same on every row: worked out once per column, with the same
        // expressions as before.
        const bool fixedUv = state.prim.fst;
        const size_t columns = static_cast<size_t>(drawX1 - drawX0 + 1);
        if (fixedUv)
            m_spriteColumnU.resize(columns);
        else
            m_spriteColumnS.resize(columns);
        for (int x = drawX0; x <= drawX1; ++x)
        {
            float tx = (static_cast<float>(x - unclippedX0) + 0.5f) / spriteW;
            float texUf = u0f + (u1f - u0f) * tx;
            if (fixedUv)
            {
                const int fixedU = static_cast<int>((texUf * 16.0f) + 0.5f);
                m_spriteColumnU[static_cast<size_t>(x - drawX0)] = static_cast<uint16_t>(clampInt(fixedU, 0, 0xFFFF));
            }
            else
            {
                m_spriteColumnS[static_cast<size_t>(x - drawX0)] = texUf / static_cast<float>(texW);
            }
        }
        const uint16_t *columnU = m_spriteColumnU.data();
        const float *columnS = m_spriteColumnS.data();
        const int vr = r, vg = g, vb = b, va = a;
        const uint8_t fog = v1.fog;

        for (int y = drawY0; y <= drawY1; ++y)
        {
            float ty = (static_cast<float>(y - unclippedY0) + 0.5f) / spriteH;
            float texVf = v0f + (v1f - v0f) * ty;
            uint16_t sampleV = 0;
            float rowT = 0.0f;
            if (fixedUv)
            {
                const int fixedV = static_cast<int>((texVf * 16.0f) + 0.5f);
                sampleV = static_cast<uint16_t>(clampInt(fixedV, 0, 0xFFFF));
            }
            else
            {
                rowT = texVf / static_cast<float>(texH);
            }

            for (int x = drawX0; x <= drawX1; ++x)
            {
                const size_t column = static_cast<size_t>(x - drawX0);
                const uint32_t texel = fixedUv ? SampleTexture(state, 0.0f, 0.0f, 1.0f, columnU[column], sampleV)
                                               : SampleTexture(state, columnS[column], rowT, 1.0f, 0u, 0u);

                uint8_t tr = static_cast<uint8_t>(texel & 0xFF);
                uint8_t tg = static_cast<uint8_t>((texel >> 8) & 0xFF);
                uint8_t tb = static_cast<uint8_t>((texel >> 16) & 0xFF);
                uint8_t ta = static_cast<uint8_t>((texel >> 24) & 0xFF);

                const TextureCombineResult color = combineTexture(tex, static_cast<uint8_t>(vr), static_cast<uint8_t>(vg),
                                                                  static_cast<uint8_t>(vb), static_cast<uint8_t>(va), tr, tg, tb, ta);
                WritePixel(pipe, x, y, z1, color.r, color.g, color.b, color.a, fog);
            }
        }
    }
    else
    {
        for (int y = drawY0; y <= drawY1; ++y)
            for (int x = drawX0; x <= drawX1; ++x)
                WritePixel(pipe, x, y, z1, r, g, b, a, v1.fog);
    }
}

void GSCpuBackend::DrawTriangle(const GSPrimitiveBatch &batch, const PixelPipe &pipe)
{
    const GSDrawState &state = batch.state;
    const GSVertex &v0 = batch.vertices[0];
    const GSVertex &v1 = batch.vertices[1];
    const GSVertex &v2 = batch.vertices[2];
    const auto &ctx = state.context;

    int ofx = ctx.xyoffset.ofx >> 4;
    int ofy = ctx.xyoffset.ofy >> 4;

    float fx0 = v0.x - static_cast<float>(ofx);
    float fy0 = v0.y - static_cast<float>(ofy);
    float fx1 = v1.x - static_cast<float>(ofx);
    float fy1 = v1.y - static_cast<float>(ofy);
    float fx2 = v2.x - static_cast<float>(ofx);
    float fy2 = v2.y - static_cast<float>(ofy);

    int minX = static_cast<int>(std::floor(std::min({fx0, fx1, fx2})));
    int maxX = static_cast<int>(std::ceil(std::max({fx0, fx1, fx2})));
    int minY = static_cast<int>(std::floor(std::min({fy0, fy1, fy2})));
    int maxY = static_cast<int>(std::ceil(std::max({fy0, fy1, fy2})));

    minX = clampInt(minX, ctx.scissor.x0, ctx.scissor.x1);
    maxX = clampInt(maxX, ctx.scissor.x0, ctx.scissor.x1);
    minY = clampInt(minY, ctx.scissor.y0, ctx.scissor.y1);
    maxY = clampInt(maxY, ctx.scissor.y0, ctx.scissor.y1);

    float denom = (fy1 - fy2) * (fx0 - fx2) + (fx2 - fx1) * (fy0 - fy2);
    if (std::fabs(denom) < 0.001f)
        return;

    const float winding = (denom < 0.0f) ? -1.0f : 1.0f;
    const float invAbsDenom = 1.0f / std::fabs(denom);
    constexpr float kEdgeEpsilon = 1.0e-4f;

    // Edge coefficients: the same values the weight expressions below used to compute in place.
    const float e0x = fy1 - fy2, e0y = fx2 - fx1;
    const float e1x = fy2 - fy0, e1y = fx0 - fx2;

    // Vertex attributes in locals: the same values (the same integer promotions), read once instead of per pixel.
    const double z0 = v0.z, z1 = v1.z, z2 = v2.z;
    const int r0 = v0.r, r1 = v1.r, r2 = v2.r;
    const int g0 = v0.g, g1 = v1.g, g2 = v2.g;
    const int b0 = v0.b, b1 = v1.b, b2 = v2.b;
    const int a0 = v0.a, a1 = v1.a, a2 = v2.a;
    const int u0 = v0.u, u1 = v1.u, u2 = v2.u;
    const int vv0 = v0.v, vv1 = v1.v, vv2 = v2.v;
    const float s0 = v0.s, s1 = v1.s, s2 = v2.s;
    const float t0 = v0.t, t1 = v1.t, t2 = v2.t;
    const float q0 = v0.q, q1 = v1.q, q2 = v2.q;
    const int fog0 = v0.fog, fog1 = v1.fog, fog2 = v2.fog;
    const bool gouraud = state.prim.iip;
    const bool textured = state.prim.tme;
    const bool fixedUv = state.prim.fst;
    const auto &tex = ctx.tex0;

    // Row spans. The weights are linear in x; worked out in double with a bound on the float rounding of the
    // per-pixel expressions (a few ulps, the bound allows 64), a pixel outside the span fails the float edge test
    // below for certain, so skipping it changes nothing. Pixels inside the span still take the exact test.
    // Only for sane coordinates (finite, no overflow in the bound).
    const auto sane = [](float f) { return std::fabs(f) < 1.0e6f; };
    const bool useSpans = sane(fx0) && sane(fy0) && sane(fx1) && sane(fy1) && sane(fx2) && sane(fy2) &&
                          std::isfinite(invAbsDenom) && maxX - minX >= 4;
    const double scale = static_cast<double>(winding) * static_cast<double>(invAbsDenom);
    const double absScale = std::fabs(scale);
    const double eps = static_cast<double>(kEdgeEpsilon);
    constexpr double kRel = 1.0 / 262144.0; // 2^-18

    for (int y = minY; y <= maxY; ++y)
    {
        float py = static_cast<float>(y) + 0.5f;
        int rowX0 = minX, rowX1 = maxX;
        if (useSpans)
        {
            const double dy = static_cast<double>(py) - static_cast<double>(fy2);
            const double dxLo = static_cast<double>(minX) + 0.5 - static_cast<double>(fx2);
            const double dxHi = static_cast<double>(maxX) + 0.5 - static_cast<double>(fx2);
            // w(x) = slope * x + icpt in real arithmetic, err bounds |float w - w| over the row.
            auto edge = [&](float ex, float ey, double &slope, double &icpt, double &err, double &mag)
            {
                const double a = ex, b = ey;
                slope = scale * a;
                icpt = scale * (a * (0.5 - static_cast<double>(fx2)) + b * dy);
                mag = (std::max(std::fabs(a * dxLo), std::fabs(a * dxHi)) + std::fabs(b * dy)) * absScale;
                err = mag * kRel;
            };
            double sl0, ic0, er0, mg0, sl1, ic1, er1, mg1;
            edge(e0x, e0y, sl0, ic0, er0, mg0);
            edge(e1x, e1y, sl1, ic1, er1, mg1);
            const double sl2 = -(sl0 + sl1);
            const double ic2 = 1.0 - ic0 - ic1;
            const double er2 = er0 + er1 + (1.0 + mg0 + mg1) * kRel;
            const double lo = static_cast<double>(minX), hi = static_cast<double>(maxX);
            double spanLo = lo, spanHi = hi;
            bool empty = false;
            auto clip = [&](double slope, double icpt, double err)
            {
                // Certain failure where slope * x + icpt < -eps - err.
                const double limit = -eps - err - icpt;
                if (slope > 0.0)
                    spanLo = std::max(spanLo, std::ceil(std::clamp(limit / slope, lo - 2.0, hi + 2.0)) - 1.0);
                else if (slope < 0.0)
                    spanHi = std::min(spanHi, std::floor(std::clamp(limit / slope, lo - 2.0, hi + 2.0)) + 1.0);
                else if (limit > 0.0) // constant weight below the threshold
                    empty = true;
            };
            clip(sl0, ic0, er0);
            clip(sl1, ic1, er1);
            clip(sl2, ic2, er2);
            if (empty || spanLo > spanHi)
                continue;
            rowX0 = static_cast<int>(spanLo);
            rowX1 = static_cast<int>(spanHi);
        }

        for (int x = rowX0; x <= rowX1; ++x)
        {
            float px = static_cast<float>(x) + 0.5f;

            float w0 = ((e0x * (px - fx2) + e0y * (py - fy2)) * winding) * invAbsDenom;
            float w1 = ((e1x * (px - fx2) + e1y * (py - fy2)) * winding) * invAbsDenom;
            float w2 = 1.0f - w0 - w1;

            if (w0 < -kEdgeEpsilon || w1 < -kEdgeEpsilon || w2 < -kEdgeEpsilon)
                continue;

            double z = z0 * w0 + z1 * w1 + z2 * w2;

            uint8_t r, g, b, a;
            if (gouraud)
            {
                r = clampU8(static_cast<int>(r0 * w0 + r1 * w1 + r2 * w2));
                g = clampU8(static_cast<int>(g0 * w0 + g1 * w1 + g2 * w2));
                b = clampU8(static_cast<int>(b0 * w0 + b1 * w1 + b2 * w2));
                a = clampU8(static_cast<int>(a0 * w0 + a1 * w1 + a2 * w2));
            }
            else
            {
                r = static_cast<uint8_t>(r2);
                g = static_cast<uint8_t>(g2);
                b = static_cast<uint8_t>(b2);
                a = static_cast<uint8_t>(a2);
            }

            if (textured)
            {
                float is, it, iq;
                uint16_t iu, iv;
                if (fixedUv)
                {
                    iu = static_cast<uint16_t>(u0 * w0 + u1 * w1 + u2 * w2);
                    iv = static_cast<uint16_t>(vv0 * w0 + vv1 * w1 + vv2 * w2);
                    is = 0.0f;
                    it = 0.0f;
                    iq = 1.0f;
                }
                else
                {
                    // The GS DDA interpolates the homogeneous S, T and Q
                    // values. Texel coordinates are calculated from S/Q and
                    // T/Q only after interpolation.
                    is = s0 * w0 + s1 * w1 + s2 * w2;
                    it = t0 * w0 + t1 * w1 + t2 * w2;
                    iq = q0 * w0 + q1 * w1 + q2 * w2;
                    iu = 0;
                    iv = 0;
                }

                uint32_t texel = SampleTexture(state, is, it, iq, iu, iv);

                uint8_t tr = static_cast<uint8_t>(texel & 0xFF);
                uint8_t tg = static_cast<uint8_t>((texel >> 8) & 0xFF);
                uint8_t tb = static_cast<uint8_t>((texel >> 16) & 0xFF);
                uint8_t ta = static_cast<uint8_t>((texel >> 24) & 0xFF);

                const TextureCombineResult color = combineTexture(tex, r, g, b, a, tr, tg, tb, ta);

                r = color.r;
                g = color.g;
                b = color.b;
                a = color.a;
            }

            const uint8_t fog = clampU8(static_cast<int>(fog0 * w0 + fog1 * w1 + fog2 * w2));
            WritePixel(pipe, x, y, static_cast<u32>(z + 0.5), r, g, b, a, fog);
        }
    }
}

void GSCpuBackend::DrawLine(const GSPrimitiveBatch &batch, const PixelPipe &pipe)
{
    const GSDrawState &state = batch.state;
    const GSVertex &v0 = batch.vertices[0];
    const GSVertex &v1 = batch.vertices[1];
    const auto &ctx = state.context;

    int ofx = ctx.xyoffset.ofx >> 4;
    int ofy = ctx.xyoffset.ofy >> 4;

    int x0 = static_cast<int>(v0.x) - ofx;
    int y0 = static_cast<int>(v0.y) - ofy;
    int x1 = static_cast<int>(v1.x) - ofx;
    int y1 = static_cast<int>(v1.y) - ofy;

    int dx = std::abs(x1 - x0);
    int dy = -std::abs(y1 - y0);
    int sx = (x0 < x1) ? 1 : -1;
    int sy = (y0 < y1) ? 1 : -1;
    int err = dx + dy;

    int totalSteps = std::max(std::abs(x1 - x0), std::abs(y1 - y0));
    if (totalSteps == 0)
        totalSteps = 1;
    int step = 0;

    for (;;)
    {
        float t = static_cast<float>(step) / static_cast<float>(totalSteps);
        uint8_t r, g, b, a;
        if (state.prim.iip)
        {
            r = clampU8(static_cast<int>(v0.r + (v1.r - v0.r) * t));
            g = clampU8(static_cast<int>(v0.g + (v1.g - v0.g) * t));
            b = clampU8(static_cast<int>(v0.b + (v1.b - v0.b) * t));
            a = clampU8(static_cast<int>(v0.a + (v1.a - v0.a) * t));
        }
        else
        {
            r = v1.r;
            g = v1.g;
            b = v1.b;
            a = v1.a;
        }

        double z = (v0.z + (v1.z - v0.z) * t);
        const uint8_t fog = clampU8(static_cast<int>(v0.fog + (v1.fog - v0.fog) * t));
        WritePixel(pipe, x0, y0, static_cast<u32>(z), r, g, b, a, fog);

        if (x0 == x1 && y0 == y1)
            break;

        int e2 = 2 * err;
        if (e2 >= dy)
        {
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx)
        {
            err += dx;
            y0 += sy;
        }
        ++step;
    }
}
