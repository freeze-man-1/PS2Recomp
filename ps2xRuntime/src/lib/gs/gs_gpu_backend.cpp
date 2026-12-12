// OpenGL ES 3.0 / WebGL2 GS raster backend. See gs_gpu_backend.h.
//
// Rasterization rules mirror GSCpuBackend (the reference):
//  - XYOFFSET is applied as (ofx >> 4); vertex x/y arrive in pixels.
//  - Sprites cover integer-truncated [x0, x0+max(1,x1-x0)); texture coordinates are linear
//    across that span with v0's coordinate on the left/top edge, sampled at pixel centers; with
//    FST the per-vertex coordinate is (u >> 4) and the per-pixel coordinate rounds to 1/16.
//  - Triangles sample at pixel centers; Gouraud colors truncate; flat shading uses v2 (GL's
//    provoking vertex); STQ is interpolated linearly (w = 1) and divided per pixel.
//  - TFX/TCC combine, fog, alpha test and TEST.AFAIL, ALPHA blend, PABE, FBA, FBMSK (byte
//    granular), ZTST/ZMSK follow WritePixel(). Points and lines are untextured, as in the CPU path.
// Render-target alpha is stored as min(A, 128) / 128 so a blend factor of As or Ad maps to
// GL's SRC_ALPHA / DST_ALPHA. Known approximations (counted in PS2X_GS_STATS): DATE is ignored,
// blend factors above 1.0 saturate, partial-byte FBMSK writes the whole channel, triangle edges
// follow GL's top-left rule instead of the CPU path's inclusive edges.

#include "runtime/ps2_vu1_thread.h"
#include "ThreadNaming.h"
#include "runtime/gs/gs_gpu_backend.h"
#include "runtime/gs/gs_packed.h"
#include "gs_plain.h"
#include "gs_skin.h"
// skinPersp 698 records (gs_skin.h unwrappedXYW): the screen positions of triangle `tri` of the strip (vertices
// tri .. tri + 2) without the 12.4 wrap, so that the GPU clips what the program would have. False when a vertex is
// behind the camera: the triangle is not drawn.
static inline bool skinUnwrap(GSVertex *v3, const float *xyw, uint32_t tri)
{
    for (uint32_t k = 0; k < 3u; ++k)
    {
        const float *p = xyw + 3u * (tri + k);
        if (!(p[2] > 0.0f))
            return false;
        v3[k].x = static_cast<float>(ps2x::skin::ftoi4(p[0])) / 16.0f;
        v3[k].y = static_cast<float>(ps2x::skin::ftoi4(p[1])) / 16.0f;
    }
    return true;
}

#if !defined(__EMSCRIPTEN__)
#include "ps2_simd.h"
#endif

#include "ps2_host_backend.h"
#include "runtime/gs/ps2_gs_common.h"
#include "runtime/gs/ps2_gs_memory.h"

#include "runtime/ps2_gl.h"
#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#include <emscripten/threading.h>
#include <climits>
#include <pthread.h>

// Direct display (GsCommandThread, PS2X_WEB_DIRECT): the GS thread runs as tasks of its worker's event loop.
extern "C" void ps2x_gs_tick(void *thread);
extern "C" void ps2x_gs_show();
// The next tick as soon as possible: a MessageChannel message (setTimeout is clamped to 4 ms when nested).
EM_JS(void, ps2x_gs_post_tick, (void *thread), {
    var port = globalThis.ps2xGsPort;
    if (!port)
    {
        var ch = new MessageChannel();
        ch.port1.onmessage = function(e) { _ps2x_gs_tick(e.data); };
        port = globalThis.ps2xGsPort = ch.port2;
    }
    port.postMessage(thread);
});
// The next tick when `word` (the ring's write counter, low half) changes from `value`, or after `ms`.
EM_JS(void, ps2x_gs_wait_tick, (void *thread, void *word, int value, double ms), {
    var w = Atomics.waitAsync(HEAP32, word >> 2, value, ms);
    if (w.async)
        w.value.then(function() { _ps2x_gs_tick(thread); });
    else
        globalThis.ps2xGsPort.postMessage(thread);
});
// Draw the next snapshot at the display's next refresh (ps2x_gs_show).
EM_JS(void, ps2x_gs_request_show, (), { requestAnimationFrame(function() { _ps2x_gs_show(); }); });
EM_JS(int, ps2x_gs_direct_supported, (), {
    return typeof Atomics.waitAsync == "function" && typeof requestAnimationFrame == "function" &&
           typeof MessageChannel == "function" ? 1 : 0;
});
#endif
#if defined(__linux__)
#include <pthread.h>
#endif
#include <functional>
#include <thread>

#include <algorithm>
#include <chrono>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <thread>

namespace ps2x::perf
{
    // Read by the per-second log (PS2X_PERF_LOG): time the game thread waited for the GS thread at a picture's end,
    // and time the window waited for a picture's snapshot.
    std::atomic<uint64_t> latchWaitNs{0u}, latchWaitMaxNs{0u}, presentWaitNs{0u};
    // The window thread's wait for the backend mutex when it takes a picture, and its time holding it.
    std::atomic<uint64_t> hostLockWaitMaxNs{0u}, hostLockHoldMaxNs{0u};
    // The game thread's wait for room in the GS command ring (the GS thread is behind), and the GS thread's time
    // with nothing to do.
    std::atomic<uint64_t> ringFullNs{0u}, gsIdleNs{0u};
    // Web direct display: frames the GS thread drew into the page's canvas.
    std::atomic<uint64_t> webFramesShown{0u};
}

namespace
{
    // The window thread takes the backend mutex once a picture; the GS thread takes it for every run of primitives.
    // Windows' mutex is unfair: the GS thread took it back each time it let go and kept the window waiting 15-45 ms
    // (a dropped picture) on a user's PC. The GS thread lets a waiting window go first.
    std::atomic<int> g_hostWantsLock{0};
    inline void yieldToHost()
    {
        while (g_hostWantsLock.load(std::memory_order_acquire) != 0)
            std::this_thread::yield();
    }
    inline void noteMaxNs(std::atomic<uint64_t> &slot, uint64_t ns)
    {
        if (ns > slot.load(std::memory_order_relaxed))
            slot.store(ns, std::memory_order_relaxed);
    }
}

namespace
{
    constexpr uint32_t kSurfaceHeight = 512u;

    // PS2X_GS_SCALE=1..4: GL render targets at that many pixels per GS pixel along each axis. Everything recorded
    // stays in GS pixels; only the GL side (surfaces, viewports, copies to and from local memory, the presented
    // picture) is scaled.
    int gsScale()
    {
        static const int scale = []
        {
            const char *v = std::getenv("PS2X_GS_SCALE");
            const int n = v ? std::atoi(v) : 1;
            return std::clamp(n, 1, 4);
        }();
        return scale;
    }
    constexpr uint32_t kTexFromSurface = 0x80000000u;
    // PS2X_GS_TEXN: most texture cache entries (default 2048).
    size_t maxTextures()
    {
        static const size_t n = [] {
            const char *v = std::getenv("PS2X_GS_TEXN");
            return v ? std::max<size_t>(std::strtoul(v, nullptr, 10), 16u) : size_t{2048};
        }();
        return n;
    }
#define kMaxTextures maxTextures()
    // Decoded textures are also limited by size. Paletted textures are keyed by the whole CLUT's content, so a scene that
    // loads many palettes in a changing order (a battle when the camera turns) decodes a new copy of the same texture
    // for each palette state; 2048 of them could be several GB of GL textures. On the web they live in the browser's
    // GPU process, and with integrated graphics in system RAM: the whole PC locked up.
    // PS2X_GS_TEXMB: texture cache budget in MB (default 256 on the web, 1024 elsewhere).
    uint64_t textureBudgetBytes()
    {
        static const uint64_t b = [] {
            const char *v = std::getenv("PS2X_GS_TEXMB");
#if defined(__EMSCRIPTEN__)
            const uint64_t mb = 256u;
#else
            const uint64_t mb = 1024u;
#endif
            return (v ? std::max<uint64_t>(std::strtoull(v, nullptr, 10), 8u) : mb) << 20u;
        }();
        return b;
    }
#define kTextureBudgetBytes textureBudgetBytes()

    std::atomic<GSGpuBackend *> g_active{nullptr};
#if defined(__EMSCRIPTEN__)
    std::atomic<bool> g_webDirect{false}; // the GS thread draws frames straight into the page's #screen
#endif

    bool isIndexedPsm(uint8_t psm)
    {
        return psm == GS_PSM_T8 || psm == GS_PSM_T8H || psm == GS_PSM_T4 || psm == GS_PSM_T4HL || psm == GS_PSM_T4HH;
    }

    bool isSixteenBitPsm(uint8_t psm)
    {
        const uint8_t low = psm & 0x0Fu;
        return low == 2u || low == 10u;
    }

    // High-resolution glyphs (PS2X_GS_GLYPHS=<HDFONT.BIN>, made by a game's tools): a game that draws each character
    // as its own small two-colour texture gets that texture replaced by an anti-aliased one at the render scale, so
    // text stays sharp when the picture is scaled. A texture is recognised by its ink (texels that are not black):
    // the key is 64-bit FNV-1a of the bytes (ink width, ink height, ink bits), the bits being the box around the ink
    // row by row, 8 to a byte from bit 0. File: "HDF2", u32 scale, u32 count, then per glyph u64 key, u8 w, u8 h,
    // u8 ink x, u8 ink y, and (w*scale) x (h*scale) coverage bytes. The large glyph goes where the texture's ink is.
    constexpr uint32_t kGlyphCell = 32u; // texture size the glyphs come in
    struct HdGlyph
    {
        uint32_t w = 0u, h = 0u;       // at the table's scale
        int32_t inkX = 0, inkY = 0;    // where the ink box starts, in texels
        std::vector<uint8_t> coverage; // w x h
    };
    struct HdGlyphs
    {
        uint32_t scale = 1u; // = gsScale()
        std::unordered_map<uint64_t, HdGlyph> glyphs;
    };

    // Area-averages a w x h coverage image to dw x dh.
    std::vector<uint8_t> resampleCoverage(const uint8_t *src, uint32_t w, uint32_t h, uint32_t dw, uint32_t dh)
    {
        auto pass = [](const std::vector<float> &in, uint32_t n, uint32_t lines, uint32_t stride, uint32_t step, uint32_t dn)
        {
            // Resamples `lines` lines of n values (element i of line l at l*stride + i*step) to dn values each.
            std::vector<float> out(static_cast<size_t>(lines) * dn);
            const float ratio = static_cast<float>(n) / static_cast<float>(dn);
            for (uint32_t l = 0; l < lines; ++l)
                for (uint32_t d = 0; d < dn; ++d)
                {
                    const float a = d * ratio, b = (d + 1) * ratio;
                    float sum = 0.0f;
                    for (uint32_t s = static_cast<uint32_t>(a); s < n && static_cast<float>(s) < b; ++s)
                        sum += in[static_cast<size_t>(l) * stride + s * step] *
                               (std::min(b, static_cast<float>(s + 1)) - std::max(a, static_cast<float>(s)));
                    out[static_cast<size_t>(l) * dn + d] = sum / ratio;
                }
            return out;
        };
        std::vector<float> img(src, src + static_cast<size_t>(w) * h);
        const std::vector<float> rows = pass(img, w, h, w, 1u, dw); // h lines of dw
        std::vector<float> cols = pass(rows, h, dw, 1u, dw, dh);    // dw lines (columns) of dh
        std::vector<uint8_t> out(static_cast<size_t>(dw) * dh);
        for (uint32_t x = 0; x < dw; ++x)
            for (uint32_t y = 0; y < dh; ++y)
                out[static_cast<size_t>(y) * dw + x] = static_cast<uint8_t>(std::clamp(cols[static_cast<size_t>(x) * dh + y] + 0.5f, 0.0f, 255.0f));
        return out;
    }

    const HdGlyphs *hdGlyphs()
    {
        static const HdGlyphs *table = []() -> const HdGlyphs *
        {
            const char *path = std::getenv("PS2X_GS_GLYPHS");
            const uint32_t k = static_cast<uint32_t>(gsScale());
            if (!path || !*path || k < 2u)
                return nullptr;
            FILE *f = std::fopen(path, "rb");
            if (!f)
            {
                std::fprintf(stderr, "[gs:gpu] no glyph file %s\n", path);
                return nullptr;
            }
            auto *g = new HdGlyphs();
            g->scale = k;
            char magic[4] = {};
            uint32_t head[2] = {};
            if (std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "HDF2", 4) == 0 && std::fread(head, 4, 2, f) == 2 &&
                head[0] >= 1u && head[0] <= 16u)
            {
                const uint32_t s = head[0];
                std::vector<uint8_t> src;
                for (uint32_t i = 0; i < head[1]; ++i)
                {
                    uint64_t key = 0u;
                    uint8_t d[4] = {};
                    if (std::fread(&key, 8, 1, f) != 1 || std::fread(d, 1, 4, f) != 4)
                        break;
                    const uint32_t w = d[0], h = d[1];
                    src.resize(static_cast<size_t>(w) * s * h * s);
                    if (std::fread(src.data(), 1, src.size(), f) != src.size())
                        break;
                    if (w == 0u || h == 0u || w > kGlyphCell || h > kGlyphCell)
                        continue;
                    HdGlyph &glyph = g->glyphs[key];
                    glyph.w = w * k;
                    glyph.h = h * k;
                    glyph.inkX = d[2];
                    glyph.inkY = d[3];
                    glyph.coverage = resampleCoverage(src.data(), w * s, h * s, w * k, h * k);
                }
            }
            else
                std::fprintf(stderr, "[gs:gpu] %s is not a glyph file (HDF2); rebuild it with the game's tools\n", path);
            std::fclose(f);
            std::fprintf(stderr, "[gs:gpu] %zu high-resolution glyphs at %ux from %s\n", g->glyphs.size(), k, path);
            return g;
        }();
        return table;
    }

    // `pixels` is a decoded kGlyphCell-square texture. When it is a known glyph (two colours, its ink's key in the
    // table), fills `out` with it at the table's scale: each texel blends the two colours by coverage.
    bool hdGlyph(const HdGlyphs &g, const GSWords &pixels, std::vector<uint32_t> &out)
    {
        constexpr uint32_t N = kGlyphCell;
        uint32_t on = 0u, off = 0u;
        bool haveOn = false, haveOff = false;
        uint32_t x0 = N, y0 = N, x1 = 0u, y1 = 0u;
        for (uint32_t i = 0; i < N * N; ++i)
        {
            const uint32_t p = pixels[i];
            if ((p & 0xFFFFFFu) != 0u)
            {
                if (haveOn && p != on)
                    return false;
                on = p;
                haveOn = true;
                x0 = std::min(x0, i % N);
                x1 = std::max(x1, i % N);
                y0 = std::min(y0, i / N);
                y1 = std::max(y1, i / N);
            }
            else
            {
                if (haveOff && p != off)
                    return false;
                off = p;
                haveOff = true;
            }
        }
        if (!haveOn || !haveOff)
            return false;
        const uint32_t iw = x1 - x0 + 1u, ih = y1 - y0 + 1u;
        uint8_t bits[N * N / 8] = {};
        for (uint32_t y = 0; y < ih; ++y)
            for (uint32_t x = 0; x < iw; ++x)
                if ((pixels[(y0 + y) * N + x0 + x] & 0xFFFFFFu) != 0u)
                {
                    const uint32_t i = y * iw + x;
                    bits[i >> 3] |= static_cast<uint8_t>(1u << (i & 7u));
                }
        uint64_t key = 0xcbf29ce484222325ull;
        key = (key ^ iw) * 0x100000001b3ull;
        key = (key ^ ih) * 0x100000001b3ull;
        for (uint32_t i = 0; i < (iw * ih + 7u) / 8u; ++i)
            key = (key ^ bits[i]) * 0x100000001b3ull;
        const auto it = g.glyphs.find(key);
        // PS2X_GS_GLYPH_TRACE: prints the first textures that look like glyphs but are not in the table.
        static int traced = std::getenv("PS2X_GS_GLYPH_TRACE") ? 0 : 1000;
        if (traced < 40 && it == g.glyphs.end())
        {
            ++traced;
            std::fprintf(stderr, "[gs:gpu:glyph] unknown ink %ux%u at %u,%u\n", iw, ih, x0, y0);
            for (uint32_t y = y0; y <= y1; ++y)
            {
                char row[N + 1] = {};
                for (uint32_t x = x0; x <= x1; ++x)
                    row[x - x0] = (pixels[y * N + x] & 0xFFFFFFu) != 0u ? '#' : '.';
                std::fprintf(stderr, "[gs:gpu:glyph]   %s\n", row);
            }
        }
        if (it == g.glyphs.end())
            return false;
        const HdGlyph &glyph = it->second;
        const uint32_t k = g.scale, n = N * k;
        uint32_t lut[256];
        for (uint32_t a = 0; a < 256u; ++a)
        {
            uint32_t px = 0u;
            for (uint32_t ch = 0; ch < 32u; ch += 8u)
            {
                const uint32_t c0 = (off >> ch) & 255u, c1 = (on >> ch) & 255u;
                px |= ((c0 * (255u - a) + c1 * a + 127u) / 255u) << ch;
            }
            lut[a] = px;
        }
        out.assign(static_cast<size_t>(n) * n, off);
        const int32_t ox = (static_cast<int32_t>(x0) - glyph.inkX) * static_cast<int32_t>(k);
        const int32_t oy = (static_cast<int32_t>(y0) - glyph.inkY) * static_cast<int32_t>(k);
        for (uint32_t y = 0; y < glyph.h; ++y)
        {
            const int32_t ty = oy + static_cast<int32_t>(y);
            if (ty < 0 || ty >= static_cast<int32_t>(n))
                continue;
            for (uint32_t x = 0; x < glyph.w; ++x)
            {
                const int32_t tx = ox + static_cast<int32_t>(x);
                if (tx >= 0 && tx < static_cast<int32_t>(n))
                    out[static_cast<size_t>(ty) * n + tx] = lut[glyph.coverage[static_cast<size_t>(y) * glyph.w + x]];
            }
        }
        return true;
    }

    struct PageDims
    {
        uint32_t w;
        uint32_t h;
    };

    PageDims pageDims(uint8_t psm)
    {
        switch (psm)
        {
        case GS_PSM_CT16:
        case GS_PSM_CT16S:
        case GS_PSM_Z16:
        case GS_PSM_Z16S:
            return {64u, 64u};
        case GS_PSM_T8:
            return {128u, 64u};
        case GS_PSM_T4:
            return {128u, 128u};
        default: // 32-bit layouts, including T8H/T4HL/T4HH which live in CT32 pages
            return {64u, 32u};
        }
    }

    // Conservative set of VRAM pages a rect of a buffer touches. basePtr in 256-byte blocks,
    // bw in 64-pixel units.
    void markRect(GSGpuBackend::PageSet &pages, uint8_t psm, uint32_t basePtr, uint32_t bw,
                  uint32_t x0, uint32_t y0, uint32_t width, uint32_t height)
    {
        if (width == 0u || height == 0u)
            return;
        const PageDims dims = pageDims(psm);
        const uint32_t ppr = std::max<uint32_t>(1u, (std::max<uint32_t>(bw, 1u) * 64u + dims.w - 1u) / dims.w);
        const uint32_t basePage = basePtr >> 5u;
        const bool unaligned = (basePtr & 31u) != 0u;
        const uint32_t py0 = y0 / dims.h;
        const uint32_t py1 = (y0 + height - 1u) / dims.h;
        uint32_t px0 = x0 / dims.w;
        uint32_t px1 = (x0 + width - 1u) / dims.w;
        if (px1 >= ppr) // spills past the buffer width: take whole page rows
        {
            px0 = 0u;
            px1 = ppr - 1u;
        }
        for (uint32_t py = py0; py <= py1 && py - py0 < GSGpuBackend::kVramPages; ++py)
            for (uint32_t px = px0; px <= px1; ++px)
            {
                const uint32_t page = basePage + py * ppr + px;
                pages.set(page % GSGpuBackend::kVramPages);
                if (unaligned)
                    pages.set((page + 1u) % GSGpuBackend::kVramPages);
            }
    }

    // The pages a rect really writes. Same as markRect() for a page-aligned base; for an unaligned one it follows the
    // block layout instead of assuming the next page too (a small upload at the end of memory must not reach page 0).
    void markRectExact(GSGpuBackend::PageSet &pages, uint8_t psm, uint32_t basePtr, uint32_t bw,
                       uint32_t x0, uint32_t y0, uint32_t width, uint32_t height)
    {
        if ((basePtr & 31u) == 0u || width == 0u || height == 0u || width * height > 1024u * 1024u)
            return markRect(pages, psm, basePtr, bw, x0, y0, width, height);
        bw = std::max<uint32_t>(bw, 1u);
        auto visit = [&](uint32_t x, uint32_t y)
        { pages.set((GSMem::BlockIndex(psm, basePtr, bw, x, y) >> 5u) % GSGpuBackend::kVramPages); };
        const uint32_t x1 = x0 + width - 1u, y1 = y0 + height - 1u;
        for (uint32_t y = y0;; y = std::min(y + 8u, y1))
        {
            for (uint32_t x = x0;; x = std::min(x + 8u, x1))
            {
                visit(x, y);
                if (x == x1)
                    break;
            }
            if (y == y1)
                break;
        }
    }

    float depthScaleFor(uint8_t zpsm)
    {
        switch (zpsm & 0x0Fu)
        {
        case 0u:
            return 1.0f / 4294967296.0f;
        case 1u:
            return 1.0f / 16777216.0f;
        default:
            return 1.0f / 65536.0f;
        }
    }

    uint32_t encodeColorTexel(uint8_t psm, uint32_t raw)
    {
        if (isSixteenBitPsm(psm))
        {
            const uint32_t r = (raw & 31u) << 3u;
            const uint32_t g = ((raw >> 5u) & 31u) << 3u;
            const uint32_t b = ((raw >> 10u) & 31u) << 3u;
            const uint32_t a = (raw & 0x8000u) ? 255u : 0u;
            return r | (g << 8u) | (b << 16u) | (a << 24u);
        }
        if ((psm & 0x0Fu) == 1u) // 24-bit: the GS supplies 0x80 (1.0) as destination alpha
            return (raw & 0x00FFFFFFu) | 0xFF000000u;
        const uint32_t a = std::min<uint32_t>(raw >> 24u, 128u);
        return (raw & 0x00FFFFFFu) | (((a * 255u + 64u) / 128u) << 24u);
    }

    float decodeDepth(uint8_t zpsm, uint32_t raw)
    {
        switch (zpsm & 0x0Fu)
        {
        case 0u:
            return static_cast<float>(static_cast<double>(raw) / 4294967296.0);
        case 1u:
            return static_cast<float>(raw & 0x00FFFFFFu) / 16777216.0f;
        default:
            return static_cast<float>(raw & 0xFFFFu) / 65536.0f;
        }
    }

    // Inverse of encodeColorTexel for a render-target pixel; `old` supplies the bits the
    // format does not store (CT24's top byte).
    uint32_t decodeColorTexel(uint8_t psm, uint32_t rgba, uint32_t old)
    {
        const uint32_t a = (((rgba >> 24u) & 0xFFu) * 128u + 127u) / 255u;
        if (isSixteenBitPsm(psm))
            return ((rgba & 0xFFu) >> 3u) | ((((rgba >> 8u) & 0xFFu) >> 3u) << 5u) |
                   ((((rgba >> 16u) & 0xFFu) >> 3u) << 10u) | (a >= 128u ? 0x8000u : 0u);
        if ((psm & 0x0Fu) == 1u)
            return (old & 0xFF000000u) | (rgba & 0x00FFFFFFu);
        return (rgba & 0x00FFFFFFu) | (a << 24u);
    }

    // Raw depth value as the depth-pack shader produces it from what decodeDepth() stored.
    uint32_t depthRoundTrip(uint8_t zpsm, uint32_t raw)
    {
        const double d = static_cast<double>(decodeDepth(zpsm, raw));
        const double n = (zpsm & 0x0Fu) == 0u ? 4294967296.0 : ((zpsm & 0x0Fu) == 1u ? 16777216.0 : 65536.0);
        return static_cast<uint32_t>(std::min(std::floor(d * n + 0.5), 4294967040.0));
    }

    // ---- Presentation register decoding (mirrors gs_local_memory.cpp) -------------------
    GSFrameReg decodeDisplayFrame(uint64_t dispfb64)
    {
        GSFrameReg frame{};
        frame.fbp = static_cast<uint32_t>(dispfb64 & 0x1FFu);
        frame.fbw = static_cast<uint32_t>((dispfb64 >> 9) & 0x3Fu);
        frame.psm = static_cast<uint8_t>((dispfb64 >> 15) & 0x1Fu);
        return frame;
    }

    bool hasDisplaySetup(uint64_t display64, const GSFrameReg &frame)
    {
        const uint32_t dw = static_cast<uint32_t>((display64 >> 32) & 0x0FFFu);
        const uint32_t dh = static_cast<uint32_t>((display64 >> 44) & 0x07FFu);
        const uint32_t magh = static_cast<uint32_t>((display64 >> 23) & 0x0Fu);
        return frame.fbw != 0u || dw != 0u || dh != 0u || magh != 0u;
    }

    // ---- Recorded data -----------------------------------------------------------------
    struct GpuVertex
    {
        float x, y, z;
        uint8_t r, g, b, a;
        float s, t, q;
        uint8_t fog, pad[3];
    };
    static_assert(sizeof(GpuVertex) == 8u * sizeof(float));

    // Everything a draw needs besides its vertices. All 32-bit fields (no padding), compared
    // with memcmp to merge consecutive primitives into one GL draw.
    struct DrawState
    {
        int32_t surface;
        int32_t depth;   // depth surface or -1
        uint32_t texId;  // 0 = untextured; kTexFromSurface | id samples color surface `id`
        uint32_t clutId; // texId holds palette indexes (GL_R8) and this 256x1 texture their colours; 0 = none
        int32_t topology; // 0 triangles, 1 lines
        int32_t scissor[4]; // x0, y0, x1, y1 inclusive, clipped to the surface
        // Fixed function.
        int32_t blend;
        uint32_t srcRgb, dstRgb, equation;
        float blendConstAlpha;
        int32_t colorMask; // bit0 r, bit1 g, bit2 b, bit3 a
        int32_t depthFunc; // GL enum; 0 when no depth surface
        int32_t depthWrite;
        int32_t afail;     // TEST.AFAIL handled with a second pass (0 = none)
        int32_t ct32;
        int32_t accurate; // blend in the shader against a copy of the destination
        int32_t sprite;   // every primitive is a sprite (quads of 6 vertices): the compositor may take the run
        // Shader uniforms (see kFragmentShader for the layout).
        int32_t ui[10][4];
        float uf[3][4];
    };

    struct Command
    {
        enum class Type : uint8_t
        {
            CreateSurface,
            RefreshColor,
            RefreshDepth,
            UploadTexture,
            DeleteTexture,
            Draw,
            Clear,
            ResetAll,
            Snapshot, // authoritative present: copy a surface rect into present texture `id`
        };
        Type type = Type::Draw;
        int32_t surface = -1;
        uint32_t x = 0u, y = 0u, w = 0u, h = 0u;
        uint32_t fullW = 0u, fullH = 0u; // UploadTexture: allocation size (w x h is the decoded part)
        uint32_t id = 0u;
        bool depth = false;
        GSWords pixels;                          // gs_words.h: resize() does not zero-fill
        GSBytes indexes;                         // UploadTexture: palette indexes instead of pixels (a GL_R8 texture)
        std::vector<GSWords> mips;               // UploadTexture: levels 1.. (whole)
        uint32_t hd = 0u;                        // UploadTexture: hdPixels holds the texture at this scale (a glyph)
        std::vector<uint32_t> hdPixels;
        DrawState draw{};
        uint32_t first = 0u, count = 0u;
        int32_t box[4] = {0, 0, -1, -1}; // Draw: pixels its primitives cover (inclusive, scissored)
        float clear[4] = {};
        int32_t colorMask = 0xF;
        bool skin = false; // Draw: first/count are vertices of the skinning pass (Replayer::skinVbo), not of verts
    };

    struct Stats
    {
        uint64_t prims = 0, draws = 0, skippedPrims = 0;
        uint64_t texDecodes = 0, texTexels = 0, texHits = 0;
        uint64_t refreshes = 0, refreshPixels = 0;
        uint64_t surfaces = 0;
        uint64_t accurateDraws = 0;
        uint64_t date = 0, blendAd = 0, blendOverOne = 0, fbmskPartial = 0, pabe = 0, fbaConflict = 0;
        uint64_t lines = 0, points = 0, clears = 0, transfers = 0;
        uint64_t presentsGpu = 0, presentsCpu = 0, presentsMergedAsCircuit1 = 0;
        // Nanoseconds.
        uint64_t nsRecord = 0, nsTransfer = 0, nsUpload = 0, nsPresentLocked = 0;
        uint64_t nsDecode = 0, nsRefresh = 0, nsClut = 0, uploads = 0;
        // Authoritative mode.
        uint64_t flushes = 0, writebacks = 0, writebackPixels = 0, staleDirty = 0;
        uint64_t presentWaits = 0, presentWaitTimeouts = 0, presentsStale = 0, hostSyncRequests = 0;
        uint64_t nsFlush = 0, nsWriteback = 0, nsHostReadback = 0;
        uint64_t rtTextures = 0; // draws sampling a GL render target directly
        uint64_t discardedTiles = 0, skippedRefreshTiles = 0, deferredResolved = 0;
        uint64_t texHashHits = 0; // stale textures whose bytes had not changed
        uint64_t texVariantHits = 0; // stale textures whose bytes matched an earlier content still in GL
        uint64_t indexTextures = 0, paletteUploads = 0, palettesCached = 0; // decodes kept as palette indexes; palettes uploaded, cached
        uint64_t hdGlyphs = 0;    // glyph textures replaced by high-resolution ones
        // Native memory model: uploads copied straight into render targets, textures sampled from a sub-area of one,
        // and the cases that still had to write GL pixels back to local memory (should stay 0).
        uint64_t nativeRectRefreshes = 0, nativeOffsetTextures = 0, nativeAliasTransfers = 0, nativeLazyTransfers = 0;
        uint64_t nativeFallbackTexture = 0, nativeFallbackClut = 0, nativeFallbackOther = 0;
        uint64_t nsLockWait = 0;  // producer calls waiting for the backend mutex
    };

    uint64_t nowNs()
    {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now().time_since_epoch())
                                         .count());
    }

    constexpr uint32_t kMaxTiles = 1024u; // page tiles per surface: 63 pages wide x 16 rows

    struct SurfaceInfo
    {
        bool staleMaybe = true; // false: `stale` is known to be empty
        // Tile boxes (col0, row0, col1, row1) known to hold no stale tile / to be all gpuDirty, valid while the
        // recorder's tileGen equals the stored one: a mesh's triangles mostly land in tiles the one before checked.
        uint32_t freshBox[4] = {1u, 1u, 0u, 0u}, dirtyBox[4] = {1u, 1u, 0u, 0u};
        uint64_t freshGen = 0u, dirtyGen = 0u;
        std::bitset<kMaxTiles> stale; // tiles whose local memory changed behind this surface's back
        std::bitset<kMaxTiles> gpuDirty; // authoritative: tiles GL rendered that local memory lacks
        bool pending = false;            // authoritative: recorded draws not yet replayed
        GSGpuBackend::PageSet pages;     // every page the surface covers
        uint64_t refreshPx = 0, writebackPx = 0; // diagnostics (PS2X_GS_STATS)
        // Authoritative: stale tiles whose refresh is deferred because unconditional sprites
        // are overwriting them block by block (8x8 pixels; bit = by * 8 + bx). The blocks not
        // yet covered are the stale part.
        std::unordered_map<uint32_t, uint64_t> deferred;
        bool depth = false;
        uint32_t bp = 0u; // blocks
        uint32_t bw = 1u;
        uint8_t psm = 0u;
        uint32_t width = 0u;
        uint32_t height = 0u;
    };

    uint64_t surfaceKey(bool depth, uint32_t bp, uint32_t bw, uint8_t psm)
    {
        return (static_cast<uint64_t>(depth) << 40u) | (static_cast<uint64_t>(psm) << 32u) |
               (static_cast<uint64_t>(bw & 0xFFu) << 24u) | (bp & 0xFFFFFFu);
    }

    struct TexKey
    {
        uint64_t a = 0u;
        uint64_t b = 0u;
        uint64_t m1 = 0u, m2 = 0u; // mipmapped: MIPTBP1, MIPTBP2 | MXL
        bool operator==(const TexKey &o) const { return a == o.a && b == o.b && m1 == o.m1 && m2 == o.m2; }
    };

    struct TexKeyHash
    {
        size_t operator()(const TexKey &k) const { return std::hash<uint64_t>{}(k.a * 0x9E3779B97F4A7C15ull ^ k.b ^ k.m1 * 0xD6E8FEB86659FD93ull ^ (k.m2 << 7)); }
    };

    struct TexEntry
    {
        uint32_t id = 0u;
        uint64_t decodedAt = 0u;  // generation counter value when decoded
        uint64_t checkedAt = 0u;  // generation counter value when last validated
        uint64_t lastUse = 0u;
        uint32_t decodedW = 0u; // decoded extent, from texel (0,0)
        uint32_t decodedH = 0u;
        uint64_t glBytes = 0u;     // size of its GL texture (all levels)
        uint64_t contentHash = 0u; // of the texture's local-memory pages when decoded
        bool hashValid = false;
        bool indexes = false; // a GL_R8 texture of palette indexes (the draw looks the colours up in a palette texture)
        GSGpuBackend::PageSet pages;
        // Earlier contents of the same local memory, still in GL: games stream several textures through one
        // area every frame, and one that comes back is reused instead of decoded and uploaded again.
        struct Variant
        {
            uint32_t id;
            uint32_t decodedW, decodedH;
            uint64_t glBytes, contentHash, lastUse;
        };
        std::vector<Variant> variants;
    };
    constexpr size_t kMaxTexVariants = 6u;

    // PS2X_GS_PALETTE=0: indexed textures decoded to colours once per palette instead of kept as indexes that the
    // shader looks up in a palette texture. Needs the shader variants (PS2X_GS_VARIANTS).
    bool paletteLookupEnabled()
    {
        static const bool on = [] {
            const char *p = std::getenv("PS2X_GS_PALETTE");
            const char *v = std::getenv("PS2X_GS_VARIANTS");
            return (p == nullptr || std::strcmp(p, "0") != 0) && (v == nullptr || std::strcmp(v, "0") != 0);
        }();
        return on;
    }

    struct PaletteKey
    {
        uint64_t clutGen = 0u, mode = 0u;
        bool operator==(const PaletteKey &o) const { return clutGen == o.clutGen && mode == o.mode; }
    };
    struct PaletteKeyHash
    {
        size_t operator()(const PaletteKey &k) const { return std::hash<uint64_t>{}(k.clutGen * 0x9E3779B97F4A7C15ull ^ k.mode); }
    };
    struct PaletteEntry
    {
        uint32_t id = 0u;
        uint64_t lastUse = 0u;
    };
    constexpr size_t kMaxPalettes = 1024u;

    // PS2X_GS_DEFER: bit 0 color, bit 1 depth deferred overwrite tracking (default 3).
    int g_deferMask = 3;

    // PS2X_GS_MIPMAP=0: always sample level 0.
    int g_mipmaps = 1;

    // PS2X_GS_ACCURATE=0 disables shader blending (fixed-function approximations only).
    bool g_accurateBlend = true;
    // PS2X_GS_ACCURATE16: shader blending for 16-bit targets; 1 always, 0 never, unset only with framebuffer fetch.
    int g_accurate16 = -1;
    // GL_EXT_shader_framebuffer_fetch: accurate draws read the destination in the shader, in
    // primitive order, instead of from a copy made before each draw.
    std::atomic<bool> g_fbFetch{false};

    // PS2X_GS_DUMP=N: after N presents, wait for a 448-line GPU-presented frame, then print
    // every primitive of the next present interval and diff that present.
    uint64_t g_dumpAfter = 0u;
    int g_dumpState = 0; // 0 off/armed-later, 1 armed, 2 dumping, 3 done
    std::atomic<bool> g_dumping{false};
    int64_t g_dumpFbp = -1; // PS2X_GS_DUMP_FBP=n: arm the dump at the first draw into FBP n
    uint64_t g_dumpedPrims = 0u;
    uint64_t g_dumpMinPrims = 1u; // PS2X_GS_DUMP_MIN=n: keep dumping intervals until n prims

    // PS2X_GS_TRACE=N: log the first N refreshes / texture decodes / present decisions.
    int g_traceBudget = 0;
    bool trace() { return g_traceBudget > 0 && g_traceBudget-- > 0; }
    int g_dither = 1; // PS2X_GS_DITHER: 0 off, 1 opaque draws only, 2 every draw (exact)
    // PS2X_GS_LAYER_DITHER (options: Fog and glow quality): dither on additive layers (fog, glows) over 16-bit targets.
    // 1 on (high), 0 off (low; the 5-bit cut stays), unset or "auto" = on. Through framebuffer fetch the dithered fog
    // sheets were slow on an Intel HD 630 at 2x; with HIGHCOLOR they now blend in fixed function, where it costs little.
    int g_layerDither = -1;
    // PS2X_GS_FOG_LOWRES=1 (options: fog quality Low): above scale 1, heavily layered translucent draws (fog sheets,
    // about ten layers deep over the whole screen) are drawn at native resolution and blended into the scaled target.
    bool g_lowResFog = false;
    // PS2X_GS_HIGHCOLOR (default 1): keep 16-bit render targets at 8 bits per channel instead of cutting to 5, and skip
    // the dither that only hides that cut. On hardware the steps were blurred by the TV; on a sharp screen a changing
    // light slides the step edges over lit surfaces (characters) as moving contour lines. 0 = exact 5-bit output.
    bool g_highColor = true;
    bool g_options_stats = false; // mirror of PS2X_GS_STATS for the recorder
    // Timers that only feed the PS2X_GS_STATS report: a clock read is a call into JavaScript on the web.
    uint64_t statNs() { return g_options_stats ? nowNs() : 0u; }

    const char *threadName()
    {
        static thread_local char name[32] = "";
#if defined(__linux__)
        if (!name[0] && pthread_getname_np(pthread_self(), name, sizeof(name)) != 0)
            std::snprintf(name, sizeof(name), "?");
#else
        if (!name[0])
            std::snprintf(name, sizeof(name), "thread %zx", std::hash<std::thread::id>{}(std::this_thread::get_id()) & 0xffff);
#endif
        return name;
    }

    // Fast 64-bit hash of whole 8 KiB pages of local memory.
    uint64_t hashPages(const uint8_t *vram, const GSGpuBackend::PageSet &pages)
    {
        uint64_t h = 0x9E3779B97F4A7C15ull;
        if (!vram)
            return 0u;
        for (uint32_t pg = 0; pg < GSGpuBackend::kVramPages; ++pg)
        {
            if (!pages.test(pg))
                continue;
            const uint8_t *p = vram + static_cast<size_t>(pg) * 8192u;
            uint64_t a = h ^ pg, b = 0xC2B2AE3D27D4EB4Full;
            for (size_t i = 0; i < 8192u; i += 16u)
            {
                uint64_t w0, w1;
                std::memcpy(&w0, p + i, 8u);
                std::memcpy(&w1, p + i + 8u, 8u);
                a = (a ^ w0) * 0x100000001B3ull;
                b = (b ^ w1) * 0x9E3779B97F4A7C15ull;
                a = (a << 29u) | (a >> 35u);
            }
            h = (h ^ a ^ (b >> 7u)) * 0xFF51AFD7ED558CCDull;
        }
        return h;
    }

    bool envFlag(const char *name)
    {
        const char *v = std::getenv(name);
        return v && *v && std::strcmp(v, "0") != 0;
    }
}

// ============================================================================================
// Producer side (GameThread, under GSGpuBackend::m_mutex).
// ============================================================================================
struct GSGpuBackend::Recorder
{
    std::vector<SurfaceInfo> surfaces;
    uint64_t tileGen = 1u; // bumped whenever a tile turns stale or loses gpuDirty (SurfaceInfo::freshBox, dirtyBox)
    std::unordered_map<uint64_t, int32_t> surfaceIndex;
    std::vector<Command> cmds;
    std::vector<GpuVertex> verts;
    std::vector<GpuVertex> runVerts; // recordRun(): a run's vertices before its checks pass
    // recordSkinned(): skinPersp records for the skinning pass (gs_skin.h appendGpu), replayed with cmds.
    ps2x::skin::Words skinData, skinSlots;
    std::vector<GpuVertex> skinExpect; // PS2X_GPU_SKIN_SHADER_CHECK=1: the CPU's vertices for each slot
    bool lastDrawMergeable = false;
    // Without framebuffer fetch an accurate draw's primitives must not overlap (each pixel reads the destination
    // as it was before the draw). Its triangles are kept here so that a new one is tested against them exactly:
    // a strip's neighbours share an edge, so their boxes overlap but no pixel does.
    struct OpenTri
    {
        double x[3], y[3];
        double minX, minY, maxX, maxY;
    };
    std::vector<OpenTri> openTris; // triangles of cmds.back(), valid while openTrisOk
    bool openTrisOk = false;
    static constexpr size_t kMaxOpenTris = 64u; // bounds the test's cost; a longer run starts a new draw

    static OpenTri makeTri(const GpuVertex *v)
    {
        OpenTri t{};
        for (int i = 0; i < 3; ++i)
        {
            t.x[i] = v[i].x;
            t.y[i] = v[i].y;
        }
        t.minX = std::min({t.x[0], t.x[1], t.x[2]});
        t.maxX = std::max({t.x[0], t.x[1], t.x[2]});
        t.minY = std::min({t.y[0], t.y[1], t.y[2]});
        t.maxY = std::max({t.y[0], t.y[1], t.y[2]});
        return t;
    }
    // Whether the edge of `a` from vertex i to the next separates `b` from `a`. Touching the edge's line counts only
    // when the edge is one `b` shares (both ends the same points): the fill rule then gives each pixel on it to one
    // of the two. Any other contact counts as overlap.
    static bool separates(const OpenTri &a, int i, const OpenTri &b)
    {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        const double ex = a.x[j] - a.x[i], ey = a.y[j] - a.y[i];
        const double side = ex * (a.y[k] - a.y[i]) - ey * (a.x[k] - a.x[i]);
        if (side == 0.0)
            return false;
        bool shared[2] = {false, false};
        for (int m = 0; m < 3; ++m)
        {
            shared[0] |= b.x[m] == a.x[i] && b.y[m] == a.y[i];
            shared[1] |= b.x[m] == a.x[j] && b.y[m] == a.y[j];
        }
        const bool sharedEdge = shared[0] && shared[1];
        for (int m = 0; m < 3; ++m)
        {
            const double d = (ex * (b.y[m] - a.y[i]) - ey * (b.x[m] - a.x[i])) * side;
            if (d > 0.0 || (d == 0.0 && !sharedEdge))
                return false;
        }
        return true;
    }
    static bool degenerate(const OpenTri &t)
    {
        return (t.x[1] - t.x[0]) * (t.y[2] - t.y[0]) - (t.y[1] - t.y[0]) * (t.x[2] - t.x[0]) == 0.0; // covers no pixel
    }
    static bool overlap(const OpenTri &a, const OpenTri &b)
    {
        if (a.maxX < b.minX || b.maxX < a.minX || a.maxY < b.minY || b.maxY < a.minY)
            return false;
        if (degenerate(a) || degenerate(b))
            return false;
        for (int i = 0; i < 3; ++i)
            if (separates(a, i, b) || separates(b, i, a))
                return false;
        return true;
    }
    bool overlapsOpenTris(const OpenTri &t) const
    {
        for (const OpenTri &o : openTris)
            if (overlap(o, t))
                return true;
        return false;
    }

    // Authoritative mode: called before local memory over `pages` is read or partially
    // overwritten, to write GL-rendered tiles back first. May replay (and drop) every
    // recorded command; the vertices of a primitive being recorded start at pendingFirst.
    std::function<void(const PageSet &)> syncHook;
    static constexpr size_t kNoPending = ~size_t{0};
    size_t pendingFirst = kNoPending;

    PageSet transferDirty;

    // Native memory model (PS2X_GS_NATIVE, default on): local memory holds what was uploaded, never what GL drew.
    // Uploads reach render targets as exact rectangles; a texture over GL-drawn tiles samples the render target;
    // writing GL pixels back is a counted fallback for anything else.
    struct TransferRect
    {
        uint8_t psm;
        uint32_t bp, bw, x, y, w, h;
    };
    std::vector<TransferRect> transferRects;

    // Current writer (the surfaces the recorded draws go to) and the region it touched.
    int32_t writerColor = -1;
    int32_t writerDepth = -1;
    bool writerHasBox = false;
    bool writerDepthWrites = false;
    int32_t box[4] = {0, 0, 0, 0};
    bool writerPagesValid = false;
    PageSet writerPages;

    std::array<uint64_t, kVramPages> pageGen{};
    uint64_t genCounter = 1u;

    std::unordered_map<TexKey, TexEntry, TexKeyHash> textures;
    uint64_t textureBytes = 0u; // sum of glBytes
    // The last triangle's draw state and what record() derived from it.
    bool fastValid = false;
    GSDrawState fastState{};
    DrawState fastDs{};
    TexEntry *fastTex = nullptr; // map nodes do not move
    // cmds[fastCmdIndex] is a draw whose state equals fastDs (record() sets it after every push or merge; a flush
    // clears lastDrawMergeable, so a stale index is never consulted): saves comparing the whole DrawState per triangle.
    size_t fastCmdIndex = SIZE_MAX;
    TexEntry *lastTex = nullptr; // set by textureFor()
    uint64_t fastGen = 0u, fastClutGen = 0u;
    uint32_t nextTexId = 1u;
    uint64_t useCounter = 0u;

    const uint8_t *vram = nullptr; // local memory (GSLocalMemory), for texture content hashes
    std::array<uint32_t, 2> clutCbp{};
    std::array<uint16_t, 512> clut{}; // mirror of GSLocalMemory::m_clut
    uint64_t clutGen = 0u;
    GSWords clutRect;
    // Palette textures of indexed textures kept as indexes (TexEntry::indexes), by CLUT content and lookup mode.
    std::unordered_map<PaletteKey, PaletteEntry, PaletteKeyHash> palettes;
    PaletteKey lastPaletteKey{};
    uint32_t lastPaletteId = 0u;
    bool lastPaletteValid = false;

    GSTransferCommand transfer{};
    bool hostTransferActive = false;
    const char *refreshCause = "";
    std::unordered_map<std::string, uint64_t> refreshByCause; // diagnostics
    std::unordered_map<std::string, uint64_t> writebackByCause;
    std::string syncCause;
    std::unordered_map<std::string, uint64_t> decodeByReason; // diagnostics
    int32_t syncExclude = -1; // surface a deferred-tile refresh must not write back
    char lastPresent[256] = "";

    Stats stats;

    void reset()
    {
        surfaces.clear();
        surfaceIndex.clear();
        cmds.clear();
        verts.clear();
        pendingFirst = kNoPending;
        lastDrawMergeable = false;
        transferDirty.reset();
        writerColor = writerDepth = -1;
        writerHasBox = writerDepthWrites = writerPagesValid = false;
        pageGen.fill(0u);
        genCounter = 1u;
        textures.clear();
        textureBytes = 0u;
        palettes.clear();
        lastPaletteValid = false;
        fastValid = false;
        lastTex = fastTex = nullptr;
        clutCbp.fill(0u);
        clut.fill(0u);
        ++clutGen;
        hostTransferActive = false;
        Command c;
        c.type = Command::Type::ResetAll;
        cmds.push_back(std::move(c));
    }

    void push(Command &&c)
    {
        cmds.push_back(std::move(c));
        lastDrawMergeable = false;
    }

    void bumpPages(const PageSet &pages)
    {
        if (pages.none())
            return;
        ++genCounter;
        for (uint32_t i = 0; i < kVramPages; ++i)
            if (pages.test(i))
                pageGen[i] = genCounter;
    }

    // `upload`: the rect holds only what an upload just wrote, so local memory has all of it.
    void refreshRect(GSLocalMemory &mem, int32_t id, uint32_t x, uint32_t y, uint32_t w, uint32_t h, bool upload = false)
    {
        const SurfaceInfo &s = surfaces[static_cast<size_t>(id)];
        x = std::min(x, s.width);
        y = std::min(y, s.height);
        w = std::min(w, s.width - x);
        h = std::min(h, s.height - y);
        if (w == 0u || h == 0u)
            return;
        Command c;
        c.type = s.depth ? Command::Type::RefreshDepth : Command::Type::RefreshColor;
        c.surface = id;
        c.x = x;
        c.y = y;
        c.w = w;
        c.h = h;
        if (syncHook && !upload)
        {
            PageSet pages;
            markRect(pages, s.psm, s.bp, s.bw, x, y, w, h);
            // Another view of these pages may hold what GL drew there (counted fallback).
            if (!dirtyOver(pages, id))
                pages.reset();
            else
                ++stats.nativeFallbackOther;
            if (g_options_stats)
                syncCause = std::string("refresh:") + refreshCause;
            syncHook(pages);
            syncCause.clear();
        }
        const uint64_t t0 = statNs();
        mem.ReadRectRaw(s.psm, s.bp, s.bw, x, y, w, h, c.pixels);
        if (s.depth)
        {
            for (uint32_t &v : c.pixels)
            {
                const float d = decodeDepth(s.psm, v);
                std::memcpy(&v, &d, sizeof(v));
            }
        }
        else
        {
            for (uint32_t &v : c.pixels)
                v = encodeColorTexel(s.psm, v);
        }
        if (trace())
            std::fprintf(stderr, "[gs:gpu:trace] refresh surface=%d %s bp=%u bw=%u psm=0x%x rect=(%u,%u %ux%u) cause=%s\n",
                         id, s.depth ? "depth" : "color", s.bp, s.bw, s.psm, x, y, w, h, refreshCause);
        stats.nsRefresh += statNs() - t0;
        surfaces[static_cast<size_t>(id)].refreshPx += static_cast<uint64_t>(w) * h;
        if (g_options_stats)
            refreshByCause[refreshCause] += static_cast<uint64_t>(w) * h;
        ++stats.refreshes;
        stats.refreshPixels += static_cast<uint64_t>(w) * h;
        push(std::move(c));
    }

    // Marks, in every surface except the excluded writers, the page tiles that overlap
    // `dirty` as stale. Local memory is always current (the CPU rasterizer runs every draw
    // immediately), so a stale tile can be re-read whenever it is next needed.
    void markStale(const PageSet &dirty, int32_t excludeA, int32_t excludeB)
    {
        if (dirty.none())
            return;
        for (int32_t id = 0; id < static_cast<int32_t>(surfaces.size()); ++id)
        {
            if (id == excludeA || id == excludeB)
                continue;
            SurfaceInfo &s = surfaces[static_cast<size_t>(id)];
            const PageDims dims = pageDims(s.psm);
            const uint32_t ppr = s.bw;
            const uint32_t rows = (s.height + dims.h - 1u) / dims.h;
            const uint32_t basePage = s.bp >> 5u;
            const bool unaligned = (s.bp & 31u) != 0u;
            for (uint32_t row = 0; row < rows; ++row)
                for (uint32_t col = 0; col < ppr; ++col)
                {
                    const uint32_t page = basePage + row * ppr + col;
                    if (dirty.test(page % kVramPages) || (unaligned && dirty.test((page + 1u) % kVramPages)))
                    {
                        if (s.gpuDirty.test(row * ppr + col))
                            ++stats.staleDirty; // GL content about to be replaced by local memory
                        {
                            s.stale.set(row * ppr + col);
                            s.staleMaybe = true;
                            ++tileGen;
                        }
                        if (!s.deferred.empty())
                            s.deferred.erase(row * ppr + col);
                    }
                }
        }
    }

    // Re-reads the stale tiles of surface `id` that intersect the inclusive pixel rect.
    void ensureFresh(GSLocalMemory &mem, int32_t id, int32_t x0, int32_t y0, int32_t x1, int32_t y1, const char *cause,
                     bool allowDeferred = false)
    {
        SurfaceInfo &s = surfaces[static_cast<size_t>(id)];
        if (!s.deferred.empty() && !allowDeferred)
        {
            std::vector<uint32_t> tiles;
            forTiles(id, x0, y0, x1, y1, [&](uint32_t t) { if (s.deferred.count(t)) tiles.push_back(t); });
            refreshCause = cause;
            for (uint32_t t : tiles)
                resolveDeferred(mem, id, t);
        }
        if (!s.staleMaybe)
            return;
        const PageDims dims = pageDims(s.psm);
        const int32_t maxX = static_cast<int32_t>(s.width) - 1;
        const int32_t maxY = static_cast<int32_t>(s.height) - 1;
        x0 = std::clamp(x0, 0, maxX);
        x1 = std::clamp(x1, 0, maxX);
        y0 = std::clamp(y0, 0, maxY);
        y1 = std::clamp(y1, 0, maxY);
        if (x0 > x1 || y0 > y1)
            return;
        const uint32_t ppr = s.bw;
        const uint32_t c0 = static_cast<uint32_t>(x0) / 64u;
        const uint32_t c1 = static_cast<uint32_t>(x1) / 64u;
        const uint32_t r0 = static_cast<uint32_t>(y0) / dims.h;
        const uint32_t r1 = static_cast<uint32_t>(y1) / dims.h;
        const bool cacheable = s.deferred.empty();
        if (cacheable && s.freshGen == tileGen && c0 >= s.freshBox[0] && r0 >= s.freshBox[1] && c1 <= s.freshBox[2] &&
            r1 <= s.freshBox[3])
            return;
        // After the cached box: scanning the 1024 tile bits per primitive was 4% of the GS thread in battle.
        if (s.stale.none())
        {
            s.staleMaybe = false;
            return;
        }
        const uint64_t genBefore = tileGen;
        refreshCause = cause;
        for (uint32_t row = r0; row <= r1; ++row)
        {
            uint32_t col = c0;
            while (col <= c1)
            {
                if (!s.stale.test(row * ppr + col))
                {
                    ++col;
                    continue;
                }
                const uint32_t runStart = col;
                while (col <= c1 && s.stale.test(row * ppr + col))
                {
                    s.stale.reset(row * ppr + col);
                    ++col;
                }
                refreshRect(mem, id, runStart * 64u, row * dims.h, (col - runStart) * 64u, dims.h);
            }
        }
        if (cacheable && tileGen == genBefore && s.deferred.empty())
        {
            // `s` may have moved if a refresh created a surface: look it up again.
            SurfaceInfo &si = surfaces[static_cast<size_t>(id)];
            si.freshBox[0] = c0;
            si.freshBox[1] = r0;
            si.freshBox[2] = c1;
            si.freshBox[3] = r1;
            si.freshGen = genBefore;
        }
    }

    // Tile bits of surface `id` covering the inclusive pixel rect, clipped to the surface.
    template <typename Fn>
    void forTiles(int32_t id, int32_t x0, int32_t y0, int32_t x1, int32_t y1, Fn &&fn)
    {
        const SurfaceInfo &s = surfaces[static_cast<size_t>(id)];
        x0 = std::max(x0, 0);
        y0 = std::max(y0, 0);
        x1 = std::min(x1, static_cast<int32_t>(s.width) - 1);
        y1 = std::min(y1, static_cast<int32_t>(s.height) - 1);
        if (x0 > x1 || y0 > y1)
            return;
        const uint32_t th = pageDims(s.psm).h;
        for (uint32_t row = static_cast<uint32_t>(y0) / th; row <= static_cast<uint32_t>(y1) / th; ++row)
            for (uint32_t col = static_cast<uint32_t>(x0) / 64u; col <= static_cast<uint32_t>(x1) / 64u; ++col)
                if (row * s.bw + col < kMaxTiles)
                    fn(row * s.bw + col);
    }

    void markGpuDirty(int32_t id, int32_t x0, int32_t y0, int32_t x1, int32_t y1)
    {
        SurfaceInfo &s = surfaces[static_cast<size_t>(id)];
        s.pending = true;
        x0 = std::max(x0, 0);
        y0 = std::max(y0, 0);
        x1 = std::min(x1, static_cast<int32_t>(s.width) - 1);
        y1 = std::min(y1, static_cast<int32_t>(s.height) - 1);
        if (x0 > x1 || y0 > y1)
            return;
        const uint32_t th = pageDims(s.psm).h;
        const uint32_t box[4] = {static_cast<uint32_t>(x0) / 64u, static_cast<uint32_t>(y0) / th,
                                 static_cast<uint32_t>(x1) / 64u, static_cast<uint32_t>(y1) / th};
        if (s.dirtyGen == tileGen && box[0] >= s.dirtyBox[0] && box[1] >= s.dirtyBox[1] && box[2] <= s.dirtyBox[2] &&
            box[3] <= s.dirtyBox[3])
            return;
        forTiles(id, x0, y0, x1, y1, [&](uint32_t t) { s.gpuDirty.set(t); });
        std::memcpy(s.dirtyBox, box, sizeof(box));
        s.dirtyGen = tileGen;
    }

    bool anyTile(const std::bitset<kMaxTiles> &bits, int32_t id, int32_t x0, int32_t y0, int32_t x1, int32_t y1)
    {
        bool any = false;
        forTiles(id, x0, y0, x1, y1, [&](uint32_t t) { any = any || bits.test(t); });
        return any;
    }

    // Calls fn(tile, row, col) for every gpuDirty tile of `id` that touches one of `pages`.
    template <typename Fn>
    void forDirtyTilesOver(int32_t id, const PageSet &pages, Fn &&fn)
    {
        const SurfaceInfo &s = surfaces[static_cast<size_t>(id)];
        if (s.gpuDirty.none())
            return;
        const PageDims dims = pageDims(s.psm);
        const uint32_t rows = (s.height + dims.h - 1u) / dims.h;
        const uint32_t basePage = s.bp >> 5u;
        const bool unaligned = (s.bp & 31u) != 0u;
        for (uint32_t row = 0; row < rows; ++row)
            for (uint32_t col = 0; col < s.bw; ++col)
            {
                const uint32_t t = row * s.bw + col;
                if (t >= kMaxTiles || !s.gpuDirty.test(t))
                    continue;
                const uint32_t page = basePage + row * s.bw + col;
                if (pages.test(page % kVramPages) || (unaligned && pages.test((page + 1u) % kVramPages)))
                    fn(t, row, col);
            }
    }

    static uint64_t fullBlockMask(const SurfaceInfo &s)
    {
        const uint32_t n = 8u * (pageDims(s.psm).h / 8u);
        return n >= 64u ? ~0ull : ((1ull << n) - 1ull);
    }

    // Refreshes the blocks of a deferred tile that no sprite overwrote.
    void resolveDeferred(GSLocalMemory &mem, int32_t id, uint32_t t)
    {
        SurfaceInfo &s = surfaces[static_cast<size_t>(id)];
        const auto it = s.deferred.find(t);
        if (it == s.deferred.end())
            return;
        const uint64_t covered = it->second;
        s.deferred.erase(it);
        const uint32_t th = pageDims(s.psm).h;
        const uint32_t tx0 = (t % s.bw) * 64u, ty0 = (t / s.bw) * th;
        const int32_t savedExclude = syncExclude;
        syncExclude = id; // its covered blocks are newer in GL than in local memory
        for (uint32_t by = 0; by < th / 8u; ++by)
        {
            uint32_t bx = 0;
            while (bx < 8u)
            {
                if (covered & (1ull << (by * 8u + bx)))
                {
                    ++bx;
                    continue;
                }
                const uint32_t start = bx;
                while (bx < 8u && !(covered & (1ull << (by * 8u + bx))))
                    ++bx;
                refreshRect(mem, id, tx0 + start * 8u, ty0 + by * 8u, (bx - start) * 8u, 8u);
            }
        }
        syncExclude = savedExclude;
        ++stats.deferredResolved;
    }

    // An unconditional sprite writes every pixel of the rect on surface `id`. Stale tiles it
    // touches record the 8x8 blocks it covers instead of being refreshed; a tile covered
    // completely needs no refresh at all, and other surfaces' GL-only data in its page is
    // dead. Returns false when the rect is not block aligned (then nothing is deferred).
    bool deferOverwrite(int32_t id, int32_t x0, int32_t y0, int32_t x1, int32_t y1)
    {
        SurfaceInfo &s = surfaces[static_cast<size_t>(id)];
        if ((s.bp & 31u) != 0u || pageDims(s.psm).w != 64u || x0 > x1 || y0 > y1 || x0 < 0 || y0 < 0 ||
            (x0 & 7) != 0 || ((x1 + 1) & 7) != 0 || (y0 & 7) != 0 || ((y1 + 1) & 7) != 0)
            return false;
        const uint32_t th = pageDims(s.psm).h;
        const uint64_t full = fullBlockMask(s);
        forTiles(id, x0, y0, x1, y1, [&](uint32_t t)
                 {
                     const bool wasDeferred = s.deferred.count(t) != 0u;
                     if (!s.stale.test(t) && !wasDeferred)
                         return; // fresh: drawing over it needs nothing
                     const int32_t tx0 = static_cast<int32_t>((t % s.bw) * 64u);
                     const int32_t ty0 = static_cast<int32_t>((t / s.bw) * th);
                     const int32_t ix0 = std::max(x0, tx0) - tx0, ix1 = std::min(x1, tx0 + 63) - tx0;
                     const int32_t iy0 = std::max(y0, ty0) - ty0, iy1 = std::min(y1, ty0 + static_cast<int32_t>(th) - 1) - ty0;
                     uint64_t mask = 0u;
                     for (int32_t by = iy0 / 8; by <= iy1 / 8; ++by)
                         for (int32_t bx = ix0 / 8; bx <= ix1 / 8; ++bx)
                             mask |= 1ull << (by * 8 + bx);
                     uint64_t &m = s.deferred[t];
                     m |= mask;
                     s.stale.reset(t);
                     if (m == full)
                     {
                         s.deferred.erase(t);
                         PageSet page;
                         page.set(((s.bp >> 5u) + t) % kVramPages);
                         discardDirty(page, id);
                         ++stats.skippedRefreshTiles;
                     }
                 });
        return true;
    }

    // Pages entirely inside an inclusive pixel rect of a buffer (page-aligned bases only;
    // 32- and 16-bit layouts, whose pages are 64 pixels wide).
    static PageSet fullPages(uint8_t psm, uint32_t bp, uint32_t bw, int32_t x0, int32_t y0, int32_t x1, int32_t y1)
    {
        PageSet pages;
        const PageDims dims = pageDims(psm);
        if ((bp & 31u) != 0u || dims.w != 64u || x0 > x1 || y0 > y1 || x0 < 0 || y0 < 0)
            return pages;
        bw = std::max<uint32_t>(bw, 1u);
        const uint32_t c0 = (static_cast<uint32_t>(x0) + 63u) / 64u;
        const uint32_t c1 = std::min((static_cast<uint32_t>(x1) + 1u) / 64u, bw); // exclusive
        const uint32_t r0 = (static_cast<uint32_t>(y0) + dims.h - 1u) / dims.h;
        const uint32_t r1 = (static_cast<uint32_t>(y1) + 1u) / dims.h; // exclusive
        for (uint32_t r = r0; r < r1; ++r)
            for (uint32_t c = c0; c < c1; ++c)
                pages.set(((bp >> 5u) + r * bw + c) % kVramPages);
        return pages;
    }

    // `pages` are about to be overwritten completely: GL-only content there is dead, so drop
    // it instead of writing it back, and let those tiles re-read local memory if used again.
    uint64_t discardDirty(const PageSet &pages, int32_t keep)
    {
        uint64_t dropped = 0u;
        if (pages.none())
            return 0u;
        for (int32_t id = 0; id < static_cast<int32_t>(surfaces.size()); ++id)
        {
            SurfaceInfo &si = surfaces[static_cast<size_t>(id)];
            if (id == keep || (si.bp & 31u) != 0u || si.gpuDirty.none())
                continue;
            const uint32_t tiles = std::min<uint32_t>(kMaxTiles, si.bw * ((si.height + pageDims(si.psm).h - 1u) / pageDims(si.psm).h));
            for (uint32_t t = 0; t < tiles; ++t)
                if (si.gpuDirty.test(t) && pages.test(((si.bp >> 5u) + t) % kVramPages))
                {
                    si.gpuDirty.reset(t);
                    {
                        si.stale.set(t);
                        si.staleMaybe = true;
                        ++tileGen;
                    }
                    si.deferred.erase(t);
                    ++dropped;
                }
        }
        stats.discardedTiles += dropped;
        return dropped;
    }

    bool dirtyOver(const PageSet &pages, int32_t exclude)
    {
        for (int32_t id = 0; id < static_cast<int32_t>(surfaces.size()); ++id)
        {
            if (id == exclude)
                continue;
            bool any = false;
            forDirtyTilesOver(id, pages, [&](uint32_t, uint32_t, uint32_t) { any = true; });
            if (any)
                return true;
        }
        return false;
    }

    void markTransfer(uint8_t psm, uint32_t bp, uint32_t bw, uint32_t x, uint32_t y, uint32_t w, uint32_t h)
    {
        PageSet pages;
        markRect(pages, psm, bp, bw, x, y, w, h);
        transferDirty |= pages;
        if (w != 0u && h != 0u)
            transferRects.push_back({psm, bp, std::max<uint32_t>(bw, 1u), x, y, w, h});
        bumpPages(pages);
        for (uint32_t i = 0; i < kVramPages; ++i)
            if (pages.test(i))
                pageGenSource[i] = 1;
    }

    void flushTransfers(GSLocalMemory &mem)
    {
        (void)mem;
        if (hostTransferActive)
        {
            // An image transfer may still be streaming data in: everything written so far
            // must count as newer than any texture decoded before this point.
            markTransfer(transfer.bitbltbuf.dpsm, transfer.bitbltbuf.dbp, transfer.bitbltbuf.dbw,
                         transfer.trxpos.dsax, transfer.trxpos.dsay, transfer.trxreg.rrw, transfer.trxreg.rrh);
            if (mem.GetTransferSnapshot().direction != 0u)
                hostTransferActive = false; // completed
        }
        if (transferDirty.none())
            return;
        applyTransfersNative(mem);
        transferDirty.reset();
        transferRects.clear();
    }

    // Formats whose pixels sit at the same place in memory: a rectangle of one is the same rectangle of the other.
    static int layoutClass(uint8_t psm)
    {
        switch (psm)
        {
        case GS_PSM_CT32: case GS_PSM_CT24: return 0;
        case GS_PSM_CT16: return 1;
        case GS_PSM_CT16S: return 2;
        case GS_PSM_Z32: case GS_PSM_Z24: return 3;
        case GS_PSM_Z16: return 4;
        case GS_PSM_Z16S: return 5;
        default: return 6 + psm;
        }
    }

    // Where a buffer starting at block `bp` (width bw, format psm) lies inside surface `s`: true with the pixel offset
    // when both share layout and width and `bp` is a whole number of pages into the surface.
    static bool offsetInSurface(const SurfaceInfo &s, uint8_t psm, uint32_t bp, uint32_t bw, uint32_t &ox, uint32_t &oy)
    {
        if (layoutClass(psm) != layoutClass(s.psm) || std::max<uint32_t>(bw, 1u) != s.bw || bp < s.bp || ((bp - s.bp) & 31u) != 0u)
            return false;
        const PageDims dims = pageDims(s.psm);
        const uint32_t page = (bp - s.bp) >> 5u;
        ox = (page % s.bw) * dims.w;
        oy = (page / s.bw) * dims.h;
        return oy < s.height;
    }

    // Uploads since the last call reach every render target over them: as the exact rectangle where the target shares
    // the upload's layout, otherwise by re-reading whole tiles (counted: those tiles lose what GL drew there).
    void applyTransfersNative(GSLocalMemory &mem)
    {
        for (int32_t id = 0; id < static_cast<int32_t>(surfaces.size()); ++id)
        {
            SurfaceInfo &s = surfaces[static_cast<size_t>(id)];
            const PageSet &surfacePages = s.pages;
            if ((surfacePages & transferDirty).none())
                continue;
            PageSet alias, lazy;
            for (const TransferRect &t : transferRects)
            {
                PageSet pages;
                markRectExact(pages, t.psm, t.bp, t.bw, t.x, t.y, t.w, t.h);
                pages &= surfacePages;
                if (pages.none())
                    continue;
                // Tiles GL never drew over hold nothing local memory lacks: they just re-read memory when next used,
                // one refresh per tile run however many uploads hit them (many small uploads would otherwise each
                // cost a GL texture update).
                if (!dirtyTileIn(id, pages))
                {
                    lazy |= pages;
                    continue;
                }
                uint32_t ox = 0u, oy = 0u;
                if (offsetInSurface(s, t.psm, t.bp, t.bw, ox, oy))
                {
                    refreshRect(mem, id, ox + t.x, oy + t.y, t.w, t.h, true);
                    ++stats.nativeRectRefreshes;
                }
                else if (refreshBlocks(mem, id, t))
                    ++stats.nativeRectRefreshes;
                else
                    alias |= pages;
            }
            if (alias.any())
            {
                ++stats.nativeAliasTransfers;
                markStaleOne(id, alias);
            }
            if (lazy.any())
            {
                ++stats.nativeLazyTransfers;
                markStaleOne(id, lazy);
            }
        }
    }

    // True when surface `id` has a GL-drawn tile on any of `pages`.
    bool dirtyTileIn(int32_t id, const PageSet &pages)
    {
        bool any = false;
        forDirtyTilesOver(id, pages, [&](uint32_t, uint32_t, uint32_t) { any = true; });
        return any;
    }

    // An upload in the surface's layout at a base that is not a page of it (an unaligned base, or one that wraps around
    // the end of memory): every whole block it writes is refreshed at the block's place in the surface. False when the
    // upload does not cover whole blocks.
    static bool blockExact(const SurfaceInfo &s, const TransferRect &t)
    {
        if (layoutClass(t.psm) != layoutClass(s.psm) || (s.bp & 31u) != 0u)
            return false;
        const PageDims dims = pageDims(s.psm);
        const uint32_t bw = dims.w / 8u, bh = dims.h / 4u; // block size: a page is 8x4 blocks
        return t.x % bw == 0u && t.y % bh == 0u && t.w % bw == 0u && t.h % bh == 0u && t.w * t.h <= 1024u * 1024u;
    }

    // Pages an upload writes where some surface holds GL-only tiles it cannot take the upload into exactly (another
    // layout): those tiles must reach local memory first, or the part of them the upload leaves would be lost.
    PageSet inexactUploadPages(const TransferRect &t)
    {
        PageSet pages, out;
        markRectExact(pages, t.psm, t.bp, t.bw, t.x, t.y, t.w, t.h);
        for (int32_t id = 0; id < static_cast<int32_t>(surfaces.size()); ++id)
        {
            const SurfaceInfo &s = surfaces[static_cast<size_t>(id)];
            uint32_t ox = 0u, oy = 0u;
            if (s.gpuDirty.none() || offsetInSurface(s, t.psm, t.bp, t.bw, ox, oy) || blockExact(s, t))
                continue;
            forDirtyTilesOver(id, pages, [&](uint32_t tile, uint32_t, uint32_t) { out.set(((s.bp >> 5u) + tile) % kVramPages); });
        }
        return out;
    }

    bool refreshBlocks(GSLocalMemory &mem, int32_t id, const TransferRect &t)
    {
        const SurfaceInfo &s = surfaces[static_cast<size_t>(id)];
        if (!blockExact(s, t))
            return false;
        const PageDims dims = pageDims(s.psm);
        const uint32_t bw = dims.w / 8u, bh = dims.h / 4u;
        // Where each block of a page sits, in blocks.
        std::array<uint8_t, 32> where{};
        for (uint32_t by = 0; by < 4u; ++by)
            for (uint32_t bx = 0; bx < 8u; ++bx)
                where[GSMem::BlockIndex(s.psm, 0u, dims.w / 64u ? dims.w / 64u : 1u, bx * bw, by * bh) & 31u] =
                    static_cast<uint8_t>(by * 8u + bx);
        const uint32_t surfacePages = s.bw * ((s.height + dims.h - 1u) / dims.h);
        for (uint32_t y = t.y; y < t.y + t.h; y += bh)
            for (uint32_t x = t.x; x < t.x + t.w; x += bw)
            {
                const uint32_t block = GSMem::BlockIndex(t.psm, t.bp, t.bw, x, y);
                const uint32_t page = ((block >> 5u) + GSGpuBackend::kVramPages - (s.bp >> 5u)) % GSGpuBackend::kVramPages;
                if (page >= surfacePages)
                    continue;
                const uint32_t b = where[block & 31u];
                refreshRect(mem, id, (page % s.bw) * dims.w + (b % 8u) * bw, (page / s.bw) * dims.h + (b / 8u) * bh, bw, bh, true);
            }
        return true;
    }

    // markStale() for one surface.
    void markStaleOne(int32_t id, const PageSet &dirty)
    {
        SurfaceInfo &s = surfaces[static_cast<size_t>(id)];
        const PageDims dims = pageDims(s.psm);
        const uint32_t rows = (s.height + dims.h - 1u) / dims.h;
        const uint32_t basePage = s.bp >> 5u;
        const bool unaligned = (s.bp & 31u) != 0u;
        for (uint32_t row = 0; row < rows; ++row)
            for (uint32_t col = 0; col < s.bw; ++col)
            {
                const uint32_t page = basePage + row * s.bw + col;
                const uint32_t t = row * s.bw + col;
                if (t < kMaxTiles && (dirty.test(page % kVramPages) || (unaligned && dirty.test((page + 1u) % kVramPages))))
                {
                    s.stale.set(t);
                    s.gpuDirty.reset(t);
                    s.staleMaybe = true;
                    ++tileGen;
                    s.deferred.erase(t);
                }
            }
    }

    // True when GL drew pixels into `pages` that local memory does not have (native model).
    bool glOwns(const PageSet &pages, int32_t exclude = -1) { return dirtyOver(pages, exclude); }

    const PageSet &currentWriterPages()
    {
        if (!writerPagesValid)
        {
            writerPages.reset();
            if (writerHasBox)
            {
                const uint32_t x = static_cast<uint32_t>(box[0]);
                const uint32_t y = static_cast<uint32_t>(box[1]);
                const uint32_t w = static_cast<uint32_t>(box[2] - box[0] + 1);
                const uint32_t h = static_cast<uint32_t>(box[3] - box[1] + 1);
                const SurfaceInfo &c = surfaces[static_cast<size_t>(writerColor)];
                markRect(writerPages, c.psm, c.bp, c.bw, x, y, w, h);
                if (writerDepth >= 0 && writerDepthWrites)
                {
                    const SurfaceInfo &d = surfaces[static_cast<size_t>(writerDepth)];
                    markRect(writerPages, d.psm, d.bp, d.bw, x, y, w, h);
                }
            }
            writerPagesValid = true;
        }
        return writerPages;
    }

    // The writer's draws are now in local memory too: invalidate textures over that region
    // and bring every aliasing surface up to date.
    void flushWriter(GSLocalMemory &mem)
    {
        if (!writerHasBox)
            return;
        const PageSet pages = currentWriterPages();
        bumpPages(pages);
        for (uint32_t i = 0; i < kVramPages; ++i)
            if (pages.test(i))
                pageGenSource[i] = 2;
        // Other views of these pages (another format or width) re-read them when next used; the refresh writes the
        // writer's GL tiles back first (in the native model a counted fallback, see refreshRect()).
        markStale(pages, writerColor, writerDepth);
        writerHasBox = false;
        writerDepthWrites = false;
        writerPagesValid = false;
    }

    int32_t surfaceFor(GSLocalMemory &mem, bool depth, uint32_t bp, uint32_t bw, uint8_t psm)
    {
        bw = std::max<uint32_t>(bw, 1u);
        const uint64_t key = surfaceKey(depth, bp, bw, psm);
        const auto it = surfaceIndex.find(key);
        if (it != surfaceIndex.end())
            return it->second;
        const int32_t id = static_cast<int32_t>(surfaces.size());
        SurfaceInfo info;
        info.depth = depth;
        info.bp = bp;
        info.bw = bw;
        info.psm = psm;
        info.width = bw * 64u;
        info.height = kSurfaceHeight;
        markRect(info.pages, psm, bp, bw, 0u, 0u, info.width, info.height);
        surfaces.push_back(info);
        surfaceIndex.emplace(key, id);
        ++stats.surfaces;
        Command c;
        c.type = Command::Type::CreateSurface;
        c.surface = id;
        c.depth = depth;
        c.w = info.width;
        c.h = info.height;
        push(std::move(c));
        // Everything starts stale; ensureFresh() reads what is actually used.
        SurfaceInfo &created = surfaces.back();
        const uint32_t tiles = created.bw * ((created.height + pageDims(psm).h - 1u) / pageDims(psm).h);
        for (uint32_t t = 0; t < tiles && t < kMaxTiles; ++t)
            {
                created.stale.set(t);
                created.staleMaybe = true;
                ++tileGen;
            }
        (void)mem;
        return id;
    }

    void switchWriter(GSLocalMemory &mem, int32_t color, int32_t depth)
    {
        if (color == writerColor && depth == writerDepth)
            return;
        flushWriter(mem);
        writerColor = color;
        writerDepth = depth;
    }

    // A texture whose texels GL drew (some tile of the rect is GL-only) is sampled straight from the colour surface it
    // lies in, at its offset there, when the formats match texel for texel: render-to-texture never goes through local
    // memory. Returns the surface, or -1 to decode from local memory.
    int32_t renderTargetTexture(GSLocalMemory &mem, const GSDrawState &st, uint32_t needW, uint32_t needH, uint32_t &offX,
                                uint32_t &offY)
    {
        offX = offY = 0u;
        if (!syncHook || needW == 0u || needH == 0u)
            return -1;
        const GSTex0Reg &tex = st.context.tex0;
        const bool sampleable = tex.psm == GS_PSM_CT32 || tex.psm == GS_PSM_CT16 || tex.psm == GS_PSM_CT16S;
        if (!sampleable)
            return -1;
        for (int32_t id = 0; id < static_cast<int32_t>(surfaces.size()); ++id)
        {
            const SurfaceInfo &s = surfaces[static_cast<size_t>(id)];
            uint32_t ox = 0u, oy = 0u;
            if (s.depth || s.psm != tex.psm || !offsetInSurface(s, tex.psm, tex.tbp0, tex.tbw, ox, oy))
                continue;
            if (ox + needW > s.width || oy + needH > s.height)
                continue;
            const int32_t x0 = static_cast<int32_t>(ox), y0 = static_cast<int32_t>(oy);
            const int32_t x1 = x0 + static_cast<int32_t>(needW) - 1, y1 = y0 + static_cast<int32_t>(needH) - 1;
            if (!anyTile(s.gpuDirty, id, x0, y0, x1, y1) && !(ox == 0u && oy == 0u && tex.psm == GS_PSM_CT32))
                continue; // nothing drawn there: local memory has it
            if (id == writerColor || id == writerDepth)
                return -1; // sampling what is being drawn (GL feedback loop): decode instead
            // Another surface drawing over these pages right now: flushWriter() marks this one stale there, so the
            // refresh below picks those draws up.
            PageSet pages;
            markRect(pages, tex.psm, tex.tbp0, std::max<uint32_t>(tex.tbw, 1u), 0u, 0u, needW, needH);
            if (writerHasBox && (currentWriterPages() & pages).any())
                flushWriter(mem);
            ensureFresh(mem, id, x0, y0, x1, y1, "rt-texture");
            if (ox != 0u || oy != 0u)
                ++stats.nativeOffsetTextures;
            ++stats.rtTextures;
            offX = ox;
            offY = oy;
            return id;
        }
        return -1;
    }

    // Highest mipmap level a draw uses (0 = level 0 only). TEX1: LCM 0, MXL 2..4, MMIN 6..8 (2..5 = mipmaps),
    // L 19..20, K 32..43. Only with GL filtering (linear), which the levels are sampled with.
    static uint32_t mipLevels(const GSDrawState &st)
    {
        const uint32_t mmin = static_cast<uint32_t>(st.context.tex1 >> 6u) & 7u;
        if (!st.linearFilter || st.prim.fst || mmin < 2u || mmin > 5u || (g_mipmaps == 0))
            return 0u;
        return std::min<uint32_t>(static_cast<uint32_t>(st.context.tex1 >> 2u) & 7u, 6u);
    }
    static GSDrawState levelState(const GSDrawState &st, uint32_t level)
    {
        GSDrawState s = st;
        const uint64_t reg = level <= 3u ? st.context.miptbp1 : st.context.miptbp2;
        const uint32_t shift = ((level - 1u) % 3u) * 20u;
        s.context.tex0.tbp0 = static_cast<decltype(s.context.tex0.tbp0)>((reg >> shift) & 0x3FFFu);
        s.context.tex0.tbw = static_cast<decltype(s.context.tex0.tbw)>((reg >> (shift + 14u)) & 0x3Fu);
        s.textureWidth = static_cast<uint16_t>(std::max<uint32_t>(st.textureWidth >> level, 1u));
        s.textureHeight = static_cast<uint16_t>(std::max<uint32_t>(st.textureHeight >> level, 1u));
        return s;
    }

    // Indexed textures without mipmaps are kept as indexes: one decode and upload serves every palette.
    static bool usesPaletteLookup(const GSDrawState &st, uint32_t mips)
    {
        return mips == 0u && isIndexedPsm(st.context.tex0.psm) && paletteLookupEnabled();
    }

    // The texture of a draw; clutId is its palette texture when it holds indexes, else 0.
    uint32_t textureFor(GSLocalMemory &mem, const GSDrawState &st, uint32_t needW, uint32_t needH, uint32_t &clutId)
    {
        const uint32_t id = textureForEntry(mem, st, needW, needH);
        clutId = lastTex && lastTex->indexes ? paletteFor(mem, st) : 0u;
        return id;
    }

    uint32_t paletteFor(GSLocalMemory &mem, const GSDrawState &st)
    {
        const GSTex0Reg &tex = st.context.tex0;
        PaletteKey key;
        key.clutGen = clutGen;
        key.mode = static_cast<uint64_t>(tex.cpsm & 0x3Fu) | (static_cast<uint64_t>(tex.csm & 1u) << 6u) |
                   (static_cast<uint64_t>(tex.csa & 0x1Fu) << 7u) |
                   (static_cast<uint64_t>(tex.psm == GS_PSM_T8 || tex.psm == GS_PSM_T8H ? 1u : 0u) << 12u);
        if (tex.cpsm != GS_PSM_CT32)
            key.mode |= (static_cast<uint64_t>(st.texa.ta0) << 16u) | (static_cast<uint64_t>(st.texa.ta1) << 24u) |
                        (static_cast<uint64_t>(st.texa.aem ? 1u : 0u) << 32u);
        if (lastPaletteValid && key == lastPaletteKey)
            return lastPaletteId;
        auto it = palettes.find(key);
        if (it == palettes.end())
        {
            if (palettes.size() >= kMaxPalettes)
            {
                // The least recently used half (draws recorded so far replay before their deletion).
                std::vector<std::pair<uint64_t, PaletteKey>> order;
                order.reserve(palettes.size());
                for (const auto &[k, e] : palettes)
                    order.emplace_back(e.lastUse, k);
                std::sort(order.begin(), order.end(), [](const auto &l, const auto &r) { return l.first < r.first; });
                for (size_t i = 0; i < order.size() / 2u; ++i)
                {
                    const auto victim = palettes.find(order[i].second);
                    deleteGlTexture(victim->second.id);
                    palettes.erase(victim);
                }
                fastValid = false;
                lastPaletteValid = false;
            }
            PaletteEntry e;
            e.id = nextTexId++;
            if (nextTexId == 0u)
                nextTexId = 1u;
            Command c;
            c.type = Command::Type::UploadTexture;
            c.id = e.id;
            c.w = c.fullW = 256u;
            c.h = c.fullH = 1u;
            c.pixels.resize(256u);
            mem.BuildPalette(st, c.pixels.data());
            push(std::move(c));
            ++stats.paletteUploads;
            it = palettes.emplace(key, e).first;
            stats.palettesCached = palettes.size();
        }
        it->second.lastUse = ++useCounter;
        lastPaletteKey = key;
        lastPaletteId = it->second.id;
        lastPaletteValid = true;
        return it->second.id;
    }

    uint32_t textureForEntry(GSLocalMemory &mem, const GSDrawState &st, uint32_t needW, uint32_t needH)
    {
        const uint32_t mips = mipLevels(st);
        // Up to 512x512 the whole texture at once: a mesh walking over a partly decoded one decoded it again
        // ("grow") several times, and each decode is also a GL upload.
        if (mips != 0u || st.textureWidth * st.textureHeight <= 512u * 512u)
        {
            needW = st.textureWidth;
            needH = st.textureHeight;
        }
        const GSTex0Reg &tex = st.context.tex0;
        const bool lookup = usesPaletteLookup(st, mips);
        const bool indexed = isIndexedPsm(tex.psm) && !lookup; // the CLUT is part of the decoded colours
        const bool texaMatters = lookup ? false
                                 : indexed ? (tex.cpsm != GS_PSM_CT32)
                                           : (tex.psm != GS_PSM_CT32 && tex.psm != GS_PSM_Z32);
        TexKey key;
        key.a = static_cast<uint64_t>(tex.tbp0 & 0x3FFFu) |
                (static_cast<uint64_t>(tex.tbw & 0x3Fu) << 14u) |
                (static_cast<uint64_t>(tex.psm & 0x3Fu) << 20u) |
                (static_cast<uint64_t>(st.textureWidth & 0x7FFu) << 26u) |
                (static_cast<uint64_t>(st.textureHeight & 0x7FFu) << 37u);
        if (indexed)
            key.a |= (static_cast<uint64_t>(tex.cpsm & 0x3Fu) << 48u) |
                     (static_cast<uint64_t>(tex.csm & 1u) << 54u) |
                     (static_cast<uint64_t>(tex.csa & 0x1Fu) << 55u);
        if (texaMatters)
            key.b = static_cast<uint64_t>(st.texa.ta0) | (static_cast<uint64_t>(st.texa.ta1) << 8u) |
                    (static_cast<uint64_t>(st.texa.aem ? 1u : 0u) << 16u);
        if (indexed)
            key.b |= clutGen << 17u;
        if (lookup)
            key.b = 1ull << 63u;
        if (mips != 0u)
        {
            key.m1 = st.context.miptbp1;
            key.m2 = (st.context.miptbp2 << 3u) | mips;
        }

        auto it = textures.find(key);
        if (it == textures.end())
        {
            if (textures.size() >= kMaxTextures || textureBytes > kTextureBudgetBytes)
                evictTextures();
            TexEntry entry;
            entry.id = nextTexId++;
            if (nextTexId == 0u)
                nextTexId = 1u;
            entry.indexes = lookup;
            markRect(entry.pages, tex.psm, tex.tbp0, tex.tbw, 0u, 0u, st.textureWidth, st.textureHeight);
            for (uint32_t l = 1u; l <= mips; ++l)
            {
                const GSDrawState ls = levelState(st, l);
                markRect(entry.pages, tex.psm, ls.context.tex0.tbp0, ls.context.tex0.tbw, 0u, 0u, ls.textureWidth, ls.textureHeight);
            }
            it = textures.emplace(key, entry).first;
            lastTex = &it->second;
            noteDecode(st, "miss");
            decode(mem, st, it->second, needW, needH);
            return it->second.id;
        }

        TexEntry &entry = it->second;
        lastTex = &entry;
        entry.lastUse = ++useCounter;
        // Sampling what the current writer is drawing (render-to-texture feedback): its draws
        // must reach local memory first.
        if (writerHasBox && (currentWriterPages() & entry.pages).any())
            flushWriter(mem);
        if (entry.checkedAt != genCounter)
        {
            uint64_t newest = 0u;
            for (uint32_t i = 0; i < kVramPages; ++i)
                if (entry.pages.test(i))
                    newest = std::max(newest, pageGen[i]);
            entry.checkedAt = genCounter;
            if (newest > entry.decodedAt)
            {
                // Games re-upload textures every frame: unchanged bytes need no new decode.
                if (syncHook)
                    syncForRead(entry.pages, stats.nativeFallbackTexture);
                const uint64_t hash = entry.hashValid ? hashPages(vram, entry.pages) : 0u;
                if (entry.hashValid && hash == entry.contentHash)
                {
                    entry.decodedAt = genCounter;
                    ++stats.texHashHits;
                }
                else if (entry.hashValid && swapToVariant(entry, hash, needW, needH))
                {
                    entry.decodedAt = genCounter;
                    entry.lastUse = ++useCounter;
                    ++stats.texVariantHits;
                    if (&entry == fastTex)
                        fastValid = false; // the fast path's DrawState holds the old texture id
                }
                else
                {
                    noteDecode(st, staleReason(entry));
                    const uint32_t w = std::max(needW, entry.decodedW), h = std::max(needH, entry.decodedH);
                    if (entry.hashValid)
                        keepAsVariant(entry);
                    decode(mem, st, entry, w, h);
                    return entry.id;
                }
            }
        }
        if (needW > entry.decodedW || needH > entry.decodedH)
        {
            noteDecode(st, "grow");
            // At least double the side that grows, or a mesh walking over the texture decodes it again and again.
            decode(mem, st, entry, needW > entry.decodedW ? std::max(needW, entry.decodedW * 2u) : entry.decodedW,
                   needH > entry.decodedH ? std::max(needH, entry.decodedH * 2u) : entry.decodedH);
            return entry.id;
        }
        ++stats.texHits;
        return entry.id;
    }

    // Before local memory over `pages` is read: the old model always writes GL tiles back; the native one only when GL
    // drew there (a counted fallback: this game's textures never need it).
    void syncForRead(const PageSet &pages, uint64_t &fallbackCounter)
    {
        if (glOwns(pages))
        {
            ++fallbackCounter;
            syncHook(pages);
        }
    }

    // Diagnostics: which page-generation source made a texture stale.
    std::array<uint8_t, kVramPages> pageGenSource{}; // 0 none, 1 transfer, 2 draw
    const char *staleReason(const TexEntry &entry) const
    {
        bool transfer = false, draw = false;
        for (uint32_t i = 0; i < kVramPages; ++i)
            if (entry.pages.test(i) && pageGen[i] > entry.decodedAt)
            {
                transfer = transfer || pageGenSource[i] == 1;
                draw = draw || pageGenSource[i] == 2;
            }
        return transfer ? (draw ? "stale-transfer+draw" : "stale-transfer") : (draw ? "stale-draw" : "stale-?");
    }
    void noteDecode(const GSDrawState &st, const char *reason)
    {
        if (!g_options_stats)
            return;
        char key[128];
        std::snprintf(key, sizeof(key), "tbp=%u tbw=%u psm=0x%x %ux%u %s", st.context.tex0.tbp0, st.context.tex0.tbw,
                      st.context.tex0.psm, st.textureWidth, st.textureHeight, reason);
        ++decodeByReason[key];
    }

    void decode(GSLocalMemory &mem, const GSDrawState &st, TexEntry &entry, uint32_t w, uint32_t h)
    {
        Command c;
        c.type = Command::Type::UploadTexture;
        c.id = entry.id;
        c.fullW = st.textureWidth;
        c.fullH = st.textureHeight;
        // A character texture (see hdGlyphs) is recognised from all of its texels.
        const HdGlyphs *glyphs = c.fullW == kGlyphCell && c.fullH == kGlyphCell && isSixteenBitPsm(st.context.tex0.psm) &&
                                         mipLevels(st) == 0u
                                     ? hdGlyphs()
                                     : nullptr;
        if (glyphs)
            w = h = kGlyphCell;
        c.w = std::min<uint32_t>(w, c.fullW);
        c.h = std::min<uint32_t>(h, c.fullH);
        entry.decodedW = c.w;
        entry.decodedH = c.h;
        {
            // GL size (UploadTexture allocates the full size; mipmaps add up to a third).
            uint64_t bytes = static_cast<uint64_t>(c.fullW) * c.fullH * (entry.indexes ? 1u : 4u);
            if (mipLevels(st) != 0u)
                bytes += bytes / 3u;
            textureBytes = textureBytes - entry.glBytes + bytes;
            entry.glBytes = bytes;
        }
        if (syncHook)
        {
            if (g_options_stats)
            {
                char cause[96];
                std::snprintf(cause, sizeof(cause), "decode tbp=%u tbw=%u psm=0x%x", st.context.tex0.tbp0, st.context.tex0.tbw,
                              st.context.tex0.psm);
                syncCause = cause;
            }
            syncForRead(entry.pages, stats.nativeFallbackTexture);
            syncCause.clear();
        }
        const uint64_t t0 = statNs();
        if (entry.indexes)
        {
            mem.DecodeTextureIndices(st, c.w, c.h, c.indexes);
            ++stats.indexTextures;
        }
        else
            mem.DecodeTextureRgba(st, c.w, c.h, c.pixels);
        if (glyphs && hdGlyph(*glyphs, c.pixels, c.hdPixels))
        {
            c.hd = glyphs->scale;
            ++stats.hdGlyphs;
        }
        for (uint32_t l = 1u, n = mipLevels(st); l <= n; ++l)
        {
            const GSDrawState ls = levelState(st, l);
            mem.DecodeTextureRgba(ls, ls.textureWidth, ls.textureHeight, c.mips.emplace_back());
        }
        entry.contentHash = hashPages(vram, entry.pages);
        entry.hashValid = vram != nullptr;
        stats.nsDecode += statNs() - t0;
        if (trace())
            std::fprintf(stderr, "[gs:gpu:trace] decode tex id=%u tbp0=%u tbw=%u psm=0x%x size=%ux%u cpsm=0x%x csa=%u clutGen=%llu\n",
                         entry.id, st.context.tex0.tbp0, st.context.tex0.tbw, st.context.tex0.psm, c.w, c.h,
                         st.context.tex0.cpsm, st.context.tex0.csa, static_cast<unsigned long long>(clutGen));
        entry.decodedAt = genCounter;
        entry.checkedAt = genCounter;
        entry.lastUse = ++useCounter;
        ++stats.texDecodes;
        stats.texTexels += static_cast<uint64_t>(c.w) * c.h;
        push(std::move(c));
    }

    // Makes the variant with this content current (the current one becomes a variant). False when there is none
    // that covers the needed extent.
    bool swapToVariant(TexEntry &entry, uint64_t hash, uint32_t needW, uint32_t needH)
    {
        for (TexEntry::Variant &v : entry.variants)
            if (v.contentHash == hash && v.decodedW >= needW && v.decodedH >= needH)
            {
                const TexEntry::Variant old{entry.id, entry.decodedW, entry.decodedH, entry.glBytes, entry.contentHash,
                                            entry.lastUse};
                entry.id = v.id;
                entry.decodedW = v.decodedW;
                entry.decodedH = v.decodedH;
                entry.glBytes = v.glBytes;
                entry.contentHash = v.contentHash;
                v = old;
                return true;
            }
        return false;
    }

    // Before a decode replaces the entry's content: its GL texture stays as a variant under its id and the entry
    // gets a new one. The least recently used variant goes when there are too many.
    void keepAsVariant(TexEntry &entry)
    {
        if (entry.variants.size() >= kMaxTexVariants)
        {
            auto lru = std::min_element(entry.variants.begin(), entry.variants.end(),
                                        [](const auto &a, const auto &b) { return a.lastUse < b.lastUse; });
            deleteGlTexture(lru->id);
            textureBytes -= lru->glBytes;
            entry.variants.erase(lru);
        }
        entry.variants.push_back({entry.id, entry.decodedW, entry.decodedH, entry.glBytes, entry.contentHash, entry.lastUse});
        entry.id = nextTexId++;
        if (nextTexId == 0u)
            nextTexId = 1u;
        entry.glBytes = 0u; // counted in the variant; decode() adds the new texture
        entry.decodedW = entry.decodedH = 0u;
    }

    void deleteGlTexture(uint32_t id)
    {
        Command c;
        c.type = Command::Type::DeleteTexture;
        c.id = id;
        push(std::move(c));
    }

    void evictTextures()
    {
        fastValid = false;
        lastTex = fastTex = nullptr;
        std::vector<std::pair<uint64_t, TexKey>> order;
        order.reserve(textures.size());
        for (const auto &[key, entry] : textures)
            order.emplace_back(entry.lastUse, key);
        std::sort(order.begin(), order.end(), [](const auto &l, const auto &r) { return l.first < r.first; });
        // Least recently used first: a quarter of them, and on until the GL textures fit in 3/4 of the budget.
        const size_t evict = textures.size() / 4u;
        for (size_t i = 0; i < order.size() && (i < evict || textureBytes > kTextureBudgetBytes / 4u * 3u); ++i)
        {
            const auto it = textures.find(order[i].second);
            textureBytes -= it->second.glBytes;
            deleteGlTexture(it->second.id);
            for (const TexEntry::Variant &v : it->second.variants)
            {
                textureBytes -= v.glBytes;
                deleteGlTexture(v.id);
            }
            textures.erase(it);
        }
    }

    // ---- Draw state ---------------------------------------------------------------------
    struct BlendResult
    {
        bool enable = false;
        GLenum src = GL_ONE, dst = GL_ZERO, eq = GL_FUNC_ADD;
        float constAlpha = 1.0f;
        int csMode = 0;
        float kC = 1.0f, kF = 0.0f, fix = 0.0f;
        int negative = 0;
        int outAlphaMode = 0;
        int pabeAlpha = -1;
        // Cd + Cs * f (D = Cd at weight 1, a non-negative Cs term computed in the shader): an additive glow layer.
        bool additive = false;
    };

    static GLenum factorFor(int k0, int k1, GLenum fa, GLenum oneMinusFa)
    {
        if (k0 == 0 && k1 == 0)
            return GL_ZERO;
        if (k0 == 1 && k1 == 0)
            return GL_ONE;
        if (k0 == 0)
            return fa;
        if (k1 < 0)
            return oneMinusFa;
        return GL_ONE; // 1 + f: not expressible, saturates
    }

    BlendResult computeBlend(const GSDrawState &st)
    {
        BlendResult r;
        if (!st.prim.abe)
            return r;
        const uint64_t alpha = st.context.alpha;
        const int a = static_cast<int>(alpha & 3u);
        const int b = static_cast<int>((alpha >> 2) & 3u);
        const int c = static_cast<int>((alpha >> 4) & 3u);
        const int d = static_cast<int>((alpha >> 6) & 3u);
        const uint32_t fix = static_cast<uint32_t>((alpha >> 32) & 0xFFu);
        // (A - B) * C + D: coefficients of Cs and Cd, each kConst + kF * f.
        const int kC = d == 0 ? 1 : 0;
        const int kF = (a == 0 ? 1 : 0) - (b == 0 ? 1 : 0);
        const int dC = d == 1 ? 1 : 0;
        const int dF = (a == 1 ? 1 : 0) - (b == 1 ? 1 : 0);
        const bool negS = kC == 0 && kF < 0;
        const bool negD = dC == 0 && dF < 0;
        if ((kC == 1 && kF == 1) || (dC == 1 && dF == 1) || (c == 2 && fix > 128u))
            ++stats.blendOverOne;

        r.enable = true;
        r.fix = static_cast<float>(fix) / 128.0f;
        r.constAlpha = static_cast<float>(std::min<uint32_t>(fix, 128u)) / 128.0f;
        if (c != 1)
        {
            // Shader premultiplies Cs by its coefficient (exact even above 1.0).
            r.csMode = c == 0 ? 1 : 2;
            r.kC = static_cast<float>(kC);
            r.kF = static_cast<float>(kF);
            r.negative = negS ? 1 : 0;
            r.src = (kC == 0 && kF == 0) ? GL_ZERO : GL_ONE;
        }
        else
        {
            ++stats.blendAd;
            r.csMode = 0;
            r.src = factorFor(kC, kF, GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA);
        }
        const GLenum fa = c == 0 ? GL_SRC_ALPHA : (c == 2 ? GL_CONSTANT_ALPHA : GL_DST_ALPHA);
        const GLenum oneMinusFa = c == 0 ? GL_ONE_MINUS_SRC_ALPHA : (c == 2 ? GL_ONE_MINUS_CONSTANT_ALPHA : GL_ONE_MINUS_DST_ALPHA);
        r.dst = factorFor(dC, dF, fa, oneMinusFa);
        if (c == 1 && dF != 0)
            ++stats.blendAd;
        r.outAlphaMode = (c == 0 && dF != 0) ? 1 : 0;
        if (!negS && !negD)
            r.eq = GL_FUNC_ADD;
        else if (!negS && negD)
            r.eq = GL_FUNC_SUBTRACT;
        else if (negS && !negD)
            r.eq = GL_FUNC_REVERSE_SUBTRACT;
        else
        {
            r.eq = GL_FUNC_ADD; // -(..) - (..): always clamps to 0
            r.src = r.dst = GL_ZERO;
        }
        r.additive = r.csMode != 0 && dC == 1 && dF == 0 && kF > 0 && r.eq == GL_FUNC_ADD;
        if (st.pabe)
        {
            ++stats.pabe;
            r.pabeAlpha = r.dst == GL_SRC_ALPHA ? 0 : (r.dst == GL_ONE_MINUS_SRC_ALPHA ? 1 : (r.dst == GL_ZERO ? 0 : -1));
        }
        return r;
    }

    bool buildState(const GSDrawState &st, int32_t color, int32_t depth, bool textured, bool flatSprite,
                    int32_t topology, DrawState &ds)
    {
        std::memset(&ds, 0, sizeof(ds));
        const GSContext &ctx = st.context;
        const SurfaceInfo &surf = surfaces[static_cast<size_t>(color)];
        ds.surface = color;
        ds.depth = depth;
        ds.topology = topology;
        ds.scissor[0] = ctx.scissor.x0;
        ds.scissor[1] = ctx.scissor.y0;
        ds.scissor[2] = std::min<int32_t>(ctx.scissor.x1, static_cast<int32_t>(surf.width) - 1);
        ds.scissor[3] = std::min<int32_t>(ctx.scissor.y1, static_cast<int32_t>(surf.height) - 1);
        if (ds.scissor[0] > ds.scissor[2] || ds.scissor[1] > ds.scissor[3])
            return false;

        const uint8_t fpsm = ctx.frame.psm;
        const bool ct24 = (fpsm & 0x0Fu) == 1u;
        const bool ct16 = isSixteenBitPsm(fpsm);
        ds.ct32 = (fpsm & 0x0Fu) == 0u ? 1 : 0;

        // Color write mask (FBMSK is per bit; GL masks whole channels).
        int mask = 0;
        for (int ch = 0; ch < 4; ++ch)
        {
            const uint32_t byte = (ctx.frame.fbmsk >> (ch * 8)) & 0xFFu;
            if (byte != 0xFFu)
                mask |= 1 << ch;
            if (byte != 0u && byte != 0xFFu)
                ++stats.fbmskPartial;
        }
        if (ct24)
            mask &= 0x7;
        ds.colorMask = mask;

        // Depth.
        const uint32_t ztst = static_cast<uint32_t>((ctx.test >> 17) & 3u);
        if (depth >= 0)
        {
            ds.depthFunc = ztst == 1u ? GL_ALWAYS : (ztst == 2u ? GL_GEQUAL : GL_GREATER);
            ds.depthWrite = ctx.zbuf.zmask ? 0 : 1;
        }

        // Alpha test.
        int atst = -1, aref = 0;
        if ((ctx.test & 1u) != 0u)
        {
            atst = static_cast<int>((ctx.test >> 1) & 7u);
            aref = static_cast<int>((ctx.test >> 4) & 0xFFu);
            const int afail = static_cast<int>((ctx.test >> 12) & 3u);
            if (atst != 1 && afail != 0)
                ds.afail = afail;
        }
        if (((ctx.test >> 14) & 1u) != 0u && !ct24)
            ++stats.date;

        const uint64_t over1Before = stats.blendOverOne;
        const uint64_t adBefore = stats.blendAd;
        const uint64_t fbmskBefore = stats.fbmskPartial;
        const BlendResult blend = computeBlend(st);
        ds.blend = blend.enable ? 1 : 0;
        ds.srcRgb = blend.src;
        ds.dstRgb = blend.dst;
        ds.equation = blend.eq;
        ds.blendConstAlpha = blend.constAlpha;
        const bool fba = (ctx.fba & 1u) != 0u && !ct24;
        if (fba && blend.outAlphaMode == 1)
            ++stats.fbaConflict;

        const GSTex0Reg &tex = ctx.tex0;
        const uint64_t clamp = ctx.clamp;
        ds.ui[0][0] = st.textureWidth;
        ds.ui[0][1] = st.textureHeight;
        ds.ui[0][2] = st.linearFilter ? 1 : 0;
        ds.ui[0][3] = flatSprite ? 1 : 0; // sprite FST coordinates round to the nearest 1/16
        ds.ui[1][0] = static_cast<int32_t>(clamp & 3u);
        ds.ui[1][1] = static_cast<int32_t>((clamp >> 2) & 3u);
        ds.ui[1][2] = textured ? 1 : 0;
        ds.ui[1][3] = st.prim.fst ? 1 : 0;
        ds.ui[2][0] = static_cast<int32_t>((clamp >> 4) & 0x3FFu);
        ds.ui[2][1] = static_cast<int32_t>((clamp >> 14) & 0x3FFu);
        ds.ui[2][2] = static_cast<int32_t>((clamp >> 24) & 0x3FFu);
        ds.ui[2][3] = static_cast<int32_t>((clamp >> 34) & 0x3FFu);
        ds.ui[3][0] = tex.tfx;
        ds.ui[3][1] = tex.tcc ? 1 : 0;
        ds.ui[3][2] = (!flatSprite && st.prim.iip) ? 1 : 0;
        ds.ui[3][3] = st.prim.fge ? 1 : 0;
        ds.ui[4][0] = atst;
        ds.ui[4][1] = aref;
        ds.ui[4][2] = 0; // alpha pass, set at replay
        ds.ui[4][3] = (blend.enable && st.pabe) ? 1 : 0;
        ds.ui[5][0] = blend.csMode;
        ds.ui[5][1] = blend.outAlphaMode;
        ds.ui[5][2] = fba ? 1 : 0;
        ds.ui[5][3] = ct16 ? 1 : 0;
        ds.ui[6][0] = blend.pabeAlpha;
        ds.ui[6][1] = blend.negative;
        // An additive layer on a 16-bit target keeps the hardware's dither and 5-bit cut even with HIGHCOLOR: there
        // the cut decides what the effect looks like. A glow made of many faint layers (the orb in the chapter 2
        // cutscene: ~17 64x64 sprites at alpha 0x48, each adding a few levels) mostly vanishes below one 5-bit step
        // and leaves a dotted, spiky haze; kept at 8 bits the layers pile up into a white burst over the scene.
        // The cut applies to the Cs term, which the shader computes in full here (fixed function adds Cd * 1).
        const bool exactLayer = ct16 && blend.additive;
        static const bool s_layerDither = g_layerDither != 0;
        ds.ui[6][2] = (ct16 && (!blend.enable || exactLayer)) ? 1 : 0;
        ds.ui[6][3] = 0;
        // On hardware the pattern builds up with every blended layer; a CRT hid that, a sharp screen does not.
        // Mode 1 still dithers a blended pixel whose result is just the source colour (an opaque overwrite, e.g.
        // characters drawn with alpha 0x80): without it their lit shading snaps in 8-level steps, and a changing
        // light slides the step edges over them like a moving shadow. Translucent layers stay undithered, except
        // additive ones: without the dither their 5-bit steps band into rings.
        const bool wantDither = ct16 && (!g_highColor || (exactLayer && s_layerDither)) && (st.dthe & 1u) != 0u && g_dither != 0;
        const bool dithered = wantDither && (g_dither == 2 || !blend.enable || exactLayer);
        const bool ditherOpaque = wantDither && !dithered;
        ds.ui[9][0] = wantDither ? static_cast<int32_t>(static_cast<uint32_t>(st.dimx)) : 0;
        ds.ui[9][1] = wantDither ? static_cast<int32_t>(static_cast<uint32_t>(st.dimx >> 32u)) : 0;
        ds.ui[9][2] = dithered ? 1 : 0;
        // 4: an additive layer over an 8-bit (HIGHCOLOR) destination. The shader-blend path then dithers and cuts only
        // the Cs term, as fixed function does; cutting Cd + Cs would quantise the 8-bit background under the whole
        // primitive (the title spotlight, a 16x16 grid with alpha fading to 0, showed as a square).
        ds.ui[9][3] = (ditherOpaque ? 1 : 0) | (ct16 && g_highColor && !exactLayer ? 2 : 0) | (ct16 && g_highColor && exactLayer ? 4 : 0);
        ds.uf[0][0] = blend.kC;
        ds.uf[0][1] = blend.kF;
        ds.uf[0][2] = blend.fix;
        ds.uf[0][3] = depthScaleFor(ctx.zbuf.psm);
        ds.uf[1][0] = st.fogR;
        ds.uf[1][1] = st.fogG;
        ds.uf[1][2] = st.fogB;
        ds.uf[2][0] = static_cast<float>(surf.width);
        ds.uf[2][1] = static_cast<float>(surf.height);
        if (const uint32_t mips = st.prim.tme ? mipLevels(st) : 0u; mips != 0u)
        {
            const uint64_t tex1 = st.context.tex1;
            ds.uf[1][3] = static_cast<float>(((static_cast<int32_t>(tex1 >> 32u) & 0xFFF) ^ 0x800) - 0x800) / 16.0f;
            ds.uf[2][3] = static_cast<float>(mips + 8u * (static_cast<uint32_t>(tex1 >> 19u) & 3u) + 32u * (static_cast<uint32_t>(tex1) & 1u));
        }

        // Shader blending against a destination copy where fixed-function blending cannot
        // reproduce WritePixel(): 16-bit targets (5-bit truncation between layers), Ad, factors
        // above 1.0, partial FBMSK, DATE, PABE/FBA cases the alpha output cannot also carry.
        // Without framebuffer fetch (NVIDIA, AMD) a shader-blended draw cannot overlap itself, so a 3D model
        // breaks into thousands of draws; there a 16-bit target alone is blended in fixed function, which only
        // loses the truncation between layers (a colour step at most where translucent layers stack).
        // With HIGHCOLOR the target keeps 8 bits anyway, so the shader path has nothing to add; the fixed-function path
        // also cuts an additive layer's Cs term (exactLayer). Framebuffer fetch makes overlapping primitives wait on
        // each other per pixel: on an Intel HD 630 the throne-room fog sheets cost ~10 ms each at 2x through it.
        const bool date = ((ctx.test >> 14) & 1u) != 0u && !ct24;
        const bool exact16 = g_accurate16 == 1 || (g_accurate16 < 0 && g_fbFetch.load(std::memory_order_relaxed) && !g_highColor);
        const bool needAccurate = (blend.enable && ((ct16 && exact16) || stats.blendOverOne != over1Before || stats.blendAd != adBefore ||
                                                    (st.pabe && blend.pabeAlpha < 0) || (fba && blend.outAlphaMode == 1))) ||
                                  stats.fbmskPartial != fbmskBefore || date;
        if (needAccurate && g_accurateBlend)
        {
            ds.accurate = 1;
            ds.blend = 0;
            ds.srcRgb = ds.dstRgb = ds.equation = 0u;
            ds.blendConstAlpha = 0.0f;
            if (ct24)
                ds.colorMask = 0x7;
            else
                ds.colorMask = 0xF; // FBMSK is applied bitwise in the shader
            const uint64_t alpha = ctx.alpha;
            ds.ui[7][0] = blend.enable ? static_cast<int32_t>(alpha & 3u) : -1;
            ds.ui[7][1] = static_cast<int32_t>((alpha >> 2) & 3u);
            ds.ui[7][2] = static_cast<int32_t>((alpha >> 4) & 3u);
            ds.ui[7][3] = static_cast<int32_t>((alpha >> 6) & 3u);
            ds.ui[8][0] = static_cast<int32_t>((alpha >> 32) & 0xFFu);
            ds.ui[8][1] = static_cast<int32_t>(ctx.frame.fbmsk);
            ds.ui[8][2] = (date ? 1 : 0) | ((((ctx.test >> 15) & 1u) != 0u) ? 2 : 0);
            ds.ui[8][3] = ct24 ? 1 : 0;
            // The generic output path must not premultiply or pick alpha for HW blending.
            ds.ui[5][0] = 0;
            ds.ui[5][1] = 0;
            ds.ui[6][0] = -1;
            ds.ui[6][1] = 0;
            ds.ui[6][2] = 0;
            ds.ui[6][3] = 1;
            ++stats.accurateDraws;
        }
        return true;
    }

    void growBox(float minX, float minY, float maxX, float maxY, const DrawState &ds)
    {
        const int32_t x0 = std::max(ds.scissor[0], static_cast<int32_t>(std::floor(minX)));
        const int32_t y0 = std::max(ds.scissor[1], static_cast<int32_t>(std::floor(minY)));
        const int32_t x1 = std::min(ds.scissor[2], static_cast<int32_t>(std::ceil(maxX)));
        const int32_t y1 = std::min(ds.scissor[3], static_cast<int32_t>(std::ceil(maxY)));
        if (x0 > x1 || y0 > y1)
            return;
        if (!writerHasBox)
        {
            box[0] = x0;
            box[1] = y0;
            box[2] = x1;
            box[3] = y1;
            writerHasBox = true;
            writerPagesValid = false;
            return;
        }
        if (x0 < box[0] || y0 < box[1] || x1 > box[2] || y1 > box[3])
        {
            box[0] = std::min(box[0], x0);
            box[1] = std::min(box[1], y0);
            box[2] = std::max(box[2], x1);
            box[3] = std::max(box[3], y1);
            writerPagesValid = false;
        }
    }

    // Texel extent [0,needW) x [0,needH) a primitive can sample, or the full texture when its
    // coordinates wrap or use region modes. Texture coordinates reach their extremes at
    // vertices (linear for FST/sprites, projective for STQ with q of one sign).
    static void textureExtent(const GSPrimitiveBatch &batch, bool sprite, uint32_t &needW, uint32_t &needH)
    {
        const GSDrawState &st = batch.state;
        const uint32_t texW = st.textureWidth;
        const uint32_t texH = st.textureHeight;
        needW = texW;
        needH = texH;
        const int count = sprite ? 2 : 3;
        float minU = 1.0e30f, minV = 1.0e30f, maxU = -1.0e30f, maxV = -1.0e30f;
        bool qPositive = true;
        for (int i = 0; i < count; ++i)
        {
            const GSVertex &v = batch.vertices[static_cast<size_t>(i)];
            float u, t;
            if (st.prim.fst)
            {
                u = static_cast<float>(v.u) / 16.0f;
                t = static_cast<float>(v.v) / 16.0f;
            }
            else
            {
                if (!(v.q > 1.0e-8f))
                    qPositive = false;
                const float q = std::fabs(v.q) > 1.0e-8f ? v.q : 1.0f;
                u = v.s / q * static_cast<float>(texW);
                t = v.t / q * static_cast<float>(texH);
            }
            minU = std::min(minU, u);
            maxU = std::max(maxU, u);
            minV = std::min(minV, t);
            maxV = std::max(maxV, t);
        }
        if (!qPositive || !std::isfinite(maxU) || !std::isfinite(maxV))
            return;
        auto axis = [](uint8_t mode, float lo, float hi, uint32_t size) -> uint32_t
        {
            // +2: the bilinear footprint reaches one texel past floor(coordinate).
            const float need = std::floor(hi) + 2.0f;
            switch (mode & 3u)
            {
            case 0: // REPEAT: only safe while nothing wraps
                if (lo < 0.0f || need > static_cast<float>(size))
                    return size;
                break;
            case 1: // CLAMP: coordinates past the edge read the last texel
                if (need >= static_cast<float>(size))
                    return size;
                break;
            default: // region modes
                return size;
            }
            const uint32_t n = static_cast<uint32_t>(std::max(need, 1.0f));
            return std::min(size, (n + 31u) & ~31u);
        };
        needW = axis(static_cast<uint8_t>(st.context.clamp & 3u), minU, maxU, texW);
        needH = axis(static_cast<uint8_t>((st.context.clamp >> 2) & 3u), minV, maxV, texH);
    }

    // Mirrors GSLocalMemory::LoadClutUnlocked into `clut`; the CLUT generation (part of the
    // texture key for indexed formats) only moves when the contents actually change.
    void loadClut(GSLocalMemory &mem, const GSTex0Reg &tex0, const GSTexClutReg &texclut)
    {
        const bool fourBit = tex0.psm == GS_PSM_T4 || tex0.psm == GS_PSM_T4HL || tex0.psm == GS_PSM_T4HH;
        const bool sixteenBit = tex0.cpsm == GS_PSM_CT16 || tex0.cpsm == GS_PSM_CT16S;
        const bool thirtyTwoBit = tex0.cpsm == GS_PSM_CT32 || tex0.cpsm == GS_PSM_CT24;
        if (!sixteenBit && !thirtyTwoBit)
            return;
        const uint32_t entryCount = fourBit ? 16u : 256u;
        const uint32_t csaMask = sixteenBit ? 0x1Fu : 0x0Fu;
        const uint32_t destinationBase = (static_cast<uint32_t>(tex0.csa) & csaMask) << 4u;
        const bool loadCsm1Suffix = tex0.csm == 0u && thirtyTwoBit && !fourBit;
        const uint32_t firstEntry = loadCsm1Suffix ? destinationBase : 0u;
        bool changed = false;
        // One locked read of the whole palette.
        const uint32_t cbw = tex0.csm != 0u && texclut.cbw != 0u ? static_cast<uint32_t>(texclut.cbw) : 1u;
        const uint32_t rectX = tex0.csm != 0u ? static_cast<uint32_t>(texclut.cou) << 4u : 0u;
        const uint32_t rectY = tex0.csm != 0u ? static_cast<uint32_t>(texclut.cov) : 0u;
        const uint32_t rectW = tex0.csm != 0u ? entryCount : 16u;
        mem.ReadRectRaw(tex0.cpsm, tex0.cbp, cbw, rectX, rectY, rectW, tex0.csm != 0u ? 1u : fourBit ? 2u : 16u, clutRect);
        for (uint32_t entry = firstEntry; entry < entryCount; ++entry)
        {
            uint32_t sourceX = 0u, sourceY = 0u;
            if (tex0.csm == 0u)
            {
                const uint32_t idx = (entry & ~0x18u) | ((entry & 0x08u) << 1u) | ((entry & 0x10u) >> 1u);
                sourceX = idx & 0x0Fu;
                sourceY = idx >> 4u;
            }
            else
            {
                sourceX = entry;
            }
            const uint32_t raw = clutRect[sourceY * rectW + sourceX];
            const uint32_t dst = (loadCsm1Suffix ? entry : destinationBase + entry) & (sixteenBit ? 0x1FFu : 0x0FFu);
            auto store = [&](uint32_t index, uint16_t value)
            {
                if (clut[index] != value)
                {
                    clut[index] = value;
                    changed = true;
                }
            };
            if (sixteenBit)
                store(dst, static_cast<uint16_t>(raw));
            else
            {
                store(dst, static_cast<uint16_t>(raw & 0xFFFFu));
                store(dst + 256u, static_cast<uint16_t>(raw >> 16u));
            }
        }
        if (changed)
        {
            // Content hash, not a counter: games cycle a few palettes, and an identical CLUT
            // must map back to the textures already decoded with it.
            uint64_t h = 0xCBF29CE484222325ull;
            for (const uint16_t v : clut)
                h = (h ^ v) * 0x100000001B3ull;
            clutGen = h & 0x7FFFFFFFFFFull; // key.b keeps 47 bits above TEXA
        }
    }

    static void dumpBatch(const GSPrimitiveBatch &batch)
    {
        const GSDrawState &st = batch.state;
        const GSContext &ctx = st.context;
        std::fprintf(stderr,
                     "[gs:gpu:dump] type=%u tme=%d fst=%d iip=%d abe=%d fge=%d fbp=%u fbw=%u psm=0x%x fbmsk=0x%x ofs=(%u,%u) "
                     "sc=(%u,%u)-(%u,%u) test=0x%llx alpha=0x%llx tex0=(tbp=%u tbw=%u psm=0x%x %ux%u tfx=%u tcc=%u cpsm=0x%x csa=%u) "
                     "clamp=0x%llx linear=%d zbuf=(%u psm=0x%x msk=%d)\n",
                     st.prim.type, st.prim.tme, st.prim.fst, st.prim.iip, st.prim.abe, st.prim.fge, ctx.frame.fbp, ctx.frame.fbw,
                     ctx.frame.psm, ctx.frame.fbmsk, ctx.xyoffset.ofx, ctx.xyoffset.ofy, ctx.scissor.x0, ctx.scissor.y0,
                     ctx.scissor.x1, ctx.scissor.y1, (unsigned long long)ctx.test, (unsigned long long)ctx.alpha, ctx.tex0.tbp0,
                     ctx.tex0.tbw, ctx.tex0.psm, st.textureWidth, st.textureHeight, ctx.tex0.tfx, ctx.tex0.tcc, ctx.tex0.cpsm,
                     ctx.tex0.csa, (unsigned long long)ctx.clamp, st.linearFilter ? 1 : 0, ctx.zbuf.zbp, ctx.zbuf.psm, ctx.zbuf.zmask ? 1 : 0);
        for (uint32_t i = 0; i < batch.vertexCount && i < 3u; ++i)
        {
            const GSVertex &v = batch.vertices[i];
            std::fprintf(stderr, "[gs:gpu:dump]   v%u xy=(%.4f,%.4f) z=%.0f rgba=(%u,%u,%u,%u) uv=(%u,%u) stq=(%.6f,%.6f,%.6f) fog=%u\n",
                         i, v.x, v.y, v.z, v.r, v.g, v.b, v.a, v.u, v.v, v.s, v.t, v.q, v.fog);
        }
    }

    // sameState: batch.state is the one the previous call recorded (a run of triangles).
    void record(GSLocalMemory &mem, const GSPrimitiveBatch &batch, bool sameState = false)
    {
        const GSDrawState &st = batch.state;
        const GSContext &ctx = st.context;
        if (g_dumpFbp >= 0 && g_dumpState == 1 && static_cast<int64_t>(ctx.frame.fbp) == g_dumpFbp)
            g_dumpAfter = 0u; // the next 448-line present opens the dump interval
        if (g_dumping.load(std::memory_order_relaxed))
        {
            dumpBatch(batch);
            ++g_dumpedPrims;
        }
        const uint32_t ztst = static_cast<uint32_t>((ctx.test >> 17) & 3u);
        if (ztst == 0u) // ZTST NEVER: the CPU path writes nothing
        {
            ++stats.skippedPrims;
            return;
        }

        int32_t topology = 0;
        bool textured = st.prim.tme;
        bool sprite = false;
        switch (st.prim.type)
        {
        case GS_PRIM_SPRITE:
            sprite = true;
            break;
        case GS_PRIM_TRIANGLE:
        case GS_PRIM_TRISTRIP:
        case GS_PRIM_TRIFAN:
            break;
        case GS_PRIM_LINE:
        case GS_PRIM_LINESTRIP:
            topology = 1;
            textured = false;
            ++stats.lines;
            break;
        case GS_PRIM_POINT:
            sprite = true; // a 1x1 flat quad
            textured = false;
            ++stats.points;
            break;
        default:
            return;
        }

        flushTransfers(mem);
        // Meshes submit thousands of triangles with one draw state: reuse everything derived from it.
        const bool isTriangle = !sprite && topology == 0;
        const bool fast = isTriangle && fastValid && !hostTransferActive && genCounter == fastGen && clutGen == fastClutGen &&
                          fastDs.surface == writerColor && fastDs.depth == writerDepth &&
                          (sameState || std::memcmp(&fastState, &st, sizeof(st)) == 0);
        if (!fast)
            fastValid = false;
        const int32_t color = fast ? fastDs.surface
                                   : surfaceFor(mem, false, GSInternal::framePageBaseToBlock(ctx.frame.fbp), ctx.frame.fbw, ctx.frame.psm);
        const bool needDepth = ztst != 1u || !ctx.zbuf.zmask;
        const int32_t depth = fast ? fastDs.depth
                              : needDepth
                                  ? surfaceFor(mem, true, GSInternal::framePageBaseToBlock(ctx.zbuf.zbp), ctx.frame.fbw, ctx.zbuf.psm)
                                  : -1;
        switchWriter(mem, color, depth);

        DrawState ds;
        if (fast)
            ds = fastDs;
        else if (!buildState(st, color, depth, textured, sprite, topology, ds))
        {
            ++stats.skippedPrims;
            return;
        }
        if (!fast)
            ds.sprite = sprite ? 1 : 0;

        const float ofx = static_cast<float>(ctx.xyoffset.ofx >> 4);
        const float ofy = static_cast<float>(ctx.xyoffset.ofy >> 4);
        pendingFirst = verts.size();
        struct PendingGuard
        {
            size_t &first;
            ~PendingGuard() { first = kNoPending; }
        } pendingGuard{pendingFirst};
        float minX, minY, maxX, maxY;

        if (st.prim.type == GS_PRIM_POINT)
        {
            const GSVertex &v = batch.vertices[0];
            const float x = static_cast<float>(static_cast<int>(v.x) - static_cast<int>(ofx));
            const float y = static_cast<float>(static_cast<int>(v.y) - static_cast<int>(ofy));
            const GpuVertex base{x, y, static_cast<float>(v.z), v.r, v.g, v.b, v.a, 0.0f, 0.0f, 1.0f, v.fog, {}};
            pushQuad(base, x, y, x + 1.0f, y + 1.0f, 0.0f, 0.0f, 0.0f, 0.0f);
            minX = maxX = x;
            minY = maxY = y;
        }
        else if (sprite)
        {
            const GSVertex &v0 = batch.vertices[0];
            const GSVertex &v1 = batch.vertices[1];
            int x0 = static_cast<int>(v0.x) - static_cast<int>(ofx);
            int y0 = static_cast<int>(v0.y) - static_cast<int>(ofy);
            int x1 = static_cast<int>(v1.x) - static_cast<int>(ofx);
            int y1 = static_cast<int>(v1.y) - static_cast<int>(ofy);
            if (x0 > x1)
                std::swap(x0, x1);
            if (y0 > y1)
                std::swap(y0, y1);
            x1 = x0 + std::max(1, x1 - x0);
            y1 = y0 + std::max(1, y1 - y0);
            float s0 = 0.0f, t0 = 0.0f, s1 = 0.0f, t1 = 0.0f;
            if (textured)
            {
                if (st.prim.fst)
                {
                    // Interpolated in 1/16 texel units from whole-texel endpoints.
                    s0 = static_cast<float>((v0.u >> 4) << 4);
                    t0 = static_cast<float>((v0.v >> 4) << 4);
                    s1 = static_cast<float>((v1.u >> 4) << 4);
                    t1 = static_cast<float>((v1.v >> 4) << 4);
                }
                else
                {
                    const float q0 = std::fabs(v0.q) > 1.0e-8f ? v0.q : 1.0f;
                    const float q1 = std::fabs(v1.q) > 1.0e-8f ? v1.q : 1.0f;
                    s0 = v0.s / q0;
                    t0 = v0.t / q0;
                    s1 = v1.s / q1;
                    t1 = v1.t / q1;
                }
            }
            const GpuVertex base{0.0f, 0.0f, static_cast<float>(v1.z), v1.r, v1.g, v1.b, v1.a, 0.0f, 0.0f, 1.0f, v1.fog, {}};
            pushQuad(base, float(x0), float(y0), float(x1), float(y1), s0, t0, s1, t1);
            minX = float(x0);
            minY = float(y0);
            maxX = float(x1 - 1);
            maxY = float(y1 - 1);
        }
        else if (topology == 1)
        {
            minX = minY = 1.0e30f;
            maxX = maxY = -1.0e30f;
            for (int i = 0; i < 2; ++i)
            {
                const GSVertex &v = batch.vertices[static_cast<size_t>(i)];
                const float x = static_cast<float>(static_cast<int>(v.x) - static_cast<int>(ofx)) + 0.5f;
                const float y = static_cast<float>(static_cast<int>(v.y) - static_cast<int>(ofy)) + 0.5f;
                verts.push_back({x, y, static_cast<float>(v.z), v.r, v.g, v.b, v.a, 0.0f, 0.0f, 1.0f, v.fog, {}});
                minX = std::min(minX, x);
                minY = std::min(minY, y);
                maxX = std::max(maxX, x);
                maxY = std::max(maxY, y);
            }
        }
        else
        {
            minX = minY = 1.0e30f;
            maxX = maxY = -1.0e30f;
            for (int i = 0; i < 3; ++i)
            {
                const GSVertex &v = batch.vertices[static_cast<size_t>(i)];
                // The GS covers and interpolates at a pixel's integer (top-left) point, GL at its centre: moving the
                // triangle half a pixel right and down makes both the same. Without it a texture coordinate is read
                // half a pixel late, so text drawn at texel centres (u = 0.5 at the left edge) lost its first column.
                GpuVertex g{v.x - ofx + 0.5f, v.y - ofy + 0.5f, static_cast<float>(v.z), v.r, v.g, v.b, v.a,
                            0.0f, 0.0f, 1.0f, v.fog, {}};
                if (textured)
                {
                    if (st.prim.fst)
                    {
                        g.s = static_cast<float>(v.u);
                        g.t = static_cast<float>(v.v);
                    }
                    else
                    {
                        g.s = v.s;
                        g.t = v.t;
                        g.q = v.q;
                    }
                }
                verts.push_back(g);
                minX = std::min(minX, g.x);
                minY = std::min(minY, g.y);
                maxX = std::max(maxX, g.x);
                maxY = std::max(maxY, g.y);
            }
        }

        ++stats.prims;
        growBox(minX, minY, maxX, maxY, ds);
        if (depth >= 0 && ds.depthWrite)
            writerDepthWrites = true;

        // Bring the pixels this primitive can touch up to date before its draw command.
        const int32_t bx0 = std::max(ds.scissor[0], static_cast<int32_t>(std::floor(minX)));
        const int32_t by0 = std::max(ds.scissor[1], static_cast<int32_t>(std::floor(minY)));
        const int32_t bx1 = std::min(ds.scissor[2], static_cast<int32_t>(std::ceil(maxX)));
        const int32_t by1 = std::min(ds.scissor[3], static_cast<int32_t>(std::ceil(maxY)));
        bool colorDeferred = false, depthDeferred = false;
        if (syncHook && st.prim.type == GS_PRIM_SPRITE)
        {
            // Sprites cover their box exactly; with nothing able to keep a pixel unwritten
            // (alpha test, blending, masks, depth test) whole tiles are simply replaced.
            const bool noDiscard = ds.ui[4][0] < 0 || ds.ui[4][0] == 1;
            const int fullMask = ds.ct32 ? 0xF : (((ctx.frame.psm & 0x0Fu) == 1u) ? 0x7 : 0xF);
            const bool depthPasses = depth < 0 || ds.depthFunc == GL_ALWAYS;
            if ((g_deferMask & 1) && noDiscard && depthPasses && !ds.blend && !ds.accurate &&
                (ds.colorMask & fullMask) == fullMask)
                colorDeferred = deferOverwrite(color, bx0, by0, bx1, by1);
            if ((g_deferMask & 2) && noDiscard && depth >= 0 && ds.depthWrite && ds.depthFunc == GL_ALWAYS)
                depthDeferred = deferOverwrite(depth, bx0, by0, bx1, by1);
        }
        ensureFresh(mem, color, bx0, by0, bx1, by1, "draw", colorDeferred);
        if (depth >= 0)
            ensureFresh(mem, depth, bx0, by0, bx1, by1, "draw-depth", depthDeferred);
        // ds is still the fastDs the last draw command was built from (not rebuilt, no other texture).
        bool dsIsLastFast = fast;
        if (textured)
        {
            uint32_t needW = 0u, needH = 0u;
            // needW/needH never exceed the texture size: a fully decoded texture needs no extent (per triangle).
            const bool fullTex = fast && fastTex->decodedW >= st.textureWidth && fastTex->decodedH >= st.textureHeight;
            if (!fullTex)
                textureExtent(batch, sprite, needW, needH);
            if (fast && fastTex->checkedAt == genCounter && needW <= fastTex->decodedW && needH <= fastTex->decodedH &&
                !(writerHasBox && (currentWriterPages() & fastTex->pages).any()))
            {
                fastTex->lastUse = ++useCounter;
                ++stats.texHits;
            }
            else if (uint32_t offX = 0u, offY = 0u; true)
            {
                dsIsLastFast = false;
                if (fullTex)
                    textureExtent(batch, sprite, needW, needH);
                if (const int32_t rt = renderTargetTexture(mem, st, needW, needH, offX, offY); rt >= 0)
                {
                    lastTex = nullptr;
                    ds.texId = kTexFromSurface | static_cast<uint32_t>(rt);
                    ds.clutId = 0u;
                    ds.uf[2][2] = 1.0f;
                    ds.uf[2][3] = static_cast<float>(offX);
                    ds.uf[1][3] = static_cast<float>(offY);
                }
                else
                    ds.texId = textureFor(mem, st, needW, needH, ds.clutId);
            }
        }
        if (syncHook) // authoritative: these tiles are now ahead of local memory
        {
            markGpuDirty(color, bx0, by0, bx1, by1);
            if (depth >= 0 && ds.depthWrite)
                markGpuDirty(depth, bx0, by0, bx1, by1);
        }

        if (isTriangle && syncHook && (!textured || (lastTex && lastTex->checkedAt == genCounter)))
        {
            if (!fast)
                std::memcpy(static_cast<void *>(&fastState), &st, sizeof(st));
            fastDs = ds;
            fastTex = textured ? lastTex : nullptr;
            fastGen = genCounter;
            fastClutGen = clutGen;
            fastValid = true;
        }
        else
            fastValid = false;

        // Refreshes/decodes above may have replayed everything recorded so far.
        const size_t firstVertex = pendingFirst;
        const uint32_t added = static_cast<uint32_t>(verts.size() - firstVertex);
        const bool mergeable = ds.afail == 0;
        if (lastDrawMergeable && !cmds.empty() && cmds.back().type == Command::Type::Draw &&
            ((dsIsLastFast && fastCmdIndex == cmds.size() - 1u) || std::memcmp(&cmds.back().draw, &ds, sizeof(ds)) == 0) &&
            !cmds.back().skin && cmds.back().first + cmds.back().count == firstVertex)
        {
            Command &last = cmds.back();
            const bool overlaps = bx0 <= last.box[2] && bx1 >= last.box[0] && by0 <= last.box[3] && by1 >= last.box[1];
            bool merge = !ds.accurate || !overlaps || g_fbFetch.load(std::memory_order_relaxed);
            if (ds.accurate && !g_fbFetch.load(std::memory_order_relaxed))
            {
                if (isTriangle && added == 3u && openTrisOk)
                {
                    const OpenTri t = makeTri(&verts[firstVertex]);
                    if (!merge)
                        merge = openTris.size() < kMaxOpenTris && !overlapsOpenTris(t);
                    if (merge)
                        openTris.push_back(t);
                }
                else if (merge)
                    openTrisOk = false; // a box-tested sprite or line joined: later triangles fall back to boxes
            }
            if (merge)
            {
                fastCmdIndex = fastValid ? cmds.size() - 1u : SIZE_MAX;
                last.count += added;
                last.box[0] = std::min(last.box[0], bx0);
                last.box[1] = std::min(last.box[1], by0);
                last.box[2] = std::max(last.box[2], bx1);
                last.box[3] = std::max(last.box[3], by1);
                return;
            }
        }
        Command c;
        c.type = Command::Type::Draw;
        c.draw = ds;
        c.first = static_cast<uint32_t>(firstVertex);
        c.count = added;
        c.box[0] = bx0;
        c.box[1] = by0;
        c.box[2] = bx1;
        c.box[3] = by1;
        cmds.push_back(std::move(c));
        fastCmdIndex = fastValid ? cmds.size() - 1u : SIZE_MAX;
        lastDrawMergeable = mergeable;
        openTris.clear();
        openTrisOk = ds.accurate && isTriangle && added == 3u;
        if (openTrisOk)
            openTris.push_back(makeTri(&verts[firstVertex]));
        ++stats.draws;
    }

    // The rest of a triangle run whose first triangle record() just took: when that left the fast state in place, all
    // `count` triangles (3 GSVertex each, unaligned bytes) join the last draw command at once. The checks record()
    // makes per triangle run once over the run's box, which holds every triangle's box: the writer box, freshness
    // and GPU-dirty tiles come out as record() would leave them after the last triangle (dirty and fresh may cover a
    // few more tiles between the triangles; those are made fresh first, so local memory and GL agree on them).
    // Returns false, having changed nothing that matters, when record() must take the triangles one by one.
    bool recordRun(GSLocalMemory &mem, const GSPrimitiveBatch &batch, const uint8_t *vertices, uint32_t count)
    {
        const GSDrawState &st = batch.state;
        auto fastNow = [&]
        {
            return fastValid && !hostTransferActive && genCounter == fastGen && clutGen == fastClutGen &&
                   fastDs.surface == writerColor && fastDs.depth == writerDepth && transferDirty.none() &&
                   lastDrawMergeable && !cmds.empty() && fastCmdIndex == cmds.size() - 1u &&
                   cmds.back().type == Command::Type::Draw && !cmds.back().skin &&
                   cmds.back().first + cmds.back().count == verts.size();
        };
        if (count == 0u || g_dumpFbp >= 0 || g_dumping.load(std::memory_order_relaxed) || !syncHook || !fastNow() ||
            (fastDs.accurate && !g_fbFetch.load(std::memory_order_relaxed)))
            return false;
        const GSContext &ctx = st.context;
        if (((ctx.test >> 17) & 3u) == 0u || !(st.prim.type == GS_PRIM_TRIANGLE || st.prim.type == GS_PRIM_TRISTRIP ||
                                               st.prim.type == GS_PRIM_TRIFAN))
            return false;
        const bool textured = st.prim.tme;
        if (textured && (!fastTex || fastTex->decodedW < st.textureWidth || fastTex->decodedH < st.textureHeight))
            return false;
        const DrawState &ds = fastDs;
        const int32_t color = ds.surface;
        const int32_t depth = ds.depth;
        const float ofx = static_cast<float>(ctx.xyoffset.ofx >> 4);
        const float ofy = static_cast<float>(ctx.xyoffset.ofy >> 4);

        runVerts.resize(static_cast<size_t>(count) * 3u);
        int32_t cmdBox[4] = {INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN};  // as record() merges boxes
        int32_t drawBox[4] = {INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN}; // triangles inside the scissor only
        for (uint32_t i = 0; i < count; ++i)
        {
            GSVertex v3[3];
            std::memcpy(static_cast<void *>(v3), vertices + i * 3u * sizeof(GSVertex), sizeof(v3));
            float minX = 1.0e30f, minY = 1.0e30f, maxX = -1.0e30f, maxY = -1.0e30f;
            for (int k = 0; k < 3; ++k)
            {
                const GSVertex &v = v3[k];
                GpuVertex g{v.x - ofx + 0.5f, v.y - ofy + 0.5f, static_cast<float>(v.z), v.r, v.g, v.b, v.a,
                            0.0f, 0.0f, 1.0f, v.fog, {}};
                if (textured)
                {
                    if (st.prim.fst)
                    {
                        g.s = static_cast<float>(v.u);
                        g.t = static_cast<float>(v.v);
                    }
                    else
                    {
                        g.s = v.s;
                        g.t = v.t;
                        g.q = v.q;
                    }
                }
                runVerts[i * 3u + static_cast<uint32_t>(k)] = g;
                minX = std::min(minX, g.x);
                minY = std::min(minY, g.y);
                maxX = std::max(maxX, g.x);
                maxY = std::max(maxY, g.y);
            }
            const int32_t bx0 = std::max(ds.scissor[0], static_cast<int32_t>(std::floor(minX)));
            const int32_t by0 = std::max(ds.scissor[1], static_cast<int32_t>(std::floor(minY)));
            const int32_t bx1 = std::min(ds.scissor[2], static_cast<int32_t>(std::ceil(maxX)));
            const int32_t by1 = std::min(ds.scissor[3], static_cast<int32_t>(std::ceil(maxY)));
            cmdBox[0] = std::min(cmdBox[0], bx0);
            cmdBox[1] = std::min(cmdBox[1], by0);
            cmdBox[2] = std::max(cmdBox[2], bx1);
            cmdBox[3] = std::max(cmdBox[3], by1);
            if (bx0 <= bx1 && by0 <= by1)
            {
                drawBox[0] = std::min(drawBox[0], bx0);
                drawBox[1] = std::min(drawBox[1], by0);
                drawBox[2] = std::max(drawBox[2], bx1);
                drawBox[3] = std::max(drawBox[3], by1);
            }
        }
        const bool anyDrawn = drawBox[0] <= drawBox[2];

        // growBox() as record() calls it per triangle. Left grown when the run falls back below: record() then grows
        // it no further, and the box only ever covers pixels these triangles draw.
        if (anyDrawn)
        {
            growBox(static_cast<float>(drawBox[0]), static_cast<float>(drawBox[1]), static_cast<float>(drawBox[2]),
                    static_cast<float>(drawBox[3]), ds);
            ensureFresh(mem, color, drawBox[0], drawBox[1], drawBox[2], drawBox[3], "draw");
            if (depth >= 0)
                ensureFresh(mem, depth, drawBox[0], drawBox[1], drawBox[2], drawBox[3], "draw-depth");
        }
        if (depth >= 0 && ds.depthWrite)
            writerDepthWrites = true;
        // A refresh may have replayed the commands or moved a generation: then the one-by-one path decides.
        const bool texOk = !textured || (fastTex->checkedAt == genCounter &&
                                         !(writerHasBox && (currentWriterPages() & fastTex->pages).any()));
        if (!fastNow() || !texOk)
            return false;
        if (textured)
        {
            fastTex->lastUse = ++useCounter;
            stats.texHits += count;
        }
        if (anyDrawn)
        {
            markGpuDirty(color, drawBox[0], drawBox[1], drawBox[2], drawBox[3]);
            if (depth >= 0 && ds.depthWrite)
                markGpuDirty(depth, drawBox[0], drawBox[1], drawBox[2], drawBox[3]);
        }
        verts.insert(verts.end(), runVerts.begin(), runVerts.end());
        Command &last = cmds.back();
        last.count += count * 3u;
        last.box[0] = std::min(last.box[0], cmdBox[0]);
        last.box[1] = std::min(last.box[1], cmdBox[1]);
        last.box[2] = std::max(last.box[2], cmdBox[2]);
        last.box[3] = std::max(last.box[3], cmdBox[3]);
        stats.prims += count;
        return true;
    }

    // A skinPersp record whose first triangle record() just took (PS2X_GPU_SKIN_SHADER): when that left the fast
    // state in place, the whole strip becomes a draw of the skinning pass's vertices, computed on the GPU at replay
    // (Replayer::skinPass). The checks record() makes per triangle run once over a box that holds every vertex
    // (gs_skin.h screenBounds), as recordRun() does over its run's box. False changes nothing but the box and
    // freshness work: the caller then records the rest on the CPU.
    bool recordSkinned(GSLocalMemory &mem, const GSPrimitiveBatch &batch, const uint8_t *rec, size_t bytes, uint32_t tris,
                       const float sb[4])
    {
        const GSDrawState &st = batch.state;
        auto fastNow = [&]
        {
            return fastValid && !hostTransferActive && genCounter == fastGen && clutGen == fastClutGen &&
                   fastDs.surface == writerColor && fastDs.depth == writerDepth && transferDirty.none() &&
                   !cmds.empty() && fastCmdIndex == cmds.size() - 1u && cmds.back().type == Command::Type::Draw &&
                   !cmds.back().skin && cmds.back().count >= 3u && cmds.back().first + cmds.back().count == verts.size() &&
                   pendingFirst == kNoPending;
        };
        const bool fetch = g_fbFetch.load(std::memory_order_relaxed);
        if (tris == 0u || g_dumpFbp >= 0 || g_dumping.load(std::memory_order_relaxed) || !syncHook || !fastNow() ||
            (fastDs.accurate && !fetch) || fastDs.afail != 0 || fastDs.topology != 0)
            return false;
        const GSContext &ctx = st.context;
        if (((ctx.test >> 17) & 3u) == 0u || st.prim.type != GS_PRIM_TRISTRIP || (st.prim.tme && st.prim.fst))
            return false;
        const bool textured = st.prim.tme;
        if (textured && (!fastTex || fastTex->decodedW < st.textureWidth || fastTex->decodedH < st.textureHeight))
            return false;
        const DrawState ds = fastDs;
        const uint32_t ofxI = ctx.xyoffset.ofx >> 4, ofyI = ctx.xyoffset.ofy >> 4;
        const float ofx = static_cast<float>(ofxI), ofy = static_cast<float>(ofyI);
        // As recordRun's per-triangle boxes (x - ofx + 0.5, floor / ceil), a pixel wider for the GPU's rounding.
        const int32_t bx0 = std::max(ds.scissor[0], static_cast<int32_t>(std::floor(sb[0] - ofx + 0.5f)) - 1);
        const int32_t by0 = std::max(ds.scissor[1], static_cast<int32_t>(std::floor(sb[1] - ofy + 0.5f)) - 1);
        const int32_t bx1 = std::min(ds.scissor[2], static_cast<int32_t>(std::ceil(sb[2] - ofx + 0.5f)) + 1);
        const int32_t by1 = std::min(ds.scissor[3], static_cast<int32_t>(std::ceil(sb[3] - ofy + 0.5f)) + 1);
        const bool anyDrawn = bx0 <= bx1 && by0 <= by1;
        const int32_t color = ds.surface, depth = ds.depth;
        if (anyDrawn)
        {
            growBox(static_cast<float>(bx0), static_cast<float>(by0), static_cast<float>(bx1), static_cast<float>(by1), ds);
            ensureFresh(mem, color, bx0, by0, bx1, by1, "draw");
            if (depth >= 0)
                ensureFresh(mem, depth, bx0, by0, bx1, by1, "draw-depth");
        }
        if (depth >= 0 && ds.depthWrite)
            writerDepthWrites = true;
        const bool texOk = !textured || (fastTex->checkedAt == genCounter &&
                                         !(writerHasBox && (currentWriterPages() & fastTex->pages).any()));
        if (!fastNow() || !texOk)
            return false;
        if (textured)
        {
            fastTex->lastUse = ++useCounter;
            stats.texHits += tris;
        }
        if (anyDrawn)
        {
            markGpuDirty(color, bx0, by0, bx1, by1);
            if (depth >= 0 && ds.depthWrite)
                markGpuDirty(depth, bx0, by0, bx1, by1);
        }
        const uint32_t first = static_cast<uint32_t>(skinSlots.size() / 2u);
        const uint32_t added = ps2x::skin::appendGpu(rec, bytes, ofxI, ofyI, skinData, skinSlots);
        if (added != 3u * tris) // appendGpu added nothing
            return false;
        static const bool check = [] { const char *e = std::getenv("PS2X_GPU_SKIN_SHADER_CHECK"); return e && *e == '1'; }();
        if (check)
        {
            static thread_local std::vector<uint8_t> scratch(16384), packet;
            static thread_local std::vector<float> xyw;
#if !defined(__EMSCRIPTEN__)
            const unsigned int control = _mm_getcsr();
            _mm_setcsr(control | _MM_ROUND_TOWARD_ZERO | 0x8040u);
#endif
            ps2x::skin::decodeRecord(rec, bytes, scratch.data(), packet, &xyw);
#if !defined(__EMSCRIPTEN__)
            _mm_setcsr(control);
#endif
            uint32_t tri = 0u;
            GSPackedState s0{};
            s0.type = GS_PRIM_TRISTRIP;
            s0.keepZ = gsKeepZFraction();
            const uint8_t regs[3] = {2u, 1u, 4u};
            gsDecodePacked(s0, packet.data(), regs, 3u, static_cast<uint32_t>(packet.size() / 48u), [&](const GSVertex *in)
            {
                GSVertex v3[3] = {in[0], in[1], in[2]};
                if (!xyw.empty())
                    skinUnwrap(v3, xyw.data(), tri); // the shader draws a triangle behind the camera as it is
                ++tri;
                for (int k = 0; k < 3; ++k)
                {
                    const GSVertex &v = v3[k];
                    skinExpect.push_back(GpuVertex{v.x - ofx + 0.5f, v.y - ofy + 0.5f, static_cast<float>(v.z), v.r, v.g, v.b,
                                                   v.a, v.s, v.t, v.q, v.fog, {}});
                }
            });
        }
        // The first triangle is drawn by the pass with the rest: take it out of the draw record() put it in.
        {
            Command &last = cmds.back();
            last.count -= 3u;
            verts.resize(verts.size() - 3u);
            if (last.count == 0u)
            {
                cmds.pop_back();
                --stats.draws;
            }
        }
        fastCmdIndex = SIZE_MAX;
        openTris.clear();
        openTrisOk = false;
        stats.prims += tris;
        ++skinStats.records;
        skinStats.slots += added;
        if (!cmds.empty() && cmds.back().type == Command::Type::Draw && cmds.back().skin &&
            cmds.back().first + cmds.back().count == first && std::memcmp(&cmds.back().draw, &ds, sizeof(ds)) == 0 &&
            (!ds.accurate || fetch))
        {
            Command &last = cmds.back();
            last.count += added;
            last.box[0] = std::min(last.box[0], bx0);
            last.box[1] = std::min(last.box[1], by0);
            last.box[2] = std::max(last.box[2], bx1);
            last.box[3] = std::max(last.box[3], by1);
            return true;
        }
        Command c;
        c.type = Command::Type::Draw;
        c.draw = ds;
        c.first = first;
        c.count = added;
        c.skin = true;
        c.box[0] = bx0;
        c.box[1] = by0;
        c.box[2] = bx1;
        c.box[3] = by1;
        cmds.push_back(std::move(c));
        lastDrawMergeable = true;
        ++stats.draws;
        ++skinStats.draws;
        return true;
    }
    struct SkinStats
    {
        uint64_t records = 0u, slots = 0u, draws = 0u;
    } skinStats;

    void pushQuad(GpuVertex base, float x0, float y0, float x1, float y1, float s0, float t0, float s1, float t1)
    {
        auto corner = [&](float x, float y, float s, float t)
        {
            GpuVertex v = base;
            v.x = x;
            v.y = y;
            v.s = s;
            v.t = t;
            verts.push_back(v);
        };
        corner(x0, y0, s0, t0);
        corner(x1, y0, s1, t0);
        corner(x0, y1, s0, t1);
        corner(x1, y0, s1, t0);
        corner(x1, y1, s1, t1);
        corner(x0, y1, s0, t1);
    }

    // Surface shown by a frame GSLocalMemory::Present() produced, if it maps to exactly one.
    bool choosePresentSurface(GSLocalMemory &mem, const GSPresentationRequest &request, const PresentationFrame &frame,
                              int32_t &outSurface, uint32_t &outX, uint32_t &outY, bool refresh = true)
    {
        const bool tracing = trace();
        if (tracing)
            std::fprintf(stderr, "[gs:gpu:trace] present pmode=0x%llx dispfb1=0x%llx display1=0x%llx dispfb2=0x%llx display2=0x%llx "
                                 "frame=%ux%u src=%u disp=%u preferred=%d\n",
                         (unsigned long long)request.pmode, (unsigned long long)request.dispfb1, (unsigned long long)request.display1,
                         (unsigned long long)request.dispfb2, (unsigned long long)request.display2, frame.width, frame.height,
                         frame.sourceFbp, frame.displayFbp, frame.usedPreferred ? 1 : 0);
        std::snprintf(lastPresent, sizeof(lastPresent),
                      "pmode=0x%llx display1=0x%llx display2=0x%llx dispfb1=0x%llx dispfb2=0x%llx frame=%ux%u src=%u disp=%u preferred=%d pref=(fbp=%u fbw=%u psm=0x%x dest=%u)",
                      (unsigned long long)request.pmode, (unsigned long long)request.display1, (unsigned long long)request.display2,
                      (unsigned long long)request.dispfb1, (unsigned long long)request.dispfb2,
                      frame.width, frame.height, frame.sourceFbp, frame.displayFbp, frame.usedPreferred ? 1 : 0,
                      request.preferredSource.fbp, request.preferredSource.fbw, request.preferredSource.psm, request.preferredDestFbp);
        if (frame.width == 0u || frame.height == 0u || frame.usedPreferred) // pixels may be left out (PresentGeometry)
            return false;
        const bool crt1 = (request.pmode & 1u) != 0u;
        const bool crt2 = (request.pmode & 2u) != 0u;
        GSFrameReg df1 = decodeDisplayFrame(request.dispfb1);
        GSFrameReg df2 = decodeDisplayFrame(request.dispfb2);
        const bool valid1 = crt1 && hasDisplaySetup(request.display1, df1);
        const bool valid2 = crt2 && hasDisplaySetup(request.display2, df2);
        if (!valid1 && !valid2)
            return false;
        // Both circuits reading the same frame merge to that frame. Circuits reading the same
        // buffer at different origins (one-line offset anti-flicker merge) show circuit 1:
        // the per-pixel alpha merge is not done on the GPU yet.
        if (valid1 && valid2)
        {
            const uint64_t bufferMask = 0xFFFFFFFFull; // FBP, FBW, PSM; DBX/DBY are above bit 32
            if ((request.dispfb1 & bufferMask) != (request.dispfb2 & bufferMask) ||
                ((request.display1 ^ request.display2) & (0xFFFull << 32)) != 0u) // same DW; DH may differ by the offset line
                return false;
            ++stats.presentsMergedAsCircuit1;
        }
        const uint64_t dispfb = valid1 ? request.dispfb1 : request.dispfb2;
        GSFrameReg df = valid1 ? df1 : df2;
        (void)df2;
        uint32_t ox = static_cast<uint32_t>((dispfb >> 32) & 0x7FFu);
        uint32_t oy = static_cast<uint32_t>((dispfb >> 43) & 0x7FFu);
        if (frame.sourceFbp != df.fbp)
        {
            bool found = false;
            for (const GSFrameReg &candidate : request.contextFrames)
                if (candidate.fbp == frame.sourceFbp)
                {
                    df = candidate;
                    ox = oy = 0u;
                    found = true;
                    break;
                }
            if (!found)
                return false;
        }
        const uint8_t low = df.psm & 0x0Fu;
        if (df.psm > 10u || (low != 0u && low != 1u && low != 2u && low != 10u))
            return false;
        const uint32_t fbw = df.fbw ? df.fbw : 10u;
        if (ox + frame.width > fbw * 64u || oy + frame.height > kSurfaceHeight)
            return false;
        outSurface = surfaceFor(mem, false, GSInternal::framePageBaseToBlock(df.fbp), fbw, df.psm);
        if (refresh)
            ensureFresh(mem, outSurface, static_cast<int32_t>(ox), static_cast<int32_t>(oy),
                    static_cast<int32_t>(ox + frame.width) - 1, static_cast<int32_t>(oy + frame.height) - 1, "present");
        outX = ox;
        outY = oy;
        return true;
    }
};

// ============================================================================================
// Host side (GL thread).
// ============================================================================================
namespace
{
    const char *kVertexShader = R"(#version 300 es
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aColor;
layout(location = 2) in vec3 aSTQ;
layout(location = 3) in float aFog;
uniform vec4 uF[3];
out vec4 vColor;
flat out vec4 vColorFlat;
out vec3 vSTQ;
out float vFog;
out float vZ;
void main()
{
    // Render-target row 0 is GS y = 0 (window y = 0).
    vec2 rt = uF[2].xy;
#ifdef VERTEX_DEPTH
    gl_Position = vec4(aPos.x / rt.x * 2.0 - 1.0, aPos.y / rt.y * 2.0 - 1.0, clamp(aPos.z * uF[0].w, 0.0, 1.0) * 2.0 - 1.0, 1.0);
#else
    gl_Position = vec4(aPos.x / rt.x * 2.0 - 1.0, aPos.y / rt.y * 2.0 - 1.0, 0.0, 1.0);
#endif
    vColor = aColor;
    vColorFlat = aColor;
    vSTQ = aSTQ;
    vFog = aFog;
    vZ = aPos.z;
}
)";

    // The skinning pass (PS2X_GPU_SKIN_SHADER): skinPersp (gs_skin.h) for one triangle corner per vertex, captured
    // by transform feedback as a GpuVertex (position, RGBA bytes, STQ, fog byte) into Replayer::skinVbo. uSkinSlots
    // holds per corner the texel of its strip vertex and of its record's header in uSkinData (gs_skin.h appendGpu).
    // The arithmetic is the C++ version's without its VU rounding: positions agree to about 1/16 pixel.
    const char *kSkinVertexShader = R"(#version 300 es
precision highp float;
precision highp int;
precision highp usampler2D;
uniform usampler2D uSkinData;
uniform usampler2D uSkinSlots;
out vec3 oPos;
flat out uint oCol;
out vec3 oSTQ;
flat out uint oFog;
uvec4 D(int i) { return texelFetch(uSkinData, ivec2(i & 2047, i >> 11), 0); }
vec4 F(int i) { return uintBitsToFloat(D(i)); }
float daz(uint b) { return (b & 0x7F800000u) == 0u ? 0.0 : uintBitsToFloat(b); }
int ftoi4(float f) { return int(clamp(f * 16.0, -2147483648.0, 2147483520.0)); }
void main()
{
    uvec2 slot = texelFetch(uSkinSlots, ivec2(gl_VertexID & 2047, gl_VertexID >> 11), 0).xy;
    int v = int(slot.x), h = int(slot.y);
    uvec4 misc = D(h + 7);
    int pal = int(misc.z);
    vec4 P = F(v), UV = F(v + 1);
    vec4 C = vec4(ivec4(D(v + 2)));
    vec4 N = vec4(ivec4(D(v + 3))) * 0.0078125;
    uvec4 wb = D(v + 4);
    vec4 W = vec4(daz(wb.x), daz(wb.y), daz(wb.z), daz(wb.w));
    ivec4 b = pal + ivec4((696u + (wb & 0xFFFFu)) & 0x3FFu);
    vec4 M[4];
    for (int r = 0; r < 4; ++r)
        M[r] = ((F(b.x + r) * W.x + F(b.y + r) * W.y) + F(b.z + r) * W.z) + F(b.w + r) * W.w;
    vec3 p = ((M[3].xyz + M[0].xyz * P.x) + M[1].xyz * P.y) + M[2].xyz * P.z;
    vec3 n = (M[0].xyz * N.x + M[1].xyz * N.y) + M[2].xyz * N.z;
    for (int l = 0; l < int(misc.y); ++l)
    {
        vec4 lc = F(h + 8 + 2 * l);
        if (floatBitsToUint(lc.w) == 2u)
            C.xyz += lc.xyz;
        else
            C.xyz += lc.xyz * max(dot(n, F(h + 9 + 2 * l).xyz), 0.0);
    }
    vec4 col = min(C, vec4(255.0)) * F(h + 6);
    vec4 r28 = F(h), r29 = F(h + 1), r30 = F(h + 2), r31 = F(h + 3), r2 = F(h + 4), c14 = F(h + 5);
    float cx = ((r31.x + r28.x * p.x) + r29.x * p.y) + r30.x * p.z;
    float cy = ((r31.y + r28.y * p.x) + r29.y * p.y) + r30.y * p.z;
    float cz = r31.z + r30.z * p.z;
    float cw = ((r31.w + r28.w * p.x) + r29.w * p.y) + r30.w * p.z;
    float q;
    int fog = 0;
    float zIn;
    if (misc.x == 548u)
    {
        float k = c14.z;
        float kw = cw * k;
        q = k / kw;
        float offW = c14.w * k;
        fog = ftoi4(min(max(kw, offW), 255.0 + offW) - offW);
        zIn = cz * q + r2.z;
    }
    else if (misc.x == 698u)
    {
        q = 1.0 / cw;
        fog = ftoi4(max(min((0.0 - c14.w * c14.z) + cw * c14.z, 255.0), r2.w));
        zIn = r2.z + r31.z * q;
    }
    else
    {
        q = 1.0 / cw;
        zIn = cz * q + r2.z;
    }
    // X and Y in 12.4 as the packet has them; 698 unwrapped (the GPU clips what the program would have).
    float fx = float(ftoi4(cx * q + r2.x)), fy = float(ftoi4(cy * q + r2.y));
    if (misc.x != 698u)
    {
        fx = float(uint(int(fx)) & 0xFFFFu);
        fy = float(uint(int(fy)) & 0xFFFFu);
    }
    // XYZF2's Z: 24 integer bits, or with ZSTEP 16 (gsKeepZFraction) the 28 bits with their fraction.
    uint iz = uint(ftoi4(zIn));
    float z = ZSTEP > 1.0 ? float(iz & 0x0FFFFFFFu) / 16.0 : float((iz >> 4) & 0xFFFFFFu);
    oPos = vec3(fx / 16.0 - float(misc.w & 0xFFFFu) + 0.5, fy / 16.0 - float(misc.w >> 16) + 0.5, z);
    uvec4 ci = uvec4(ivec4(col)) & 0xFFu;
    oCol = ci.x | (ci.y << 8) | (ci.z << 16) | (ci.w << 24);
    oSTQ = vec3(UV.x * q, UV.y * q, q == 0.0 ? 1.0 : q);
    oFog = (uint(fog) >> 4) & 0xFFu;
    gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}
)";
    const char *kSkinFragmentShader = R"(#version 300 es
precision mediump float;
out vec4 oColor;
void main() { oColor = vec4(0.0); }
)";

    // uI[0] = (texW, texH, linear, spriteFstRound)   uI[1] = (wrapU, wrapV, tme, fst)
    // uI[2] = (minU, maxU, minV, maxV)               uI[3] = (tfx, tcc, iip, fge)
    // uI[4] = (atst or -1, aref, alphaPass, pabe)    uI[5] = (csMode, outAlphaMode, fba, ct16)
    // uI[6] = (pabeAlpha, negativeCs, quantize16, accurate)
    // uI[7] = (A or -1 when ABE is off, B, C, D)    uI[8] = (FIX, FBMSK bits, DATE | DATM << 1, ct24)
    // uI[9] = (DIMX low, DIMX high, DTHE on a 16-bit target,
    //         bit 0: DTHE only where a blend leaves the source colour, bit 1: keep 8 bits on a 16-bit target)
    // uF[0] = (kConst, kF, fix/128, depthScale)      uF[1] = (fog rgb, K or surface texture y)
    // uF[2] = (rtW, rtH, texture is a render target, mip setup or surface texture x)
    const char *kFragmentShader = R"(#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
#if !defined(NO_DEPTH) && !defined(VERTEX_DEPTH)
// The GS truncates interpolated Z (to 1/16 when PS2X_GS_ZFRAC keeps Z's fraction bits).
#define WRITE_DEPTH gl_FragDepth = clamp(floor(vZ * ZSTEP + 0.001) / ZSTEP * uF[0].w, 0.0, 1.0)
#else
#define WRITE_DEPTH
#endif
uniform sampler2D uTex;
uniform sampler2D uDst;
#ifdef PALETTE
uniform sampler2D uClut; // 256 x 1: the colours of the indexes uTex holds (in red)
#endif
ivec2 gSub = ivec2(0); // where inside its SCALE x SCALE block a render-target texel is read (nearest sampling)
uniform ivec4 uI[10];
uniform vec4 uF[3];
in vec4 vColor;
flat in vec4 vColorFlat;
in vec3 vSTQ;
in float vFog;
in float vZ;
out vec4 oColor;

// DTHE: the signed 3-bit DIMX cell for this pixel, added after blending and before the 5-bit cut.
ivec3 dither(ivec3 rgb, bool on)
{
    if (!on) return rgb;
    ivec2 p = (ivec2(gl_FragCoord.xy) / SCALE) & 3;
    int at = (p.y * 4 + p.x) * 4;
    int d = (at < 32 ? uI[9].x >> at : uI[9].y >> (at - 32)) & 7;
    return clamp(rgb + (d >= 4 ? d - 8 : d), 0, 255);
}

int wrapCoord(int c, int size, int mode, int mn, int mx)
{
    if (mode == 0) return c & (size - 1);
    if (mode == 1) return clamp(c, 0, size - 1);
    if (mode == 2) return min(max(c, mn), mx);
    return (c & mn) | mx;
}

ivec4 fetchTexel(int u, int v)
{
    ivec2 size = uI[0].xy;
    u = clamp(wrapCoord(u, size.x, uI[1].x, uI[2].x, uI[2].y), 0, size.x - 1);
    v = clamp(wrapCoord(v, size.y, uI[1].y, uI[2].z, uI[2].w), 0, size.y - 1);
    ivec2 at = ivec2(u, v);
#ifdef HD_TEX
    at = at * SCALE + gSub; // stored at SCALE texels per texel, like a render target
#endif
    if (uF[2].z > 0.5) // a render target: the texture may start inside it, at (uF[2].w, uF[1].w)
        at = (at + ivec2(int(uF[2].w), int(uF[1].w))) * SCALE + gSub;
#ifdef PALETTE
    ivec4 t = ivec4(texelFetch(uClut, ivec2(int(texelFetch(uTex, at, 0).r * 255.0 + 0.5), 0), 0) * 255.0 + 0.5);
#else
    ivec4 t = ivec4(texelFetch(uTex, at, 0) * 255.0 + 0.5);
#endif
    if (uF[2].z > 0.5) // a render target: alpha stored as min(A, 128) / 128
        t.a = (t.a * 128 + 127) / 255;
    return t;
}

#ifdef HD_TEX
// Texel (hu, hv) of a texture stored at SCALE texels per texel.
ivec4 fetchFine(int hu, int hv)
{
    ivec2 h = ivec2(hu, hv);
    ivec2 t = ivec2(floor(vec2(h) / float(SCALE)));
    gSub = h - t * SCALE;
    return fetchTexel(t.x, t.y);
}
#endif

bool alphaPasses(int a)
{
    int atst = uI[4].x;
    int aref = uI[4].y;
    if (atst < 0 || atst == 1) return true;
    if (atst == 0) return false;
    if (atst == 2) return a < aref;
    if (atst == 3) return a <= aref;
    if (atst == 4) return a == aref;
    if (atst == 5) return a >= aref;
    if (atst == 6) return a > aref;
    return a != aref;
}

void main()
{
    ivec4 c = uI[3].z != 0 ? ivec4(clamp(floor(vColor + 0.001), 0.0, 255.0)) : ivec4(vColorFlat + 0.5);
    if (uI[1].z != 0)
    {
        ivec2 size = uI[0].xy;
        float uf;
        float vf;
        if (uI[1].w != 0)
        {
            float r = uI[0].w != 0 ? 0.5 : 0.0;
            uf = clamp(floor(vSTQ.x + r), 0.0, 65535.0) / 16.0;
            vf = clamp(floor(vSTQ.y + r), 0.0, 65535.0) / 16.0;
        }
        else
        {
            float q = abs(vSTQ.z) > 1e-8 ? vSTQ.z : 1.0;
            uf = vSTQ.x / q * float(size.x);
            vf = vSTQ.y / q * float(size.y);
        }
        ivec4 t;
#ifdef HW_FILTER
#ifdef MIPMAP
        // uF[2].w = levels + 8 * L + 32 * LCM, uF[1].w = K: the LOD comes from Q, not from derivatives.
        int mip = int(uF[2].w);
        float lod = (mip & 32) != 0 ? uF[1].w : -log2(max(abs(vSTQ.z), 1e-20)) * float(1 << ((mip >> 3) & 3)) + uF[1].w;
        t = ivec4(textureLod(uTex, vec2(uf, vf) / vec2(size), clamp(lod, 0.0, float(mip & 7))) * 255.0 + 0.5);
#else
        t = ivec4(texture(uTex, vec2(uf, vf) / vec2(size)) * 255.0 + 0.5);
#endif
#else
        if (uI[0].z == 0)
        {
            gSub = ivec2(fract(vec2(uf, vf)) * float(SCALE));
            t = fetchTexel(int(uf), int(vf));
        }
        else
        {
#ifdef HD_TEX
            float su = uf * float(SCALE) - 0.5; // bilinear between the fine texels
            float sv = vf * float(SCALE) - 0.5;
#define fetchTexel fetchFine
#else
            float su = uf - 0.5;
            float sv = vf - 0.5;
#endif
            float fu = floor(su);
            float fv = floor(sv);
            int u0 = int(fu);
            int v0 = int(fv);
            vec2 fr = vec2(su - fu, sv - fv);
            vec4 c00 = vec4(fetchTexel(u0, v0));
            vec4 c10 = vec4(fetchTexel(u0 + 1, v0));
            vec4 c01 = vec4(fetchTexel(u0, v0 + 1));
            vec4 c11 = vec4(fetchTexel(u0 + 1, v0 + 1));
#undef fetchTexel
            vec4 top = c00 + (c10 - c00) * fr.x;
            vec4 bot = c01 + (c11 - c01) * fr.x;
            t = ivec4(clamp(floor(top + (bot - top) * fr.y + 0.5), 0.0, 255.0));
        }
#endif
        int tfx = uI[3].x;
        bool tcc = uI[3].y != 0;
        ivec4 o;
        if (tfx == 0)
        {
            o.rgb = min((t.rgb * c.rgb) >> 7, ivec3(255));
            o.a = tcc ? min((t.a * c.a) >> 7, 255) : c.a;
        }
        else if (tfx == 1)
        {
            o.rgb = t.rgb;
            o.a = tcc ? t.a : c.a;
        }
        else if (tfx == 2)
        {
            o.rgb = min(((t.rgb * c.rgb) >> 7) + c.a, ivec3(255));
            o.a = tcc ? min(t.a + c.a, 255) : c.a;
        }
        else
        {
            o.rgb = min(((t.rgb * c.rgb) >> 7) + c.a, ivec3(255));
            o.a = tcc ? t.a : c.a;
        }
        c = o;
    }

    bool pass = alphaPasses(c.a);
    if (uI[4].z == 0 ? !pass : pass) discard;

    if (uI[3].w != 0)
    {
        int f = int(clamp(floor(vFog + 0.001), 0.0, 255.0));
        ivec3 fc = ivec3(uF[1].xyz);
        c.rgb = ((f * c.rgb) >> 8) + (((255 - f) * fc) >> 8);
    }

    // @blend (the compositor splits main() here)
    if (uI[6].w != 0)
    {
        // WritePixel() against the destination copy, in integers.
        ivec4 d = ivec4(texelFetch(uDst, ivec2(gl_FragCoord.xy), 0) * 255.0 + 0.5);
        bool ct16 = uI[5].w != 0;
        bool ct24 = uI[8].w != 0;
        int da = ct24 ? 128 : (ct16 ? (d.a >= 128 ? 128 : 0) : (d.a * 128 + 127) / 255);
        if ((uI[8].z & 1) != 0 && ((da >= 128) != ((uI[8].z & 2) != 0))) discard; // DATE
        ivec3 rgb = c.rgb;
        bool layerCut = (uI[9].w & 4) != 0;
        if (uI[7].x >= 0 && !(uI[4].w != 0 && c.a < 128))
        {
            int cf = uI[7].z == 0 ? c.a : (uI[7].z == 1 ? da : uI[8].x);
            ivec3 sel[3] = ivec3[3](c.rgb, d.rgb, ivec3(0));
            ivec3 A = sel[min(uI[7].x, 2)];
            ivec3 B = sel[min(uI[7].y, 2)];
            ivec3 D = sel[min(uI[7].w, 2)];
            ivec3 t = (A - B) * cf >> 7;
            if (layerCut) t = (dither(clamp(t, ivec3(0), ivec3(255)), uI[9].z != 0) >> 3) << 3;
            rgb = clamp(t + D, ivec3(0), ivec3(255));
        }
        else
            layerCut = false;
        if (!layerCut) rgb = dither(rgb, uI[9].z != 0 || ((uI[9].w & 1) != 0 && rgb == c.rgb));
        int aw = c.a;
        if (uI[5].z != 0) aw = aw | 128;
        uint px = uint(rgb.r) | (uint(rgb.g) << 8) | (uint(rgb.b) << 16) | (uint(aw & 255) << 24);
        uint dpx = uint(d.r) | (uint(d.g) << 8) | (uint(d.b) << 16) | (uint(da) << 24);
        uint m = uint(uI[8].y);
        px = (px & ~m) | (dpx & m);
        ivec4 o = ivec4(int(px & 255u), int((px >> 8) & 255u), int((px >> 16) & 255u), int(px >> 24));
        float ao;
        if (ct16)
        {
            if ((uI[9].w & 6) == 0) o.rgb = o.rgb & ivec3(~7);
            ao = o.a >= 128 ? 1.0 : 0.0;
        }
        else
        {
            ao = float(min(o.a, 128)) / 128.0;
        }
        oColor = vec4(vec3(o.rgb) / 255.0, ao);
        WRITE_DEPTH;
        return;
    }

    vec3 cs = vec3(c.rgb);
    float as = float(c.a);
    bool pabeOff = uI[4].w != 0 && c.a < 128;
    if (uI[5].x != 0 && !pabeOff)
    {
        float f = uI[5].x == 1 ? as / 128.0 : uF[0].z;
        float coef = uF[0].x + uF[0].y * f;
        coef = uI[6].y != 0 ? -coef : max(coef, 0.0);
        cs = min(cs * coef, vec3(255.0));
    }
    if (uI[6].z != 0 && (uI[9].w & 2) == 0) cs = floor(vec3(dither(ivec3(cs), uI[9].z != 0)) / 8.0) * 8.0;

    int aw = c.a;
    if (uI[5].z != 0) aw = aw | 128;
    float ao;
    if (uI[5].y == 1) ao = min(as, 128.0) / 128.0;
    else if (uI[5].w != 0) ao = aw >= 128 ? 1.0 : 0.0;
    else ao = float(min(aw, 128)) / 128.0;
    if (pabeOff && uI[6].x >= 0) ao = float(uI[6].x);

    oColor = vec4(cs / 255.0, ao);
    WRITE_DEPTH;
}
)";

    // Sprite-run compositor (PS2X_GS_COMPOSITE, default 1). A long run of overlapping sprites drawn with shader blending
    // (the black smoke: ~2,000 faint 64x64 sprites stretched over a third of the screen, 150 layers deep) costs one
    // framebuffer read-modify-write per layer and pixel. The compositor bins the run's sprites into tiles and draws each
    // covered pixel once, applying the run's layers in order in registers: the same main() per layer, so the same
    // integer blending, dither and alpha test. Depth is only tested (runs that write depth are left alone).
    static constexpr int kCompositeTile = 16;
    static constexpr const char *kCompositeMain = R"(
layout(local_size_x = COMP_TILE, local_size_y = COMP_TILE) in; // one GS pixel per invocation, one tile per group
layout(rgba8, binding = 0) writeonly uniform highp image2D uOut;
uniform highp sampler2D uCur;     // the target's pixels before the run (each invocation reads only its own)
layout(std430, binding = 1) readonly buffer CompTiles { ivec2 uTiles[]; }; // per tile: first list entry, count
layout(std430, binding = 2) readonly buffer CompList { uint uList[]; }; // per tile, in draw order: sprite indices
// Per sprite: (x0, y0, x1, y1), (s0, t0, ds/dx, dt/dy), (rgba8, z bits, fog, 0).
layout(std430, binding = 3) readonly buffer CompSprites { uvec4 uSprites[]; };
uniform highp sampler2D uCompZ;   // the depth surface (COMP_DEPTH)
uniform ivec4 uComp;              // box x0, y0 (the tile origin), unused, colour mask bits
uniform ivec2 uBoxEnd;            // box x1, y1 (inclusive)
#define KK (SCALE * SCALE)
#ifdef COMP_DEPTH
float fragmentDepth(float z)
{
#ifdef VERTEX_DEPTH
    return (clamp(z * uF[0].w, 0.0, 1.0) * 2.0 - 1.0) * 0.5 + 0.5;
#else
    return clamp(floor(z * ZSTEP + 0.001) / ZSTEP * uF[0].w, 0.0, 1.0);
#endif
}
bool depthPasses(float zs, float zd)
{
#if COMP_DEPTH == 1
    return false;
#elif COMP_DEPTH == 2
    return zs < zd;
#elif COMP_DEPTH == 3
    return zs == zd;
#elif COMP_DEPTH == 4
    return zs <= zd;
#elif COMP_DEPTH == 5
    return zs > zd;
#elif COMP_DEPTH == 6
    return zs != zd;
#elif COMP_DEPTH == 7
    return zs >= zd;
#else
    return true;
#endif
}
#endif
void main()
{
    ivec2 tile = ivec2(gl_WorkGroupID.xy);
    ivec2 hdr = uTiles[tile.y * int(gl_NumWorkGroups.x) + tile.x];
    ivec2 gp = uComp.xy + tile * COMP_TILE + ivec2(gl_LocalInvocationID.xy);
    if (hdr.y == 0 || gp.x > uBoxEnd.x || gp.y > uBoxEnd.y) return;
    ivec4 dst[KK];
    ivec4 keep[KK];
    float zd[KK];
    for (int k = 0; k < KK; ++k)
    {
        ivec2 q = gp * SCALE + ivec2(k % SCALE, k / SCALE);
        dst[k] = ivec4(texelFetch(uCur, q, 0) * 255.0 + 0.5);
        keep[k] = dst[k];
#ifdef COMP_DEPTH
        zd[k] = texelFetch(uCompZ, q, 0).r;
#else
        zd[k] = 0.0;
#endif
    }
    const bvec4 m = bvec4((COMP_MASK & 1) != 0, (COMP_MASK & 2) != 0, (COMP_MASK & 4) != 0, (COMP_MASK & 8) != 0);
    const bool maskAll = COMP_MASK == 15;
    {
        ivec2 q = gp & 3;
        int at = (q.y * 4 + q.x) * 4;
        int d = (at < 32 ? uI[9].x >> at : uI[9].y >> (at - 32)) & 7;
        gDither = d >= 4 ? d - 8 : d;
    }
    // The SCALE x SCALE pixels of a GS pixel see the same layers and the same dither, so once their colours agree
    // (dense smoke soon makes them) a layer that reaches all of them is blended once.
    bool same = true;
    for (int k = 1; k < KK; ++k)
        same = same && dst[k] == dst[0];
    const uint kAll = (1u << uint(KK)) - 1u;
    // Texture, colour, alpha test and fog are worked out once per GS pixel (at its centre, where SCALE 1 samples);
    // the depth test and the blend run for each of its SCALE x SCALE pixels.
    vec2 p = vec2(gp) + 0.5;
    gFragCoord = vec4(vec2(gp * SCALE) + 0.5, 0.0, 1.0);
    int end = hdr.x + hdr.y;
#if SCALE == 1
    // Each sprite's record is loaded one sprite ahead, so the loads overlap the shading of the previous one (at
    // larger scales the extra registers cost more than that saves).
    int sp = int(uList[hdr.x]) * 3;
    uvec4 n0 = uSprites[sp], n1 = uSprites[sp + 1], n2 = uSprites[sp + 2];
#else
    uint next = uList[hdr.x]; // the next sprite's index, loaded one ahead
#endif
    for (int at = hdr.x; at < end; ++at)
    {
#if SCALE == 1
        vec4 r = uintBitsToFloat(n0);
        uvec4 e1 = n1, a = n2;
        int nsp = int(uList[min(at + 1, end - 1)]) * 3;
        n0 = uSprites[nsp];
        n1 = uSprites[nsp + 1];
        n2 = uSprites[nsp + 2];
        if (p.x < r.x || p.x >= r.z || p.y < r.y || p.y >= r.w) continue;
#else
        int sp = int(next) * 3;
        next = uList[min(at + 1, end - 1)];
        vec4 r = uintBitsToFloat(uSprites[sp]);
        if (p.x < r.x || p.x >= r.z || p.y < r.y || p.y >= r.w) continue;
        uvec4 a = uSprites[sp + 2];
        uvec4 e1 = uSprites[sp + 1];
#endif
        float z = uintBitsToFloat(a.y);
        uint pass = kAll;
#ifdef COMP_DEPTH
        // The depth test first, as early-Z does for a draw: hidden layers cost no shading.
        float zs = fragmentDepth(z);
        pass = 0u;
        for (int k = 0; k < KK; ++k)
            if (depthPasses(zs, zd[k]))
                pass |= 1u << uint(k);
        if (pass == 0u) continue;
#endif
        vec4 st = uintBitsToFloat(e1);
        vec4 col = vec4(uvec4(a.x & 255u, (a.x >> 8) & 255u, (a.x >> 16) & 255u, a.x >> 24));
        vSTQ = vec3(st.x + (p.x - r.x) * st.z, st.y + (p.y - r.y) * st.w, 1.0);
        vColor = col;
        vColorFlat = col;
        vFog = float(a.z);
        vZ = z;
        gSub = ivec2(0);
        gKill = false;
        shadeA();
        if (gKill) continue;
        ivec4 cA = c;
        if (KK > 1 && same && pass == kAll && maskAll)
        {
            gD = dst[0];
            shadeB();
            if (gKill) continue;
            for (int k = 0; k < KK; ++k)
                dst[k] = gD;
            continue;
        }
        for (int k = 0; k < KK; ++k)
        {
            if ((pass & (1u << uint(k))) == 0u) continue;
            c = cA;
            gKill = false;
            gD = dst[k];
            shadeB();
            if (gKill) continue;
            dst[k] = ivec4(m.x ? gD.x : keep[k].x, m.y ? gD.y : keep[k].y, m.z ? gD.z : keep[k].z, m.w ? gD.w : keep[k].w);
        }
        same = true;
        for (int k = 1; k < KK; ++k)
            same = same && dst[k] == dst[0];
    }
    for (int k = 0; k < KK; ++k)
        imageStore(uOut, gp * SCALE + ivec2(k % SCALE, k / SCALE), vec4(dst[k]) / 255.0);
}
)";

    GLuint compile(GLenum type, const char *src0)
    {
        // Every shader sees SCALE (gsScale()) right after its #version line.
        std::string text = src0;
        const size_t eol = text.find('\n');
        text.insert(eol == std::string::npos ? text.size() : eol + 1, "#define SCALE " + std::to_string(gsScale()) + "\n#define ZSTEP " + (gsKeepZFraction() ? "16.0" : "1.0") + "\n");
        const char *src = text.c_str();
        const GLuint s = glCreateShader(type);
        glShaderSource(s, 1, &src, nullptr);
        glCompileShader(s);
        GLint ok = GL_FALSE;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (ok != GL_TRUE)
        {
            char log[2048] = {};
            glGetShaderInfoLog(s, sizeof(log), nullptr, log);
            std::fprintf(stderr, "[gs:gpu] shader compile failed: %s\n", log);
            glDeleteShader(s);
            return 0u;
        }
        return s;
    }
}

struct GSGpuBackend::Replayer
{
    struct Surface
    {
        GLuint tex = 0u;
        uint32_t w = 0u, h = 0u;
        bool depth = false;
    };
    struct Texture
    {
        GLuint tex = 0u;
        uint32_t w = 0u, h = 0u; // as allocated
        uint32_t hd = 0u;        // a high-resolution glyph at this scale (Command::hd); 0 = texel for texel
        bool mipped = false;     // levels above 0 allocated (GL_TEXTURE_MAX_LEVEL set)
        bool r8 = false;         // GL_R8 palette indexes
    };
    // GL textures of deleted entries, by size, for the next texture of that size: battles replace hundreds of textures a
    // second (palette changes), and allocating and freeing them made the browser's GPU process grow without bound.
    std::unordered_map<uint64_t, std::vector<GLuint>> texturePool;
    uint64_t texturePoolBytes = 0u;
    static constexpr uint64_t kTexturePoolMaxBytes = 64ull << 20;
    static uint64_t poolKey(uint32_t w, uint32_t h, bool r8) { return (static_cast<uint64_t>(w) << 32u) | h | (r8 ? 1ull << 31u : 0u); }

    bool initialized = false;
    bool failed = false;
    GLuint program = 0u, vao = 0u, vbo = 0u, emptyTex = 0u;
    GLint locI = -1, locF = -1, locTex = -1, locDst = -1;
    GLuint fetchProgram = 0u; // accurate draws through framebuffer fetch; 0 when unavailable
    // Without framebuffer fetch, on desktop GL 4.5: accurate draws read their own target after a texture barrier
    // (their primitives never overlap) instead of a copy of it. Null when unavailable.
    ps2x::gl::TextureBarrierFn textureBarrier = nullptr;
    bool dstIsTarget = false; // texture unit 1 holds the draw target (texture barrier path)
    GLint locFetchI = -1, locFetchF = -1;
    GLuint currentProgram = 0u;
    GLuint scratch = 0u;
    uint32_t scratchW = 0u, scratchH = 0u;
    size_t vboCapacity = 0u;
    size_t vboUsed = 0u;    // bytes
    uint32_t vboBase = 0u; // first vertex of the commands being replayed
    const std::vector<GpuVertex> *replayVerts = nullptr; // the vertices of the commands being replayed
    // Skinning pass (skinPass, kSkinVertexShader): its program, input textures (2048 texels wide) and output buffer.
    GLuint skinProgram = 0u, skinVao = 0u, skinEmptyVao = 0u, skinVbo = 0u, skinDataTex = 0u, skinSlotTex = 0u;
    GLuint skinFbo = 0u, skinFboTex = 0u; // draws need a complete framebuffer even with rasterizing off
    uint32_t skinDataRows = 0u, skinSlotRows = 0u;
    size_t skinVboBytes = 0u;
    bool skinFailed = false;
    bool skinActive = false; // this replay has skinned draws: draw() binds the VAO per command
    uint64_t skinPasses = 0u;
    double skinTime[5] = {}; // ns: data upload, slot upload, buffer, draw; vertices
    // Compositor (see kCompositeMain): its data textures, grown as needed, and a position-only quad buffer.
    GLuint compTiles = 0u, compList = 0u, compSprites = 0u; // storage buffers
    std::vector<int32_t> compTileData, compTileFill;
    std::vector<uint32_t> compListData, compSpriteData;
    uint64_t compRuns = 0u, compSpritesDrawn = 0u;
    std::vector<Surface> surfaces;
    std::unordered_map<uint32_t, Texture> textures;
    std::unordered_map<uint64_t, GLuint> fbos;

    bool hasPresentation = false;
    Presentation presentation{};

    struct PresentSlot
    {
        GLuint tex = 0u;
        uint32_t w = 0u, h = 0u;
        uint64_t serial = 0u; // bumped each time a snapshot lands
    };
    std::array<PresentSlot, 2> presentSlots{};

    void snapshot(const Command &c)
    {
        PresentSlot &slot = presentSlots[c.id & 1u];
        if (!slot.tex)
            glGenTextures(1, &slot.tex);
        glBindTexture(GL_TEXTURE_2D, slot.tex);
        if (slot.w != c.w || slot.h != c.h)
        {
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(c.w * kScale), static_cast<GLsizei>(c.h * kScale), 0,
                         GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            setNearest();
            slot.w = c.w;
            slot.h = c.h;
        }
        glBindFramebuffer(GL_FRAMEBUFFER, fboFor(c.surface, -1));
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, static_cast<GLint>(c.x * kScale), static_cast<GLint>(c.y * kScale),
                            static_cast<GLsizei>(c.w * kScale), static_cast<GLsizei>(c.h * kScale));
#if defined(__EMSCRIPTEN__)
        if (g_webDirect.load(std::memory_order_relaxed))
        {
            slotFrame[c.id & 1u] = ++framesSnapped;
            if (!showPending)
            {
                showPending = true;
                ps2x_gs_request_show();
            }
        }
        else
            postFrameToPage(fboFor(c.surface, -1), c.x * kScale, c.y * kScale, c.w * kScale, c.h * kScale);
#endif
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        ++slot.serial;
    }

#if defined(__EMSCRIPTEN__)
    // Web build (docs/web-renderer-plan.md): this context lives on an OffscreenCanvas of the GS thread, which never
    // returns to the browser, so the canvas is never shown by itself. Each snapshot also goes into the canvas
    // (flipped: an ImageBitmap's first row is its top, and it should match the slot texture's row 0) and out to the
    // page as an ImageBitmap; host_sdl3.cpp's presentTexture() shows the latest one.
    void postFrameToPage(GLuint srcFbo, uint32_t x, uint32_t y, uint32_t w, uint32_t h)
    {
        EM_ASM({
            var c = GL.currentContext.GLctx.canvas;
            if (c.width != $0 || c.height != $1) { c.width = $0; c.height = $1; }
        }, w, h);
        // No glIsEnabled/glGetBooleanv to restore the state afterwards: in WebGL each is a synchronous round trip
        // (a fifth of this thread's time in a 3D scene), and every command the replayer runs sets its own scissor
        // and color mask.
        glDisable(GL_SCISSOR_TEST);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, srcFbo);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
        glBlitFramebuffer(static_cast<GLint>(x), static_cast<GLint>(y), static_cast<GLint>(x + w), static_cast<GLint>(y + h),
                          0, static_cast<GLint>(h), static_cast<GLint>(w), 0, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        // At most two frames on their way to the page: each holds a GPU-side picture until the page's main thread
        // shows it, and when that thread falls behind (a saturated CPU) the queue grew without limit and took the
        // whole machine's memory. The page decrements the counter when it shows a frame (index.html showQueuedFrame).
        static int32_t s_inFlight = 0;
        const int sent = EM_ASM_INT({
            var i = $0 >> 2;
            if (Atomics.load(HEAP32, i) >= 2) return 0;
            Atomics.add(HEAP32, i, 1);
            var bmp = GL.currentContext.GLctx.canvas.transferToImageBitmap();
            postMessage({cmd: "callHandler", handler: "ps2xFrame", args: [bmp, $0]}, [bmp]);
            return 1;
        }, &s_inFlight);
        if (!sent)
            ++m_framesDropped;
    }
    uint64_t m_framesDropped = 0u; // frames not posted because the page had not taken the earlier ones

    // Direct display: snapshots are numbered as they land in the two present slots, and each display refresh
    // (requestAnimationFrame on this thread) draws the oldest one not yet shown that is still in its slot, so a frame
    // that lands just after a refresh is shown at the next instead of being replaced unseen.
    uint64_t framesSnapped = 0u, framesShown = 0u;
    std::array<uint64_t, 2> slotFrame{};
    std::array<GLuint, 2> slotFbo{};
    bool showPending = false;
    void showOnScreen()
    {
        showPending = false;
        if (framesShown >= framesSnapped)
            return;
        uint64_t next = std::max<uint64_t>(framesShown + 1u, framesSnapped - 1u);
        uint32_t slot = slotFrame[0] == next ? 0u : 1u;
        if (slotFrame[slot] != next)
        {
            next = framesSnapped;
            slot = slotFrame[0] == next ? 0u : 1u;
        }
        const PresentSlot &ps = presentSlots[slot];
        if (ps.tex && ps.w != 0u && ps.h != 0u)
        {
            if (!slotFbo[slot])
                glGenFramebuffers(1, &slotFbo[slot]);
            const uint32_t w = ps.w * kScale, h = ps.h * kScale;
            EM_ASM({
                var c = GL.currentContext.GLctx.canvas;
                if (c.width != $0 || c.height != $1) { c.width = $0; c.height = $1; }
            }, w, h);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, slotFbo[slot]);
            glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ps.tex, 0);
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
            glDisable(GL_SCISSOR_TEST);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glBlitFramebuffer(0, 0, static_cast<GLint>(w), static_cast<GLint>(h), 0, static_cast<GLint>(h),
                              static_cast<GLint>(w), 0, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            ps2x::perf::webFramesShown.fetch_add(1u, std::memory_order_relaxed);
        }
        framesShown = next;
        if (framesShown < framesSnapped)
        {
            showPending = true;
            ps2x_gs_request_show();
        }
    }
#endif

    // The shader with a draw's mode fields as constants. One program that branches on uniforms costs
    // several times more per pixel than what any one draw needs.
    struct Variant
    {
        GLuint program = 0u;
        GLint locI = -1, locF = -1;
        GLint locComp = -1; // compositor variants: uComp, uBoxEnd
        GLint locBoxEnd = -1;
    };
    std::unordered_map<std::string, Variant> variants;
    GLuint filterSamplers[8] = {};
    GLuint currentSampler = 0u;
    bool useVariants = true, useHwFilter = true;
    bool boundHd = false; // the draw's texture is a high-resolution glyph (Texture::hd): shaders sample it at SCALE
    bool boundPalette = false; // the draw's texture holds palette indexes; its palette is on texture unit 2

    // Fields of uI that select code (the others are sizes, references and constants).
    static constexpr uint8_t kModeFields[][2] = {{0, 2}, {0, 3}, {1, 0}, {1, 1}, {1, 2}, {1, 3}, {3, 0}, {3, 1}, {3, 2}, {3, 3}, {4, 0},
                                                 {4, 2}, {4, 3}, {5, 0}, {5, 1}, {5, 2}, {5, 3}, {6, 1}, {6, 2}, {6, 3}, {7, 0}, {7, 1},
                                                 {7, 2}, {7, 3}, {8, 2}, {8, 3}};

    const Variant *variantFor(const DrawState &ds, const int32_t ui[10][4], bool fetch, bool hwFilter, int composite = 0)
    {
        std::string key;
        for (const auto &f : kModeFields)
            key.push_back(static_cast<char>(ui[f[0]][f[1]]));
        const bool noDepth = ds.depth < 0 || (ds.depthFunc == GL_ALWAYS && !ds.depthWrite);
        const bool noMask = ui[8][1] == 0;
        const bool fromSurface = ds.uf[2][2] > 0.5f;
        const bool mip = hwFilter && ds.uf[2][3] > 0.5f;
        key.push_back(static_cast<char>((boundPalette ? 128 : 0) | (boundHd ? 64 : 0) | (mip ? 32 : 0) | (fetch ? 1 : 0) | (hwFilter ? 2 : 0) | (noDepth ? 4 : 0) |
                                        (noMask ? 8 : 0) | (fromSurface ? 16 : 0)));
        key.push_back(static_cast<char>(composite)); // 0 draw, 1 compositor, 2.. compositor with depth function n - 2
        key.push_back(static_cast<char>(composite ? ds.colorMask & 15 : 0));
        const auto it = variants.find(key);
        if (it != variants.end())
            return it->second.program ? &it->second : nullptr;
        std::string src = kFragmentShader;
        auto replaceAll = [&src](const std::string &from, const std::string &to)
        {
            for (size_t at = src.find(from); at != std::string::npos; at = src.find(from, at + to.size()))
                src.replace(at, from.size(), to);
        };
        for (const auto &f : kModeFields)
            replaceAll(std::string("uI[") + char('0' + f[0]) + "]." + "xyzw"[f[1]] + " ",
                       "(" + std::to_string(ui[f[0]][f[1]]) + ") ");
        for (const auto &f : kModeFields)
            for (const char *end : {")", ",", ";"})
                replaceAll(std::string("uI[") + char('0' + f[0]) + "]." + "xyzw"[f[1]] + end,
                           "(" + std::to_string(ui[f[0]][f[1]]) + ")" + end);
        if (noMask)
            replaceAll("uint(uI[8].y)", "0u");
        replaceAll("uF[2].z > 0.5", fromSurface ? "true" : "false");
        std::string head = "#version 300 es\n";
        if (fetch)
        {
            head += "#extension GL_EXT_shader_framebuffer_fetch : require\n";
            replaceAll("out vec4 oColor;", "inout vec4 oColor;");
            replaceAll("texelFetch(uDst, ivec2(gl_FragCoord.xy), 0)", "oColor");
        }
        if (hwFilter)
            head += "#define HW_FILTER\n";
        if (mip)
            head += "#define MIPMAP\n";
        if (boundHd)
            head += "#define HD_TEX\n";
        if (boundPalette)
            head += "#define PALETTE\n";
        if (noDepth || composite)
            head += "#define NO_DEPTH\n";
        if (composite)
        {
            // A compute shader (kCompositeMain): the draw's main() is split at its blend into shadeA() (texture,
            // colour, alpha test, fog) and shadeB() (the blend against oColor, which holds the destination); the
            // varyings are set per sprite and a discard ends only that layer.
            head = "#version 310 es\n";
            if (hwFilter)
                head += "#define HW_FILTER\n";
            if (mip)
                head += "#define MIPMAP\n";
            head += "#define NO_DEPTH\n#define COMP_TILE " + std::to_string(kCompositeTile) + "\n";
            if (composite >= 2)
                head += "#define COMP_DEPTH " + std::to_string(composite - 1) + "\n"; // GL depth function - GL_NEVER + 1
            head += "#define COMP_MASK " + std::to_string(ds.colorMask & 15) + "\n";
            head += "vec4 gFragCoord;\nivec4 c;\nbool gKill;\nivec4 gD;\nint gDither;\n";
            // Per pixel, not per layer: the dither cell, and (without FBMSK) the colour without the packed word.
            replaceAll("    ivec2 p = (ivec2(gl_FragCoord.xy) / SCALE) & 3;\n"
                       "    int at = (p.y * 4 + p.x) * 4;\n"
                       "    int d = (at < 32 ? uI[9].x >> at : uI[9].y >> (at - 32)) & 7;\n"
                       "    return clamp(rgb + (d >= 4 ? d - 8 : d), 0, 255);",
                       "    return clamp(rgb + gDither, 0, 255);");
            if (noMask)
                replaceAll("        uint px = uint(rgb.r) | (uint(rgb.g) << 8) | (uint(rgb.b) << 16) | (uint(aw & 255) << 24);\n"
                           "        uint dpx = uint(d.r) | (uint(d.g) << 8) | (uint(d.b) << 16) | (uint(da) << 24);\n"
                           "        uint m = 0u;\n"
                           "        px = (px & ~m) | (dpx & m);\n"
                           "        ivec4 o = ivec4(int(px & 255u), int((px >> 8) & 255u), int((px >> 16) & 255u), int(px >> 24));",
                           "        ivec4 o = ivec4(rgb, aw & 255);");
            // The destination stays in 8-bit integers between layers (gD), as the target stores it.
            replaceAll("ivec4 d = ivec4(texelFetch(uDst, ivec2(gl_FragCoord.xy), 0) * 255.0 + 0.5);", "ivec4 d = gD;");
            replaceAll("oColor = vec4(vec3(o.rgb) / 255.0, ao);", "gD = ivec4(o.rgb, int(ao * 255.0 + 0.5));");
            replaceAll("out vec4 oColor;", "vec4 oColor;");
            replaceAll("texelFetch(uDst, ivec2(gl_FragCoord.xy), 0)", "oColor");
            replaceAll("gl_FragCoord", "gFragCoord");
            replaceAll("flat in vec4 vColorFlat;", "vec4 vColorFlat;");
            replaceAll("in vec4 vColor;", "vec4 vColor;");
            replaceAll("in vec3 vSTQ;", "vec3 vSTQ;");
            replaceAll("in float vFog;", "float vFog;");
            replaceAll("in float vZ;", "float vZ;");
            replaceAll("void main()\n{", "void shadeA()\n{");
            replaceAll("    ivec4 c = ", "    c = ");
            replaceAll("    // @blend (the compositor splits main() here)\n", "}\nvoid shadeB()\n{\n");
            replaceAll("discard;", "{ gKill = true; return; }");
            replaceAll("texture(uTex, vec2(uf, vf) / vec2(size))", "textureLod(uTex, vec2(uf, vf) / vec2(size), 0.0)");
            src += kCompositeMain;
        }
        // Depth from the vertex stage (PS2X_GS_VZ, default 1) lets the GPU reject hidden fragments before shading; it
        // matches the per-fragment truncation except at ties a fraction of a unit apart. 0 writes gl_FragDepth.
        static const bool vertexDepth = [] {
            const char *v = std::getenv("PS2X_GS_VZ");
            return v == nullptr || v[0] != '0';
        }();
        if (vertexDepth)
            head += "#define VERTEX_DEPTH\n";
        replaceAll("#version 300 es\n", head);
        Variant v;
        std::string vsSrc = kVertexShader;
        if (vertexDepth)
            vsSrc.insert(vsSrc.find('\n') + 1, "#define VERTEX_DEPTH\n");
        const GLuint vs = composite ? 0u : compile(GL_VERTEX_SHADER, vsSrc.c_str());
        const GLuint fs = compile(composite ? GL_COMPUTE_SHADER : GL_FRAGMENT_SHADER, src.c_str());
        if ((vs || composite) && fs)
        {
            v.program = glCreateProgram();
            if (vs)
                glAttachShader(v.program, vs);
            glAttachShader(v.program, fs);
            glLinkProgram(v.program);
            GLint ok = GL_FALSE;
            glGetProgramiv(v.program, GL_LINK_STATUS, &ok);
            if (ok != GL_TRUE)
            {
                glDeleteProgram(v.program);
                v.program = 0u;
            }
        }
        if (vs)
            glDeleteShader(vs);
        if (fs)
            glDeleteShader(fs);
        if (v.program)
        {
            v.locI = glGetUniformLocation(v.program, "uI");
            v.locF = glGetUniformLocation(v.program, "uF");
            glUseProgram(v.program);
            currentProgram = v.program;
            glUniform1i(glGetUniformLocation(v.program, "uTex"), 0);
            glUniform1i(glGetUniformLocation(v.program, "uDst"), 1);
            if (boundPalette)
                glUniform1i(glGetUniformLocation(v.program, "uClut"), 2);
            if (composite)
            {
                v.locComp = glGetUniformLocation(v.program, "uComp");
                v.locBoxEnd = glGetUniformLocation(v.program, "uBoxEnd");
                glUniform1i(glGetUniformLocation(v.program, "uCur"), 1);
                glUniform1i(glGetUniformLocation(v.program, "uCompZ"), 5);
            }
        }
        else
            std::fprintf(stderr, "[gs:gpu] a shader variant failed to build; using the general one\n");
        if (g_options_stats)
            std::fprintf(stderr, "[gs:gpu] shader variant %zu built\n", variants.size() + 1u);
        const auto added = variants.emplace(key, v).first;
        return v.program ? &added->second : nullptr;
    }

    void bindFilter(bool on, const int32_t ui[10][4], bool mip)
    {
        GLuint wanted = 0u;
        if (on)
        {
            GLuint &sampler = filterSamplers[(ui[1][0] & 1) | ((ui[1][1] & 1) << 1) | (mip ? 4 : 0)];
            if (!sampler)
            {
                glGenSamplers(1, &sampler);
                glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, mip ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
                glSamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
                glSamplerParameteri(sampler, GL_TEXTURE_WRAP_S, ui[1][0] == 0 ? GL_REPEAT : GL_CLAMP_TO_EDGE);
                glSamplerParameteri(sampler, GL_TEXTURE_WRAP_T, ui[1][1] == 0 ? GL_REPEAT : GL_CLAMP_TO_EDGE);
            }
            wanted = sampler;
        }
        if (wanted != currentSampler)
        {
            glBindSampler(0, wanted);
            currentSampler = wanted;
        }
    }

    void initFetchProgram()
    {
        const char *off = std::getenv("PS2X_GS_FBFETCH");
        if (off && std::strcmp(off, "0") == 0)
            return;
        bool supported = false;
        GLint n = 0;
        glGetIntegerv(GL_NUM_EXTENSIONS, &n);
        for (GLint i = 0; i < n && !supported; ++i)
        {
            const char *e = reinterpret_cast<const char *>(glGetStringi(GL_EXTENSIONS, static_cast<GLuint>(i)));
            supported = e && std::strcmp(e, "GL_EXT_shader_framebuffer_fetch") == 0;
        }
        if (!supported)
            return;
        std::string src = kFragmentShader;
        auto swap = [&src](const char *from, const char *to)
        {
            const size_t at = src.find(from);
            if (at != std::string::npos)
                src.replace(at, std::strlen(from), to);
        };
        swap("#version 300 es\n", "#version 300 es\n#extension GL_EXT_shader_framebuffer_fetch : require\n");
        swap("out vec4 oColor;", "inout vec4 oColor;");
        swap("texelFetch(uDst, ivec2(gl_FragCoord.xy), 0)", "oColor");
        const GLuint vs = compile(GL_VERTEX_SHADER, kVertexShader);
        const GLuint fs = compile(GL_FRAGMENT_SHADER, src.c_str());
        if (vs && fs)
        {
            fetchProgram = glCreateProgram();
            glAttachShader(fetchProgram, vs);
            glAttachShader(fetchProgram, fs);
            glLinkProgram(fetchProgram);
            GLint ok = GL_FALSE;
            glGetProgramiv(fetchProgram, GL_LINK_STATUS, &ok);
            if (ok != GL_TRUE)
            {
                glDeleteProgram(fetchProgram);
                fetchProgram = 0u;
            }
        }
        if (vs)
            glDeleteShader(vs);
        if (fs)
            glDeleteShader(fs);
        if (!fetchProgram)
            return;
        locFetchI = glGetUniformLocation(fetchProgram, "uI");
        locFetchF = glGetUniformLocation(fetchProgram, "uF");
        glUseProgram(fetchProgram);
        glUniform1i(glGetUniformLocation(fetchProgram, "uTex"), 0);
        glUseProgram(0);
        g_fbFetch.store(true, std::memory_order_relaxed);
        std::fprintf(stderr, "[gs:gpu] accurate blending through framebuffer fetch\n");
    }

    // NVIDIA's and AMD's desktop drivers have no framebuffer fetch. Copying the destination before each accurate
    // draw makes the driver finish the work queued before it, a thousand times a frame in 3D scenes; a texture
    // barrier lets the draw read the target directly.
    void initTextureBarrier()
    {
        if (fetchProgram != 0u)
            return;
        const char *off = std::getenv("PS2X_GS_TEXBARRIER");
        if (off && std::strcmp(off, "0") == 0)
            return;
        const char *version = reinterpret_cast<const char *>(glGetString(GL_VERSION));
        if (!version || std::strncmp(version, "OpenGL ES", 9) == 0)
            return;
        int major = 0, minor = 0;
        std::sscanf(version, "%d.%d", &major, &minor);
        bool supported = major > 4 || (major == 4 && minor >= 5);
        GLint n = 0;
        glGetIntegerv(GL_NUM_EXTENSIONS, &n);
        for (GLint i = 0; i < n && !supported; ++i)
        {
            const char *e = reinterpret_cast<const char *>(glGetStringi(GL_EXTENSIONS, static_cast<GLuint>(i)));
            supported = e && (std::strcmp(e, "GL_ARB_texture_barrier") == 0 || std::strcmp(e, "GL_NV_texture_barrier") == 0);
        }
        if (!supported)
            return;
        textureBarrier = ps2x::gl::textureBarrier();
        if (textureBarrier)
            std::fprintf(stderr, "[gs:gpu] accurate blending through texture barriers\n");
    }

    bool init()
    {
        if (initialized || failed)
            return initialized;
        const GLuint vs = compile(GL_VERTEX_SHADER, kVertexShader);
        const GLuint fs = compile(GL_FRAGMENT_SHADER, kFragmentShader);
        if (!vs || !fs)
        {
            failed = true;
            return false;
        }
        program = glCreateProgram();
        glAttachShader(program, vs);
        glAttachShader(program, fs);
        glLinkProgram(program);
        glDeleteShader(vs);
        glDeleteShader(fs);
        GLint ok = GL_FALSE;
        glGetProgramiv(program, GL_LINK_STATUS, &ok);
        if (ok != GL_TRUE)
        {
            char log[2048] = {};
            glGetProgramInfoLog(program, sizeof(log), nullptr, log);
            std::fprintf(stderr, "[gs:gpu] program link failed: %s\n", log);
            failed = true;
            return false;
        }
        locI = glGetUniformLocation(program, "uI");
        locF = glGetUniformLocation(program, "uF");
        locTex = glGetUniformLocation(program, "uTex");
        locDst = glGetUniformLocation(program, "uDst");

        if (const char *v = std::getenv("PS2X_GS_VARIANTS"))
            useVariants = std::strcmp(v, "0") != 0;
        if (const char *v = std::getenv("PS2X_GS_HWFILTER"))
            useHwFilter = std::strcmp(v, "0") != 0;
        initFetchProgram();
        initTextureBarrier();

        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        const GLsizei stride = sizeof(GpuVertex);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void *>(offsetof(GpuVertex, x)));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_FALSE, stride, reinterpret_cast<void *>(offsetof(GpuVertex, r)));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void *>(offsetof(GpuVertex, s)));
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 1, GL_UNSIGNED_BYTE, GL_FALSE, stride, reinterpret_cast<void *>(offsetof(GpuVertex, fog)));
        glBindVertexArray(0);

        const uint32_t white = 0xFFFFFFFFu;
        glGenTextures(1, &emptyTex);
        glBindTexture(GL_TEXTURE_2D, emptyTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, &white);
        setNearest();
        initialized = true;
        std::fprintf(stderr, "[gs:gpu] GL replay ready (%s)\n", reinterpret_cast<const char *>(glGetString(GL_RENDERER)));
        // The skinning program up front: compiled at its first battle, the browser's GPU process spent seconds on it
        // while the page went on showing an old picture.
        if (const char *e = std::getenv("PS2X_GPU_SKIN_SHADER"); e && *e == '1')
            initSkin();
        return true;
    }

    static void setNearest()
    {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }

    void resetAll()
    {
        for (Surface &s : surfaces)
            if (s.tex)
                glDeleteTextures(1, &s.tex);
        surfaces.clear();
        for (auto &[id, t] : textures)
            glDeleteTextures(1, &t.tex);
        textures.clear();
        for (auto &[key, pool] : texturePool)
            glDeleteTextures(static_cast<GLsizei>(pool.size()), pool.data());
        texturePool.clear();
        texturePoolBytes = 0u;
        for (auto &[key, fbo] : fbos)
            glDeleteFramebuffers(1, &fbo);
        fbos.clear();
        for (auto &[key, fbo] : depthOnlyFbos)
            glDeleteFramebuffers(1, &fbo);
        depthOnlyFbos.clear();
        hasPresentation = false;
    }

    // ---- Readback (authoritative mode, worker context) ---------------------------------
    GLuint packProgram = 0u, packVao = 0u, packTex = 0u, packFbo = 0u;
    GLint locPackOff = -1, locPackScale = -1, locPackDepth = -1;
    uint32_t packW = 0u, packH = 0u;

    const int kScale = gsScale();
    GLuint downTex = 0u, downFbo = 0u;
    uint32_t downW = 0u, downH = 0u;
    GLuint upProgram = 0u, upColorTex = 0u, upDepthTex = 0u, upSrcFbo = 0u;
    GLint locUpOrg = -1, locUpDepth = -1, locUpSrc = -1;
    uint32_t upColorW = 0u, upColorH = 0u, upDepthW = 0u, upDepthH = 0u;
    std::unordered_map<GLuint, GLuint> depthOnlyFbos;

    GLuint depthOnlyFbo(GLuint depthTex)
    {
        const auto it = depthOnlyFbos.find(depthTex);
        if (it != depthOnlyFbos.end())
            return it->second;
        GLuint fbo = 0u;
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depthTex, 0);
        depthOnlyFbos.emplace(depthTex, fbo);
        return fbo;
    }

    // A refresh into a scaled surface: the GS pixels go to a GS-sized texture, and a pass repeats each one over its
    // SCALE x SCALE block (colour, or depth through gl_FragDepth).
    void upscaleRefresh(const Command &c, const Surface &s)
    {
        if (!upProgram)
        {
            static const char *kUpVs = R"(#version 300 es
void main()
{
    vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
    gl_Position = vec4(p, 0.0, 1.0);
})";
            static const char *kUpFs = R"(#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D uSrc;
uniform ivec2 uOrg;
uniform int uDepthMode;
out vec4 oColor;
void main()
{
    vec4 v = texelFetch(uSrc, ivec2(gl_FragCoord.xy) / SCALE - uOrg, 0);
    oColor = v;
    gl_FragDepth = uDepthMode != 0 ? v.r : gl_FragCoord.z;
})";
            const GLuint vs = compile(GL_VERTEX_SHADER, kUpVs);
            const GLuint fs = compile(GL_FRAGMENT_SHADER, kUpFs);
            if (!vs || !fs)
                return;
            upProgram = glCreateProgram();
            glAttachShader(upProgram, vs);
            glAttachShader(upProgram, fs);
            glLinkProgram(upProgram);
            glDeleteShader(vs);
            glDeleteShader(fs);
            locUpOrg = glGetUniformLocation(upProgram, "uOrg");
            locUpDepth = glGetUniformLocation(upProgram, "uDepthMode");
            locUpSrc = glGetUniformLocation(upProgram, "uSrc");
        }
        GLuint &src = s.depth ? upDepthTex : upColorTex;
        uint32_t &sw = s.depth ? upDepthW : upColorW;
        uint32_t &sh = s.depth ? upDepthH : upColorH;
        if (!src)
            glGenTextures(1, &src);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, src);
        if (c.w > sw || c.h > sh)
        {
            sw = std::max(sw, c.w);
            sh = std::max(sh, c.h);
            if (s.depth)
                glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, static_cast<GLsizei>(sw), static_cast<GLsizei>(sh), 0,
                             GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
            else
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(sw), static_cast<GLsizei>(sh), 0, GL_RGBA,
                             GL_UNSIGNED_BYTE, nullptr);
            setNearest();
        }
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, static_cast<GLsizei>(c.w), static_cast<GLsizei>(c.h),
                        s.depth ? GL_DEPTH_COMPONENT : GL_RGBA, s.depth ? GL_FLOAT : GL_UNSIGNED_BYTE, c.pixels.data());
        if (s.depth)
        {
            glBindFramebuffer(GL_FRAMEBUFFER, depthOnlyFbo(s.tex));
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_ALWAYS);
            glDepthMask(GL_TRUE);
            glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
        }
        else
        {
            glBindFramebuffer(GL_FRAMEBUFFER, fboFor(c.surface, -1));
            glDisable(GL_DEPTH_TEST);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        }
        glDisable(GL_BLEND);
        glViewport(0, 0, static_cast<GLsizei>(s.w * kScale), static_cast<GLsizei>(s.h * kScale));
        glEnable(GL_SCISSOR_TEST);
        glScissor(static_cast<GLint>(c.x * kScale), static_cast<GLint>(c.y * kScale), static_cast<GLsizei>(c.w * kScale),
                  static_cast<GLsizei>(c.h * kScale));
        glUseProgram(upProgram);
        currentProgram = upProgram;
        glUniform1i(locUpSrc, 0);
        glUniform2i(locUpOrg, static_cast<GLint>(c.x), static_cast<GLint>(c.y));
        glUniform1i(locUpDepth, s.depth ? 1 : 0);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glBindSampler(0, 0u);
        currentSampler = 0u;
    }

    // RGBA8 texels of a color surface rect, row 0 = GS row y.
    void readColor(int32_t surface, uint32_t x, uint32_t y, uint32_t w, uint32_t h, std::vector<uint32_t> &out)
    {
        out.resize(static_cast<size_t>(w) * h);
        glPixelStorei(GL_PACK_ALIGNMENT, 4);
        if (kScale > 1)
        {
            // One sample per GS pixel (the middle of its block), through a GS-sized target.
            if (w > downW || h > downH)
            {
                downW = std::max(w, downW);
                downH = std::max(h, downH);
                if (!downTex)
                    glGenTextures(1, &downTex);
                glBindTexture(GL_TEXTURE_2D, downTex);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(downW), static_cast<GLsizei>(downH), 0, GL_RGBA,
                             GL_UNSIGNED_BYTE, nullptr);
                setNearest();
                if (!downFbo)
                    glGenFramebuffers(1, &downFbo);
                glBindFramebuffer(GL_FRAMEBUFFER, downFbo);
                glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, downTex, 0);
            }
            glBindFramebuffer(GL_READ_FRAMEBUFFER, fboFor(surface, -1));
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, downFbo);
            glDisable(GL_SCISSOR_TEST);
            glBlitFramebuffer(static_cast<GLint>(x * kScale), static_cast<GLint>(y * kScale), static_cast<GLint>((x + w) * kScale),
                              static_cast<GLint>((y + h) * kScale), 0, 0, static_cast<GLint>(w), static_cast<GLint>(h),
                              GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_FRAMEBUFFER, downFbo);
            glReadPixels(0, 0, static_cast<GLsizei>(w), static_cast<GLsizei>(h), GL_RGBA, GL_UNSIGNED_BYTE, out.data());
        }
        else
        {
            glBindFramebuffer(GL_FRAMEBUFFER, fboFor(surface, -1));
            glReadPixels(static_cast<GLint>(x), static_cast<GLint>(y), static_cast<GLsizei>(w), static_cast<GLsizei>(h),
                         GL_RGBA, GL_UNSIGNED_BYTE, out.data());
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }

    // Raw depth values (depth * scale, rounded) of a depth surface rect. GLES3 cannot read a
    // depth attachment directly: a shader packs the value's bytes into an RGBA8 target.
    bool readDepth(int32_t surface, float scale, uint32_t x, uint32_t y, uint32_t w, uint32_t h, std::vector<uint32_t> &out)
    {
        if (!packProgram)
        {
            static const char *kPackVs = R"(#version 300 es
void main()
{
    vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
    gl_Position = vec4(p, 0.0, 1.0);
})";
            static const char *kPackFs = R"(#version 300 es
precision highp float;
precision highp int;
uniform highp sampler2D uDepth;
uniform ivec2 uOff;
uniform float uScale;
out vec4 oColor;
void main()
{
    float d = texelFetch(uDepth, (ivec2(gl_FragCoord.xy) + uOff) * SCALE + SCALE / 2, 0).r;
    float z = d * uScale; // whole units for GS memory: truncate a kept fraction, round float error on large Z
    uint v = uint(clamp(floor(z + (z < 1048576.0 ? 0.01 : 0.5)), 0.0, 4294967040.0));
    oColor = vec4(float(v & 255u), float((v >> 8u) & 255u), float((v >> 16u) & 255u), float(v >> 24u)) / 255.0;
})";
            const GLuint vs = compile(GL_VERTEX_SHADER, kPackVs);
            const GLuint fs = compile(GL_FRAGMENT_SHADER, kPackFs);
            if (!vs || !fs)
                return false;
            packProgram = glCreateProgram();
            glAttachShader(packProgram, vs);
            glAttachShader(packProgram, fs);
            glLinkProgram(packProgram);
            glDeleteShader(vs);
            glDeleteShader(fs);
            locPackOff = glGetUniformLocation(packProgram, "uOff");
            locPackScale = glGetUniformLocation(packProgram, "uScale");
            locPackDepth = glGetUniformLocation(packProgram, "uDepth");
            glGenVertexArrays(1, &packVao);
            glGenFramebuffers(1, &packFbo);
        }
        if (w > packW || h > packH)
        {
            packW = std::max(w, packW);
            packH = std::max(h, packH);
            if (!packTex)
                glGenTextures(1, &packTex);
            glBindTexture(GL_TEXTURE_2D, packTex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(packW), static_cast<GLsizei>(packH), 0, GL_RGBA,
                         GL_UNSIGNED_BYTE, nullptr);
            setNearest();
            glBindFramebuffer(GL_FRAMEBUFFER, packFbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, packTex, 0);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, packFbo);
        glViewport(0, 0, static_cast<GLsizei>(w), static_cast<GLsizei>(h));
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glUseProgram(packProgram);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, surfaces[static_cast<size_t>(surface)].tex);
        glUniform1i(locPackDepth, 0);
        glUniform2i(locPackOff, static_cast<GLint>(x), static_cast<GLint>(y));
        glUniform1f(locPackScale, scale);
        glBindVertexArray(packVao);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glBindVertexArray(0);
        out.resize(static_cast<size_t>(w) * h);
        glPixelStorei(GL_PACK_ALIGNMENT, 4);
        glReadPixels(0, 0, static_cast<GLsizei>(w), static_cast<GLsizei>(h), GL_RGBA, GL_UNSIGNED_BYTE, out.data());
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glUseProgram(0);
        return true;
    }

    GLuint fboFor(int32_t color, int32_t depth)
    {
        const GLuint ct = surfaces[static_cast<size_t>(color)].tex;
        const GLuint dt = depth >= 0 ? surfaces[static_cast<size_t>(depth)].tex : 0u;
        const uint64_t key = (static_cast<uint64_t>(ct) << 32u) | dt;
        const auto it = fbos.find(key);
        if (it != fbos.end())
            return it->second;
        GLuint fbo = 0u;
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, ct, 0);
        if (dt)
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, dt, 0);
        const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        if (status != GL_FRAMEBUFFER_COMPLETE)
            std::fprintf(stderr, "[gs:gpu] framebuffer incomplete (0x%x) color=%d depth=%d\n", status, color, depth);
        fbos.emplace(key, fbo);
        return fbo;
    }

    void createSurface(const Command &c)
    {
        if (static_cast<size_t>(c.surface) >= surfaces.size())
            surfaces.resize(static_cast<size_t>(c.surface) + 1u);
        Surface &s = surfaces[static_cast<size_t>(c.surface)];
        s.w = c.w;
        s.h = c.h;
        s.depth = c.depth;
        glGenTextures(1, &s.tex);
        glBindTexture(GL_TEXTURE_2D, s.tex);
        const GLsizei tw = static_cast<GLsizei>(c.w * kScale), th = static_cast<GLsizei>(c.h * kScale);
        if (c.depth)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, tw, th, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
        else
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, tw, th); // immutable: the compositor binds it as an image
        setNearest();
    }

    // A run of overlapping sprites with shader blending and no depth writes, drawn once per pixel (kCompositeMain).
    // False leaves the command to the ordinary path.
    bool composite(const Command &c, bool hwFilter)
    {
        // PS2X_GS_COMPOSITE unset: above scale 1 only (at scale 1 the GPU takes about as long either way and the lists
        // cost CPU); 0 off; 1 always.
        static const int mode = [] {
            const char *v = std::getenv("PS2X_GS_COMPOSITE");
            return v == nullptr ? -1 : v[0] != '0' ? 1 : 0;
        }();
        const bool enabled = mode < 0 ? kScale > 1 : mode == 1;
        const DrawState &ds = c.draw;
        // Bilinear only: with nearest sampling, rounding of the texture coordinate (interpolated here, not by the
        // rasterizer) could pick a neighbouring texel.
        if (!enabled || !useVariants || !replayVerts || c.skin || !hwFilter || !ds.sprite || ds.depthWrite || ds.afail != 0 ||
            ds.topology != 0 || c.count % 6u != 0u || c.count / 6u < 32u)
            return false;
        if ((ds.texId & kTexFromSurface) != 0u && (ds.texId & ~kTexFromSurface) == static_cast<uint32_t>(ds.surface))
            return false; // sampling the target it draws into
        const int32_t bx0 = std::max(c.box[0], ds.scissor[0]), by0 = std::max(c.box[1], ds.scissor[1]);
        const int32_t bx1 = std::min(c.box[2], ds.scissor[2]), by1 = std::min(c.box[3], ds.scissor[3]);
        if (bx0 > bx1 || by0 > by1)
            return false;
        const uint32_t n = c.count / 6u;
        const GpuVertex *v = replayVerts->data() + c.first;
        constexpr int32_t T = kCompositeTile;
        const int32_t tw = (bx1 - bx0) / T + 1, th = (by1 - by0) / T + 1;

        // Sprite rects as pixel ranges [x0, x1) (sprites have integer corners), clipped to the box; worth it only
        // when the layers are deep.
        uint64_t covered = 0u;
        compTileFill.assign(static_cast<size_t>(tw) * th, 0);
        auto clipped = [&](uint32_t i, int32_t &x0, int32_t &y0, int32_t &x1, int32_t &y1)
        {
            const GpuVertex &a = v[i * 6u], &b = v[i * 6u + 4u];
            x0 = std::max(static_cast<int32_t>(a.x), bx0);
            y0 = std::max(static_cast<int32_t>(a.y), by0);
            x1 = std::min(static_cast<int32_t>(b.x), bx1 + 1);
            y1 = std::min(static_cast<int32_t>(b.y), by1 + 1);
            return x0 < x1 && y0 < y1;
        };
        for (uint32_t i = 0; i < n; ++i)
        {
            int32_t x0, y0, x1, y1;
            if (!clipped(i, x0, y0, x1, y1))
                continue;
            covered += static_cast<uint64_t>(x1 - x0) * static_cast<uint64_t>(y1 - y0);
            for (int32_t ty = (y0 - by0) / T; ty <= (y1 - 1 - by0) / T; ++ty)
                for (int32_t tx = (x0 - bx0) / T; tx <= (x1 - 1 - bx0) / T; ++tx)
                    ++compTileFill[static_cast<size_t>(ty) * tw + tx];
        }
        const uint64_t boxArea = static_cast<uint64_t>(bx1 - bx0 + 1) * static_cast<uint64_t>(by1 - by0 + 1);
        // Only deep runs (PS2X_GS_COMPOSITE_DEPTH, mean layers x 16; default 8 layers): shallow ones are cheap as draws,
        // and the compositor interpolates texture coordinates itself, so an alpha-test edge can land a pixel apart.
        static const uint64_t depth16 = [] {
            const char *v = std::getenv("PS2X_GS_COMPOSITE_DEPTH");
            return v ? std::strtoull(v, nullptr, 10) : 128ull;
        }();
        if (covered * 16u < depth16 * boxArea)
            return false;

        // Tile lists in draw order.
        compTileData.assign(static_cast<size_t>(tw) * th * 2u, 0);
        int32_t total = 0;
        for (int32_t ty = 0; ty < th; ++ty)
            for (int32_t tx = 0; tx < tw; ++tx)
            {
                const size_t t = static_cast<size_t>(ty) * tw + tx;
                compTileData[t * 2u] = total;
                total += compTileFill[t];
            }
        // One 12-word record per sprite; the tile lists hold sprite indices.
        compListData.resize(static_cast<size_t>(total) + 1u);
        compSpriteData.clear();
        for (uint32_t i = 0; i < n; ++i)
        {
            const GpuVertex &a = v[i * 6u], &b = v[i * 6u + 4u];
            if (a.q != 1.0f || b.x <= a.x || b.y <= a.y)
                return false; // perspective or degenerate
            int32_t x0, y0, x1, y1;
            if (!clipped(i, x0, y0, x1, y1))
                continue;
            uint32_t rec[12];
            const float dsdx = (b.s - a.s) / (b.x - a.x), dtdy = (b.t - a.t) / (b.y - a.y);
            const float f[8] = {a.x, a.y, b.x, b.y, a.s, a.t, dsdx, dtdy};
            std::memcpy(rec, f, sizeof(f));
            rec[8] = static_cast<uint32_t>(a.r) | static_cast<uint32_t>(a.g) << 8u | static_cast<uint32_t>(a.b) << 16u |
                     static_cast<uint32_t>(a.a) << 24u;
            std::memcpy(&rec[9], &a.z, 4u);
            rec[10] = static_cast<uint32_t>(a.fog);
            rec[11] = 0u;
            const uint32_t index = static_cast<uint32_t>(compSpriteData.size() / 12u);
            compSpriteData.insert(compSpriteData.end(), rec, rec + 12);
            for (int32_t ty = (y0 - by0) / T; ty <= (y1 - 1 - by0) / T; ++ty)
            {
                int32_t *hdr = &compTileData[(static_cast<size_t>(ty) * tw + (x0 - bx0) / T) * 2u];
                for (int32_t tx = (x0 - bx0) / T; tx <= (x1 - 1 - bx0) / T; ++tx, hdr += 2)
                    compListData[static_cast<size_t>(hdr[0] + hdr[1]++)] = index;
            }
        }

        const Surface &surf = surfaces[static_cast<size_t>(ds.surface)];
        const bool depthTest = ds.depth >= 0 && ds.depthFunc != GL_ALWAYS;
        int32_t ui[10][4];
        std::memcpy(ui, ds.ui, sizeof(ui));
        ui[4][2] = 0;
        const Variant *var = variantFor(ds, ui, false, hwFilter, depthTest ? 2 + static_cast<int>(ds.depthFunc - GL_NEVER) : 1);
        if (!var)
            return false;

        // Storage buffers re-specified each run: the driver hands out fresh storage instead of waiting for the
        // previous dispatch to finish reading.
        if (!compTiles)
        {
            glGenBuffers(1, &compTiles);
            glGenBuffers(1, &compList);
            glGenBuffers(1, &compSprites);
        }
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, compSprites);
        glBufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(compSpriteData.size() * sizeof(uint32_t)),
                     compSpriteData.data(), GL_STREAM_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, compSprites);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, compTiles);
        glBufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(compTileData.size() * sizeof(int32_t)),
                     compTileData.data(), GL_STREAM_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, compTiles);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, compList);
        glBufferData(GL_SHADER_STORAGE_BUFFER, static_cast<GLsizeiptr>(compListData.size() * sizeof(uint32_t)),
                     compListData.data(), GL_STREAM_DRAW);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, compList);
        glActiveTexture(GL_TEXTURE5);
        glBindTexture(GL_TEXTURE_2D, depthTest ? surfaces[static_cast<size_t>(ds.depth)].tex : emptyTex);
        glActiveTexture(GL_TEXTURE0);

        // The target is read through uCur (each invocation reads only the pixels it writes) and written as an image.
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, surf.tex);
        glActiveTexture(GL_TEXTURE0);
        glBindImageTexture(0, surf.tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
        if (var->program != currentProgram)
        {
            glUseProgram(var->program);
            currentProgram = var->program;
        }
        bindFilter(hwFilter, ui, ds.uf[2][3] > 0.5f);
        glUniform4iv(var->locI, 10, &ui[0][0]);
        glUniform4fv(var->locF, 3, &ds.uf[0][0]);
        glUniform4i(var->locComp, bx0, by0, 0, ds.colorMask);
        glUniform2i(var->locBoxEnd, bx1, by1);
        glDispatchCompute(static_cast<GLuint>(tw), static_cast<GLuint>(th), 1u);
        // Later draws sample, fetch or blend over what it wrote.
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                        GL_TEXTURE_UPDATE_BARRIER_BIT | GL_PIXEL_BUFFER_BARRIER_BIT);
        ++compRuns;
        compSpritesDrawn += n;
        if (g_options_stats && (compRuns & 1023u) == 0u)
            std::fprintf(stderr, "[gs:gpu:composite] runs=%llu sprites=%llu\n", (unsigned long long)compRuns,
                         (unsigned long long)compSpritesDrawn);
        return true;
    }

    // ---- Native-resolution pass for layered translucent draws (PS2X_GS_FOG_LOWRES) ----
    // A blend whose factors do not read the destination is affine in it: after the whole draw a pixel holds
    // F + T * D, D being what it held before. The draw runs twice at scale 1 into float targets, once over 0 (giving
    // F) and once over 1 (giving F + T); two passes then apply that to the scaled target: D *= T, D += F. Depth is
    // tested against a nearest copy of the scaled depth. Only the draw's own coverage and texture detail lose
    // resolution; what lies under it keeps its full resolution.
    GLuint lowTexF = 0u, lowTexT = 0u, lowDepth = 0u, lowFboF = 0u, lowFboT = 0u, lowProgram = 0u;
    GLint locLowF = -1, locLowT = -1, locLowSize = -1, locLowMode = -1;
    uint32_t lowW = 0u, lowH = 0u;
    bool lowBroken = false;
    uint64_t lowDraws = 0u;

    static bool affineFactor(GLenum f)
    {
        return f == GL_ZERO || f == GL_ONE || f == GL_SRC_ALPHA || f == GL_ONE_MINUS_SRC_ALPHA || f == GL_SRC_COLOR ||
               f == GL_ONE_MINUS_SRC_COLOR || f == GL_CONSTANT_ALPHA || f == GL_ONE_MINUS_CONSTANT_ALPHA ||
               f == GL_CONSTANT_COLOR || f == GL_ONE_MINUS_CONSTANT_COLOR;
    }

    bool lowResEligible(const Command &c) const
    {
        if (!g_lowResFog || kScale < 2 || lowBroken || !replayVerts || c.skin)
            return false;
        const DrawState &ds = c.draw;
        if (ds.accurate || !ds.blend || ds.depthWrite || ds.topology != 0 || ds.afail != 0 ||
            (ds.texId & kTexFromSurface) != 0u)
            return false;
        if (ds.equation != GL_FUNC_ADD && ds.equation != GL_FUNC_SUBTRACT && ds.equation != GL_FUNC_REVERSE_SUBTRACT)
            return false;
        if (!affineFactor(ds.srcRgb) || !affineFactor(ds.dstRgb))
            return false;
        const double boxArea = static_cast<double>(std::max(0, c.box[2] - c.box[0] + 1)) * std::max(0, c.box[3] - c.box[1] + 1);
        if (boxArea < 20000.0)
            return false;
        const std::vector<GpuVertex> &v = *replayVerts;
        double area = 0.0;
        for (uint32_t i = 0; i + 2 < c.count && c.first + i + 2 < v.size(); i += 3)
        {
            const GpuVertex &a = v[c.first + i], &b = v[c.first + i + 1], &d = v[c.first + i + 2];
            area += std::fabs((b.x - a.x) * (d.y - a.y) - (d.x - a.x) * (b.y - a.y)) * 0.5;
        }
        return area >= 3.0 * boxArea; // at least three layers deep on average
    }

    // Binds the F target at scale 1 with the draw's depth copied in; false when the targets cannot be made.
    bool lowResPrepare(const DrawState &ds, const Surface &surf)
    {
        if (surf.w > lowW || surf.h > lowH || !lowTexF)
        {
            lowW = std::max(lowW, surf.w);
            lowH = std::max(lowH, surf.h);
            for (GLuint *t : {&lowTexF, &lowTexT, &lowDepth})
            {
                if (*t)
                    glDeleteTextures(1, t);
                glGenTextures(1, t);
                glBindTexture(GL_TEXTURE_2D, *t);
                if (t == &lowDepth)
                    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, static_cast<GLsizei>(lowW), static_cast<GLsizei>(lowH), 0,
                                 GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
                else
                    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, static_cast<GLsizei>(lowW), static_cast<GLsizei>(lowH), 0, GL_RGBA,
                                 GL_HALF_FLOAT, nullptr);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, t == &lowDepth ? GL_NEAREST : GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, t == &lowDepth ? GL_NEAREST : GL_LINEAR);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            }
            for (GLuint *f : {&lowFboF, &lowFboT})
            {
                if (!*f)
                    glGenFramebuffers(1, f);
                glBindFramebuffer(GL_FRAMEBUFFER, *f);
                glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, f == &lowFboF ? lowTexF : lowTexT, 0);
                glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, lowDepth, 0);
                if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
                {
                    std::fprintf(stderr, "[gs:gpu] native-resolution fog off: float targets are not renderable here\n");
                    lowBroken = true;
                    return false;
                }
            }
        }
        if (!lowProgram)
        {
            static const char *kVs = R"(#version 300 es
void main()
{
    vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
    gl_Position = vec4(p, 0.0, 1.0);
})";
            static const char *kFs = R"(#version 300 es
precision highp float;
uniform highp sampler2D uF; // the draw over 0
uniform highp sampler2D uT; // the draw over 1
uniform vec2 uSize;         // their allocated size, in GS pixels
uniform int uMode;          // 0: T = (over 1) - (over 0), 1: F
out vec4 oColor;
void main()
{
    vec2 uv = gl_FragCoord.xy / (uSize * float(SCALE));
    vec4 f = texture(uF, uv);
    oColor = uMode == 0 ? clamp(texture(uT, uv) - f, 0.0, 1.0) : f;
})";
            const GLuint vs = compile(GL_VERTEX_SHADER, kVs);
            const GLuint fs = compile(GL_FRAGMENT_SHADER, kFs);
            if (!vs || !fs)
            {
                lowBroken = true;
                return false;
            }
            lowProgram = glCreateProgram();
            glAttachShader(lowProgram, vs);
            glAttachShader(lowProgram, fs);
            glLinkProgram(lowProgram);
            glDeleteShader(vs);
            glDeleteShader(fs);
            locLowF = glGetUniformLocation(lowProgram, "uF");
            locLowT = glGetUniformLocation(lowProgram, "uT");
            locLowSize = glGetUniformLocation(lowProgram, "uSize");
            locLowMode = glGetUniformLocation(lowProgram, "uMode");
        }
        glDisable(GL_SCISSOR_TEST);
        if (ds.depth >= 0)
        {
            const Surface &dz = surfaces[static_cast<size_t>(ds.depth)];
            glBindFramebuffer(GL_READ_FRAMEBUFFER, fboFor(ds.surface, ds.depth));
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, lowFboF);
            const GLint w = static_cast<GLint>(std::min(dz.w, surf.w)), h = static_cast<GLint>(std::min(dz.h, surf.h));
            glBlitFramebuffer(0, 0, w * kScale, h * kScale, 0, 0, w, h, GL_DEPTH_BUFFER_BIT, GL_NEAREST);
        }
        glViewport(0, 0, static_cast<GLsizei>(surf.w), static_cast<GLsizei>(surf.h));
        return true;
    }

    // D *= T, then D += F, over the draw's scissor in the scaled target.
    void lowResComposite(const DrawState &ds, const Surface &surf)
    {
        glBindFramebuffer(GL_FRAMEBUFFER, fboFor(ds.surface, -1));
        glViewport(0, 0, static_cast<GLsizei>(surf.w * kScale), static_cast<GLsizei>(surf.h * kScale));
        glEnable(GL_SCISSOR_TEST);
        glScissor(ds.scissor[0] * kScale, ds.scissor[1] * kScale, (ds.scissor[2] - ds.scissor[0] + 1) * kScale,
                  (ds.scissor[3] - ds.scissor[1] + 1) * kScale);
        glDisable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glUseProgram(lowProgram);
        currentProgram = lowProgram;
        glBindSampler(0, 0u);
        glBindSampler(1, 0u);
        currentSampler = 0u;
        glUniform1i(locLowF, 0);
        glUniform1i(locLowT, 1);
        glUniform2f(locLowSize, static_cast<float>(lowW), static_cast<float>(lowH));
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, lowTexT);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, lowTexF);
        glEnable(GL_BLEND);
        glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);
        glUniform1i(locLowMode, 0);
        glBlendFuncSeparate(GL_ZERO, GL_SRC_COLOR, GL_ZERO, GL_SRC_ALPHA);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glUniform1i(locLowMode, 1);
        glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ONE, GL_ONE);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, emptyTex);
        glActiveTexture(GL_TEXTURE0);
        ++lowDraws;
    }

    void draw(const Command &c)
    {
        const DrawState &ds = c.draw;
        if (skinActive)
            glBindVertexArray(c.skin ? skinVao : vao);
        const GLint base = static_cast<GLint>(c.skin ? c.first : vboBase + c.first);
        const Surface &surf = surfaces[static_cast<size_t>(ds.surface)];
        glBindFramebuffer(GL_FRAMEBUFFER, fboFor(ds.surface, ds.depth));
        glViewport(0, 0, static_cast<GLsizei>(surf.w * kScale), static_cast<GLsizei>(surf.h * kScale));
        glEnable(GL_SCISSOR_TEST);
        glScissor(ds.scissor[0] * kScale, ds.scissor[1] * kScale, (ds.scissor[2] - ds.scissor[0] + 1) * kScale,
                  (ds.scissor[3] - ds.scissor[1] + 1) * kScale);
        if (ds.topology == 1 && kScale > 1)
            glLineWidth(static_cast<float>(kScale));
        if (ds.depth >= 0)
        {
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(static_cast<GLenum>(ds.depthFunc));
        }
        else
        {
            glDisable(GL_DEPTH_TEST);
        }
        if (ds.blend)
        {
            glEnable(GL_BLEND);
            glBlendEquationSeparate(ds.equation, GL_FUNC_ADD);
            glBlendFuncSeparate(ds.srcRgb, ds.dstRgb, GL_ONE, GL_ZERO);
            glBlendColor(0.0f, 0.0f, 0.0f, ds.blendConstAlpha);
        }
        else
        {
            glDisable(GL_BLEND);
        }
        if (dstIsTarget)
        {
            // Nothing samples the previous target from here on (the next accurate draw binds its own).
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, emptyTex);
            dstIsTarget = false;
        }
        glActiveTexture(GL_TEXTURE0);
        GLuint tex = emptyTex;
        if ((ds.texId & kTexFromSurface) != 0u)
        {
            const size_t sid = ds.texId & ~kTexFromSurface;
            if (sid < surfaces.size())
                tex = surfaces[sid].tex;
        }
        boundHd = false;
        boundPalette = false;
        if ((ds.texId & kTexFromSurface) == 0u && ds.texId != 0u)
        {
            const auto it = textures.find(ds.texId);
            if (it != textures.end())
            {
                tex = it->second.tex;
                boundHd = it->second.hd != 0u;
            }
            if (ds.clutId != 0u)
            {
                const auto pal = textures.find(ds.clutId);
                glActiveTexture(GL_TEXTURE2);
                glBindTexture(GL_TEXTURE_2D, pal != textures.end() ? pal->second.tex : emptyTex);
                glActiveTexture(GL_TEXTURE0);
                boundPalette = true;
            }
        }
        glBindTexture(GL_TEXTURE_2D, tex);

        const bool fetch = ds.accurate && fetchProgram != 0u;
        // GL filtering samples the same four texels where the wrap modes are GL's own; the rounding of the
        // weights differs by at most one level (PS2X_GS_HWFILTER=0: in the shader).
        const bool hwFilter = useHwFilter && useVariants && !boundPalette && ds.ui[0][2] != 0 && ds.ui[1][2] != 0 && ds.ui[1][0] < 2 &&
                              ds.ui[1][1] < 2 && ds.uf[2][2] < 0.5f;
        if (ds.accurate && composite(c, hwFilter))
        {
            lastComposited = true;
            return;
        }
        GLint uniI = -1, uniF = -1;
        auto selectProgram = [&](const int32_t modes[10][4])
        {
            const Variant *v = useVariants ? variantFor(ds, modes, fetch, hwFilter) : nullptr;
            const GLuint wanted = v ? v->program : fetch ? fetchProgram : program;
            if (wanted != currentProgram)
            {
                glUseProgram(wanted);
                currentProgram = wanted;
            }
            uniI = v ? v->locI : fetch ? locFetchI : locI;
            uniF = v ? v->locF : fetch ? locFetchF : locF;
            bindFilter(v != nullptr && hwFilter, modes, ds.uf[2][3] > 0.5f);
        };
        if (ds.accurate && !fetch && textureBarrier)
        {
            // The shader reads the target itself: each pixel once, by the fragment that writes it.
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, surf.tex);
            glActiveTexture(GL_TEXTURE0);
            textureBarrier();
            dstIsTarget = true;
        }
        else if (ds.accurate && !fetch)
        {
            // Destination copy of the pixels this command covers (its primitives do not overlap).
            const int32_t x0 = std::max(c.box[0], ds.scissor[0]);
            const int32_t y0 = std::max(c.box[1], ds.scissor[1]);
            const int32_t x1 = std::min(c.box[2], ds.scissor[2]);
            const int32_t y1 = std::min(c.box[3], ds.scissor[3]);
            if (scratchW < surf.w * kScale || scratchH < surf.h * kScale)
            {
                scratchW = std::max(scratchW, surf.w * kScale);
                scratchH = std::max(scratchH, surf.h * kScale);
                if (!scratch)
                    glGenTextures(1, &scratch);
                glBindTexture(GL_TEXTURE_2D, scratch);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(scratchW), static_cast<GLsizei>(scratchH), 0,
                             GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
                setNearest();
            }
            glActiveTexture(GL_TEXTURE1);
            glBindTexture(GL_TEXTURE_2D, scratch);
            if (x0 <= x1 && y0 <= y1)
                glCopyTexSubImage2D(GL_TEXTURE_2D, 0, x0 * kScale, y0 * kScale, x0 * kScale, y0 * kScale,
                                    (x1 - x0 + 1) * kScale, (y1 - y0 + 1) * kScale);
            glActiveTexture(GL_TEXTURE0);
        }

        int32_t ui[10][4];
        std::memcpy(ui, ds.ui, sizeof(ui));
        const GLenum mode = ds.topology == 1 ? GL_LINES : GL_TRIANGLES;
        auto setMask = [](int m) { glColorMask((m & 1) != 0, (m & 2) != 0, (m & 4) != 0, (m & 8) != 0); };

        if (lowResEligible(c) && lowResPrepare(ds, surf))
        {
            ui[4][2] = 0;
            selectProgram(ui);
            glUniform4iv(uniI, 10, &ui[0][0]);
            glUniform4fv(uniF, 3, &ds.uf[0][0]);
            glDepthMask(GL_FALSE);
            for (int pass = 0; pass < 2; ++pass)
            {
                glBindFramebuffer(GL_FRAMEBUFFER, pass == 0 ? lowFboF : lowFboT);
                glDisable(GL_SCISSOR_TEST);
                setMask(15);
                const GLfloat clear[4] = {pass * 1.0f, pass * 1.0f, pass * 1.0f, pass * 1.0f};
                glClearBufferfv(GL_COLOR, 0, clear);
                glEnable(GL_SCISSOR_TEST);
                glScissor(ds.scissor[0], ds.scissor[1], ds.scissor[2] - ds.scissor[0] + 1, ds.scissor[3] - ds.scissor[1] + 1);
                setMask(ds.colorMask);
                glDrawArrays(mode, base, static_cast<GLsizei>(c.count));
            }
            lowResComposite(ds, surf);
            return;
        }

        // Pass 0: pixels that pass the alpha test (all pixels without one).
        ui[4][2] = 0;
        selectProgram(ui);
        glUniform4iv(uniI, 10, &ui[0][0]);
        glUniform4fv(uniF, 3, &ds.uf[0][0]);
        setMask(ds.colorMask);
        glDepthMask(ds.depthWrite ? GL_TRUE : GL_FALSE);
        glDrawArrays(mode, base, static_cast<GLsizei>(c.count));

        // Pass 1: TEST.AFAIL for pixels that fail it.
        if (ds.afail != 0)
        {
            ui[4][2] = 1;
            selectProgram(ui);
            glUniform4iv(uniI, 10, &ui[0][0]);
            glUniform4fv(uniF, 3, &ds.uf[0][0]);
            int mask = ds.colorMask;
            bool zwrite = false;
            switch (ds.afail)
            {
            case 2: // ZB_ONLY
                mask = 0;
                zwrite = ds.depthWrite != 0;
                break;
            case 3: // RGB_ONLY (FB_ONLY unless the frame is 32-bit)
                if (ds.ct32)
                    mask &= 0x7;
                break;
            default: // FB_ONLY
                break;
            }
            setMask(mask);
            glDepthMask(zwrite ? GL_TRUE : GL_FALSE);
            glDrawArrays(mode, base, static_cast<GLsizei>(c.count));
        }
    }

    // PS2X_GS_GPUPROF=<first>-<last>: GPU time per kind of command over those presents (GL_EXT_disjoint_timer_query),
    // printed after the last. Each command waits for its own query, so the replay runs slowly.
    struct ProfKind
    {
        double ms = 0.0;
        uint64_t n = 0u, px = 0u, verts = 0u;
        double area = 0.0; // summed triangle area in GS pixels (overdraw = area / px)
    };
    std::map<std::string, ProfKind> profKinds;
    uint64_t profPresent = 0u;
    GLuint profQuery = 0u;
    std::string profKey;
    bool lastComposited = false; // the profiler's tag for a draw the compositor took
    bool profiling()
    {
        static const std::pair<uint64_t, uint64_t> range = [] {
            const char *v = std::getenv("PS2X_GS_GPUPROF");
            unsigned long long a = 0, b = 0;
            if (!v || std::sscanf(v, "%llu-%llu", &a, &b) != 2)
                return std::make_pair(uint64_t{1}, uint64_t{0});
            return std::make_pair(static_cast<uint64_t>(a), static_cast<uint64_t>(b));
        }();
        return profPresent >= range.first && profPresent <= range.second;
    }
    void profBegin(const Command &c)
    {
        if (!profQuery)
            glGenQueries(1, &profQuery);
        static const char *names[] = {"create", "refreshColor", "refreshDepth", "upload", "delete", "draw", "clear", "reset", "snapshot"};
        profKey = names[static_cast<int>(c.type)];
        if (c.type == Command::Type::Draw)
        {
            const DrawState &ds = c.draw;
            char k[320];
            const int64_t px = static_cast<int64_t>(std::max(0, c.box[2] - c.box[0] + 1)) * std::max(0, c.box[3] - c.box[1] + 1);
            std::snprintf(k, sizeof(k), " topo=%d spr=%d acc=%d blend=%d rt=%d zw=%d zt=%d afail=%d fog=%d ct16=%d tex=%d alu=%d,%d,%d,%d lin=%d wrap=%d,%d tex=%dx%d mip=%d surf=%d box=%s", ds.topology,
                          ds.sprite, ds.accurate, ds.blend ? 1 : 0, (ds.texId & kTexFromSurface) ? 1 : 0, ds.depthWrite ? 1 : 0,
                          ds.depth >= 0 ? 1 : 0, ds.afail, ds.ui[3][3], ds.ui[5][3], ds.texId != 0 ? 1 : 0,
                          ds.ui[7][0], ds.ui[7][1], ds.ui[7][2], ds.ui[7][3], ds.ui[0][2], ds.ui[1][0], ds.ui[1][1], ds.ui[0][0],
                          ds.ui[0][1], ds.uf[2][3] > 0.5f ? 1 : 0, ds.surface,
                          px >= 200000 ? "full" : px >= 20000 ? "big" : px >= 2000 ? "mid" : "small");
            profKey += k;
        }
        glBeginQuery(0x88BF /* GL_TIME_ELAPSED_EXT */, profQuery);
    }
    void profEnd(const Command &c, const std::vector<GpuVertex> &verts)
    {
        glEndQuery(0x88BF);
        if (c.type == Command::Type::Draw)
            profKey += lastComposited ? " composited" : "";
        lastComposited = false;
        GLuint ns = 0u;
        glGetQueryObjectuiv(profQuery, GL_QUERY_RESULT, &ns);
        ProfKind &k = profKinds[profKey];
        k.ms += ns / 1.0e6;
        ++k.n;
        if (c.type == Command::Type::Draw)
        {
            k.px += static_cast<uint64_t>(std::max(0, c.box[2] - c.box[0] + 1)) * std::max(0, c.box[3] - c.box[1] + 1);
            k.verts += c.count;
            if (c.type == Command::Type::Draw && c.draw.topology == 0 && !c.skin)
                for (uint32_t i = 0; i + 2 < c.count && c.first + i + 2 < verts.size(); i += 3)
                {
                    const GpuVertex &a = verts[c.first + i], &b = verts[c.first + i + 1], &d = verts[c.first + i + 2];
                    k.area += std::fabs((b.x - a.x) * (d.y - a.y) - (d.x - a.x) * (b.y - a.y)) * 0.5;
                }
        }
    }
    void profPresented()
    {
        ++profPresent;
        {
            if (!profiling() && !profKinds.empty())
            {
                std::vector<std::pair<std::string, ProfKind>> v(profKinds.begin(), profKinds.end());
                std::sort(v.begin(), v.end(), [](const auto &a, const auto &b) { return a.second.ms > b.second.ms; });
                double total = 0.0;
                for (const auto &e : v)
                    total += e.second.ms;
                std::fprintf(stderr, "[gs:gpu:prof] total %.1f ms\n", total);
                for (size_t i = 0; i < v.size() && i < 40u; ++i)
                    std::fprintf(stderr, "[gs:gpu:prof] %8.2f ms %7llu x %11llu px %9llu verts over %.1f  %s\n", v[i].second.ms,
                                 (unsigned long long)v[i].second.n, (unsigned long long)v[i].second.px,
                                 (unsigned long long)v[i].second.verts,
                                 v[i].second.px ? v[i].second.area / static_cast<double>(v[i].second.px) : 0.0, v[i].first.c_str());
                profKinds.clear();
            }
        }
    }

    bool initSkin()
    {
        if (skinProgram || skinFailed)
            return skinProgram != 0u;
        skinFailed = true;
        const GLuint vs = compile(GL_VERTEX_SHADER, kSkinVertexShader);
        const GLuint fs = compile(GL_FRAGMENT_SHADER, kSkinFragmentShader);
        if (!vs || !fs)
            return false;
        const GLuint prog = glCreateProgram();
        glAttachShader(prog, vs);
        glAttachShader(prog, fs);
        const char *varyings[] = {"oPos", "oCol", "oSTQ", "oFog"};
        glTransformFeedbackVaryings(prog, 4, varyings, GL_INTERLEAVED_ATTRIBS);
        glLinkProgram(prog);
        glDeleteShader(vs);
        glDeleteShader(fs);
        GLint ok = GL_FALSE;
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (ok != GL_TRUE)
        {
            char log[2048] = {};
            glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
            std::fprintf(stderr, "[gs:gpu] skinning program link failed: %s\n", log);
            glDeleteProgram(prog);
            return false;
        }
        skinProgram = prog;
        glUseProgram(prog);
        glUniform1i(glGetUniformLocation(prog, "uSkinData"), 6);
        glUniform1i(glGetUniformLocation(prog, "uSkinSlots"), 7);
        glUseProgram(0);
        glGenBuffers(1, &skinVbo);
        glGenVertexArrays(1, &skinEmptyVao);
        glGenVertexArrays(1, &skinVao);
        glBindVertexArray(skinVao);
        glBindBuffer(GL_ARRAY_BUFFER, skinVbo);
        const GLsizei stride = sizeof(GpuVertex);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void *>(offsetof(GpuVertex, x)));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, GL_FALSE, stride, reinterpret_cast<void *>(offsetof(GpuVertex, r)));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, reinterpret_cast<void *>(offsetof(GpuVertex, s)));
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 1, GL_UNSIGNED_BYTE, GL_FALSE, stride, reinterpret_cast<void *>(offsetof(GpuVertex, fog)));
        glBindVertexArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glGenTextures(1, &skinDataTex);
        glGenTextures(1, &skinSlotTex);
        const uint32_t black = 0u;
        glGenTextures(1, &skinFboTex);
        glBindTexture(GL_TEXTURE_2D, skinFboTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, &black);
        setNearest();
        glGenFramebuffers(1, &skinFbo);
        glBindFramebuffer(GL_FRAMEBUFFER, skinFbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, skinFboTex, 0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0u);
        skinFailed = false;
        std::fprintf(stderr, "[gs:gpu] skinning pass ready (transform feedback)\n");
        return true;
    }

    // Uploads `words` (4 per texel for RGBA32UI, 2 for RG32UI) into a 2048-wide integer texture on unit `unit`,
    // padding `words` to whole rows.
    static void uploadRows(GLuint tex, uint32_t &rows, GLenum unit, bool rg, ps2x::skin::Words &words)
    {
        const uint32_t per = rg ? 2u : 4u;
        const uint32_t need = static_cast<uint32_t>((words.size() / per + 2047u) / 2048u);
        words.resize(static_cast<size_t>(need) * 2048u * per, 0u);
        glActiveTexture(unit);
        glBindTexture(GL_TEXTURE_2D, tex);
        const GLenum internal = rg ? GL_RG32UI : GL_RGBA32UI, format = rg ? GL_RG_INTEGER : GL_RGBA_INTEGER;
        if (need > rows)
        {
            rows = std::max(need, rows + rows / 2u);
            glTexImage2D(GL_TEXTURE_2D, 0, static_cast<GLint>(internal), 2048, static_cast<GLsizei>(rows), 0, format,
                         GL_UNSIGNED_INT, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        }
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2048, static_cast<GLsizei>(need), format, GL_UNSIGNED_INT, words.data());
    }

    // Runs the skinning shader over every slot: skinVbo then holds the skinned draws' vertices (Command::skin).
    bool skinPass(ps2x::skin::Words &data, ps2x::skin::Words &slots)
    {
        if (!initSkin())
            return false;
        if (skinExpect)
            while (glGetError() != GL_NO_ERROR)
            {
            }
        const uint32_t n = static_cast<uint32_t>(slots.size() / 2u);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
        const uint64_t t0 = nowNs();
        uploadRows(skinDataTex, skinDataRows, GL_TEXTURE6, false, data);
        const uint64_t t1 = nowNs();
        uploadRows(skinSlotTex, skinSlotRows, GL_TEXTURE7, true, slots);
        const uint64_t t2 = nowNs();
        glActiveTexture(GL_TEXTURE0);
        const size_t bytes = static_cast<size_t>(n) * sizeof(GpuVertex);
        glBindVertexArray(skinEmptyVao);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, skinVbo);
        // New storage every pass (the streaming path browsers handle best), as large as the biggest pass so far.
        skinVboBytes = std::max(skinVboBytes, bytes);
        glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, static_cast<GLsizeiptr>(skinVboBytes), nullptr, GL_STREAM_COPY);
        glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, skinVbo);
        glUseProgram(skinProgram);
        currentProgram = skinProgram;
        glBindFramebuffer(GL_FRAMEBUFFER, skinFbo);
        const uint64_t t3 = nowNs();
        glEnable(GL_RASTERIZER_DISCARD);
        glBeginTransformFeedback(GL_POINTS);
        glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(n));
        glEndTransformFeedback();
        glDisable(GL_RASTERIZER_DISCARD);
        glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0u);
        glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, 0u);
        const uint64_t t4 = nowNs();
        skinTime[0] += t1 - t0, skinTime[1] += t2 - t1, skinTime[2] += t3 - t2, skinTime[3] += t4 - t3;
        skinTime[4] += n;
        if (++skinPasses % 600u == 0u)
        {
            std::fprintf(stderr, "[gpuskin] pass: %llu passes, %.1f vertices each; ms per pass: data %.3f slots %.3f buffer %.3f draw %.3f\n",
                         (unsigned long long)skinPasses, skinTime[4] / 600.0, skinTime[0] / 6.0e8, skinTime[1] / 6.0e8,
                         skinTime[2] / 6.0e8, skinTime[3] / 6.0e8);
            std::fill(std::begin(skinTime), std::end(skinTime), 0.0);
        }
        if (skinExpect)
        {
            static int shown = 0;
            const GLenum e = glGetError();
            if (e != GL_NO_ERROR && shown++ < 5)
                std::fprintf(stderr, "[gpuskin] GL error 0x%x after the skinning pass (%u vertices)\n", e, n);
        }
        return true;
    }

    const std::vector<GpuVertex> *skinExpect = nullptr;
    void compareSkin(const std::vector<GpuVertex> &want)
    {
#if !defined(__EMSCRIPTEN__)
        std::vector<GpuVertex> got(want.size());
        glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, skinVbo);
        void *p = glMapBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, static_cast<GLsizeiptr>(got.size() * sizeof(GpuVertex)), GL_MAP_READ_BIT);
        if (p)
        {
            std::memcpy(got.data(), p, got.size() * sizeof(GpuVertex));
            glUnmapBuffer(GL_TRANSFORM_FEEDBACK_BUFFER);
        }
        glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, 0u);
        static uint64_t n = 0u, bad = 0u;
        static int shown = 0;
        float worst[4] = {0, 0, 0, 0}; // xy, z, rgba, stq (relative)
        for (size_t i = 0; i < want.size(); ++i)
        {
            const GpuVertex &a = want[i], &b = got[i];
            const float dxy = std::max(std::fabs(a.x - b.x), std::fabs(a.y - b.y));
            const float dz = std::fabs(a.z - b.z);
            const float dc = static_cast<float>(std::max({std::abs(a.r - b.r), std::abs(a.g - b.g), std::abs(a.b - b.b), std::abs(a.a - b.a), std::abs(a.fog - b.fog)}));
            const float ds = std::max({std::fabs(a.s - b.s), std::fabs(a.t - b.t), std::fabs(a.q - b.q)}) / std::max(1e-6f, std::fabs(a.q));
            worst[0] = std::max(worst[0], dxy), worst[1] = std::max(worst[1], dz), worst[2] = std::max(worst[2], dc), worst[3] = std::max(worst[3], ds);
            ++n;
            if (dxy > 0.25f || dc > 2.0f || ds > 1e-3f)
            {
                ++bad;
                if (shown++ < 12)
                    std::fprintf(stderr, "[gpuskin] slot %zu: cpu xyz %.3f %.3f %.1f rgba %u %u %u %u f %u stq %g %g %g | gpu xyz %.3f %.3f %.1f rgba %u %u %u %u f %u stq %g %g %g\n", i,
                                 a.x, a.y, a.z, a.r, a.g, a.b, a.a, a.fog, a.s, a.t, a.q, b.x, b.y, b.z, b.r, b.g, b.b, b.a, b.fog, b.s, b.t, b.q);
            }
        }
        static uint64_t lastPrint = 0u;
        if (n - lastPrint > 2000000u)
        {
            lastPrint = n;
            std::fprintf(stderr, "[gpuskin] shader check: %llu vertices, %llu off; this pass worst xy %.3f px z %.1f rgba %.0f stq %.2e\n",
                         (unsigned long long)n, (unsigned long long)bad, worst[0], worst[1], worst[2], worst[3]);
        }
#else
        (void)want;
#endif
    }

    void replay(std::vector<Command> &cmds, const std::vector<GpuVertex> &verts, ps2x::skin::Words &skinData,
                ps2x::skin::Words &skinSlots)
    {
        if (!init())
            return;
        const size_t skinVertices = skinSlots.size() / 2u; // skinPass pads the slots to whole texture rows
        skinActive = !skinSlots.empty() && skinPass(skinData, skinSlots);
        if (skinActive && skinExpect && skinExpect->size() == skinVertices)
            compareSkin(*skinExpect);
        if (!skinSlots.empty() && !skinActive) // no pass: the skinned draws have no vertices
            for (Command &c : cmds)
                if (c.skin)
                    c.count = 0u;
        replayVerts = &verts;
        glBindSampler(0, 0u);
        currentSampler = 0u;
        glUseProgram(program);
        currentProgram = program;
        glUniform1i(locTex, 0);
        glUniform1i(locDst, 1);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, emptyTex);
        glActiveTexture(GL_TEXTURE0);
        dstIsTarget = false;
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        const size_t bytes = verts.size() * sizeof(GpuVertex);
#if defined(__EMSCRIPTEN__)
        // WebGL: new storage holding exactly this batch's vertices. Writing part of a big buffer that earlier draws
        // still read (bufferSubData) makes ANGLE on Direct3D copy or wait for the whole buffer; replacing it is the
        // cheap streaming path in browsers.
        vboBase = 0u;
        if (bytes != 0u)
            glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(bytes), verts.data(), GL_STREAM_DRAW);
#else
        // One big buffer written front to back; its storage is replaced only when it is full, so an upload
        // neither waits on draws still reading earlier parts nor allocates.
        if (vboUsed + bytes > vboCapacity)
        {
            vboCapacity = std::max<size_t>(std::max(bytes, vboCapacity), size_t{16} << 20u);
            vboUsed = 0u;
            glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vboCapacity), nullptr, GL_STREAM_DRAW);
        }
        vboBase = static_cast<uint32_t>(vboUsed / sizeof(GpuVertex));
        if (bytes != 0u)
        {
            void *dst = glMapBufferRange(GL_ARRAY_BUFFER, static_cast<GLintptr>(vboUsed), static_cast<GLsizeiptr>(bytes),
                                         GL_MAP_WRITE_BIT | GL_MAP_UNSYNCHRONIZED_BIT | GL_MAP_INVALIDATE_RANGE_BIT);
            if (dst)
            {
                std::memcpy(dst, verts.data(), bytes);
                glUnmapBuffer(GL_ARRAY_BUFFER);
            }
            else
                glBufferSubData(GL_ARRAY_BUFFER, static_cast<GLintptr>(vboUsed), static_cast<GLsizeiptr>(bytes), verts.data());
            vboUsed += bytes;
        }
#endif
        glPixelStorei(GL_UNPACK_ALIGNMENT, 4);

        for (Command &c : cmds)
        {
            const bool prof = profiling();
            if (prof)
                profBegin(c);
            switch (c.type)
            {
            case Command::Type::ResetAll:
                resetAll();
                break;
            case Command::Type::CreateSurface:
                createSurface(c);
                break;
            case Command::Type::RefreshColor:
            case Command::Type::RefreshDepth:
            {
                const Surface &s = surfaces[static_cast<size_t>(c.surface)];
                if (kScale > 1)
                {
                    upscaleRefresh(c, s);
                    break;
                }
                glBindTexture(GL_TEXTURE_2D, s.tex);
                glTexSubImage2D(GL_TEXTURE_2D, 0, static_cast<GLint>(c.x), static_cast<GLint>(c.y),
                                static_cast<GLsizei>(c.w), static_cast<GLsizei>(c.h),
                                s.depth ? GL_DEPTH_COMPONENT : GL_RGBA, s.depth ? GL_FLOAT : GL_UNSIGNED_BYTE,
                                c.pixels.data());
                break;
            }
            case Command::Type::UploadTexture:
            {
                Texture &t = textures[c.id];
                // High-resolution glyphs need the shader variants (HD_TEX); without them the texture stays as decoded.
                const uint32_t k = c.hd > 1u && useVariants ? c.hd : 1u;
                const bool r8 = !c.indexes.empty();
                if (!t.tex && k == 1u && c.mips.empty())
                {
                    const auto pooled = texturePool.find(poolKey(c.fullW, c.fullH, r8));
                    if (pooled != texturePool.end() && !pooled->second.empty())
                    {
                        t.tex = pooled->second.back();
                        pooled->second.pop_back();
                        t.w = c.fullW;
                        t.h = c.fullH;
                        t.r8 = r8;
                        texturePoolBytes -= static_cast<uint64_t>(t.w) * t.h * (r8 ? 1u : 4u);
                    }
                }
                if (!t.tex)
                    glGenTextures(1, &t.tex);
                glBindTexture(GL_TEXTURE_2D, t.tex);
                if (t.w != c.fullW * k || t.h != c.fullH * k || t.r8 != r8)
                {
                    glTexImage2D(GL_TEXTURE_2D, 0, r8 ? GL_R8 : GL_RGBA8, static_cast<GLsizei>(c.fullW * k),
                                 static_cast<GLsizei>(c.fullH * k), 0, r8 ? GL_RED : GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
                    setNearest();
                    t.w = c.fullW * k;
                    t.h = c.fullH * k;
                    t.r8 = r8;
                }
                t.hd = k > 1u ? k : 0u;
                if (r8)
                {
                    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
                    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, static_cast<GLsizei>(c.w), static_cast<GLsizei>(c.h), GL_RED,
                                    GL_UNSIGNED_BYTE, c.indexes.data());
                    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
                }
                else
                    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, static_cast<GLsizei>(c.w * k), static_cast<GLsizei>(c.h * k),
                                    GL_RGBA, GL_UNSIGNED_BYTE, k > 1u ? c.hdPixels.data() : c.pixels.data());
                if (!c.mips.empty())
                {
                    t.mipped = true;
                    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, static_cast<GLint>(c.mips.size()));
                    for (size_t l = 1; l <= c.mips.size(); ++l)
                    {
                        const GLsizei lw = static_cast<GLsizei>(std::max<uint32_t>(c.fullW >> l, 1u));
                        const GLsizei lh = static_cast<GLsizei>(std::max<uint32_t>(c.fullH >> l, 1u));
                        glTexImage2D(GL_TEXTURE_2D, static_cast<GLint>(l), GL_RGBA8, lw, lh, 0, GL_RGBA, GL_UNSIGNED_BYTE, c.mips[l - 1].data());
                    }
                }
                break;
            }
            case Command::Type::DeleteTexture:
            {
                const auto it = textures.find(c.id);
                if (it != textures.end())
                {
                    Texture &t = it->second;
                    const uint64_t bytes = static_cast<uint64_t>(t.w) * t.h * (t.r8 ? 1u : 4u);
                    if (t.tex && !t.mipped && t.hd == 0u && t.w != 0u && texturePoolBytes + bytes <= kTexturePoolMaxBytes)
                    {
                        texturePool[poolKey(t.w, t.h, t.r8)].push_back(t.tex);
                        texturePoolBytes += bytes;
                    }
                    else
                        glDeleteTextures(1, &t.tex);
                    textures.erase(it);
                }
                break;
            }
            case Command::Type::Clear:
            {
                const Surface &s = surfaces[static_cast<size_t>(c.surface)];
                glBindFramebuffer(GL_FRAMEBUFFER, fboFor(c.surface, -1));
                glViewport(0, 0, static_cast<GLsizei>(s.w * kScale), static_cast<GLsizei>(s.h * kScale));
                glEnable(GL_SCISSOR_TEST);
                glScissor(static_cast<GLint>(c.x * kScale), static_cast<GLint>(c.y * kScale), static_cast<GLsizei>(c.w * kScale),
                          static_cast<GLsizei>(c.h * kScale));
                glColorMask((c.colorMask & 1) != 0, (c.colorMask & 2) != 0, (c.colorMask & 4) != 0, (c.colorMask & 8) != 0);
                glClearColor(c.clear[0], c.clear[1], c.clear[2], c.clear[3]);
                glClear(GL_COLOR_BUFFER_BIT);
                break;
            }
            case Command::Type::Draw:
                draw(c);
                break;
            case Command::Type::Snapshot:
                snapshot(c);
                break;
            }
            if (prof)
                profEnd(c, verts);
            if (c.type == Command::Type::Snapshot)
                profPresented();
        }

        glBindVertexArray(0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDisable(GL_SCISSOR_TEST);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDepthMask(GL_TRUE);
        glUseProgram(0);
    }
};

// ============================================================================================
// GSGpuBackend
// ============================================================================================
namespace
{
    struct Options
    {
        bool stats = false;        // PS2X_GS_STATS=1
    };

    Options readOptions()
    {
        Options o;
        o.stats = envFlag("PS2X_GS_STATS");
        return o;
    }

    Options g_options;
    uint64_t g_presentCount = 0u;
}

// Authoritative-mode coordination between the GS producer thread (which owns the worker GL
// context) and the host thread (which presents). Everything is guarded by m_mutex.
// Authoritative mode: the GS front end (register decoding, vertex kick) stays on the EE thread and
// hands its backend calls, in order, to one thread that owns the GL worker context. Calls without a
// result are queued; calls with one wait until everything before them has run.
// PS2X_GS_THREAD=0 runs them on the calling thread instead.
namespace ps2x
{
    void startThreadProfiler(const char *thread); // thread_profiler.cpp
}

class GsCommandThread
{
public:
    explicit GsCommandThread(GSGpuBackend &backend) : m_backend(backend), m_ring(new uint8_t[kRing])
    {
#if defined(__EMSCRIPTEN__)
        // Direct display (PS2X_WEB_DIRECT=1): the thread is created owning the page's #screen canvas (moved there by
        // Emscripten's pthread_create on the browser's main thread) and draws each frame into it at the display's
        // refresh. On by default in the web build (ps2_settings.cpp switches(), since 2026-12-08): it measured the same
        // fps and browser CPU as posting bitmaps (docs/web-renderer-plan.md, section C), and posting a bitmap per
        // frame grew the browser's GPU process by ~8 KB a frame until a long session crashed it.
        // Otherwise: its own canvas, frames posted to the page as bitmaps (the fallback without support).
        const char *v = std::getenv("PS2X_WEB_DIRECT");
        if (v && std::strcmp(v, "1") == 0 && ps2x_gs_direct_supported())
        {
            pthread_attr_t attr;
            pthread_attr_init(&attr);
            pthread_attr_setstacksize(&attr, 8u << 20u);
            emscripten_pthread_attr_settransferredcanvases(&attr, "#screen");
            m_direct = true;
            m_hasPthread = pthread_create(&m_pthread, &attr, [](void *self) -> void *
                                          { static_cast<GsCommandThread *>(self)->run(); return nullptr; }, this) == 0;
            pthread_attr_destroy(&attr);
            if (!m_hasPthread)
            {
                m_direct = false;
                std::fprintf(stderr, "[gs:gpu] web: could not give #screen to the GS thread; frames go to the page as bitmaps\n");
            }
        }
        if (m_hasPthread)
            return;
#endif
        m_thread = std::thread([this] { run(); });
    }
    ~GsCommandThread()
    {
        m_quit.store(true);
        wake();
#if defined(__EMSCRIPTEN__)
        if (m_hasPthread)
        {
            pthread_join(m_pthread, nullptr);
            return;
        }
#endif
        m_thread.join();
    }
#if defined(__EMSCRIPTEN__)
    bool direct() const { return m_direct; }
    // Direct display: one task of the GS worker. Runs ring records for up to ~4 ms, then gives the browser its turn
    // (it shows what ps2x_gs_show drew); when the ring is empty, sleeps until a producer writes or 0.5 ms pass.
    void tick()
    {
        if (m_quit.load())
            pthread_exit(nullptr);
        if (m_idleSince != 0u)
        {
            ps2x::perf::gsIdleNs.fetch_add(nowNs() - m_idleSince, std::memory_order_relaxed);
            m_idleSince = 0u;
            m_sleeping.store(false);
        }
        const uint64_t t0 = nowNs();
        for (uint32_t n = 1u; runOne(); ++n)
        {
            if ((n & 31u) == 0u && nowNs() - t0 > 4'000'000u)
            {
                ps2x_gs_post_tick(this);
                return;
            }
        }
        idle();
        m_sleeping.store(true);
        const uint64_t r = m_consumed.load(std::memory_order_relaxed);
        if (r != m_written.load() || m_quit.load())
        {
            m_sleeping.store(false);
            ps2x_gs_post_tick(this);
            return;
        }
        m_idleSince = nowNs();
        ps2x_gs_wait_tick(this, writtenWord(), static_cast<int>(static_cast<uint32_t>(r)), 0.5);
    }
#endif
    // The id is kept: on Windows, std::thread::get_id() asks the OS each time (GetThreadId), and under Wine every
    // such call is a round trip to wineserver. here() runs on every GS call.
    bool here() const { return std::this_thread::get_id() == m_id.load(std::memory_order_relaxed); }

    void submit(const GSPrimitiveBatch &batch)
    {
        std::lock_guard<std::mutex> lock(m_producer);
        if (!m_haveState || std::memcmp(&m_state, &batch.state, sizeof(m_state)) != 0)
        {
            std::memcpy(static_cast<void *>(&m_state), &batch.state, sizeof(m_state));
            m_haveState = true;
            put(Type::State, &m_state, sizeof(m_state), nullptr, 0u);
        }
        put(Type::Draw, batch.vertices.data(), batch.vertexCount * static_cast<uint32_t>(sizeof(GSVertex)), nullptr, 0u);
        // Waking costs far more than a triangle: the thread is told about a run of them.
        if ((++m_draws & 127u) == 0u)
            wake();
    }
    // A run of triangles under one state: one lock, one state compare and one ring entry for all of them.
    void submitTriangles(const GSDrawState &state, const GSVertex *vertices, uint32_t count)
    {
        std::lock_guard<std::mutex> lock(m_producer);
        if (!m_haveState || std::memcmp(&m_state, &state, sizeof(m_state)) != 0)
        {
            std::memcpy(static_cast<void *>(&m_state), &state, sizeof(m_state));
            m_haveState = true;
            put(Type::State, &m_state, sizeof(m_state), nullptr, 0u);
        }
        put(Type::Triangles, vertices, count * 3u * static_cast<uint32_t>(sizeof(GSVertex)), nullptr, 0u);
        // Every 512 triangles: on the web each wake is a futex call, a tenth of the VU1 thread at 128. The thread
        // sleeps at most 0.5 ms when it is not woken.
        const uint32_t before = m_draws;
        m_draws += count;
        if ((before >> 9) != (m_draws >> 9))
            wake();
    }
    // A PACKED loop of triangles, decoded on the thread (gs_packed.h): the producer copies the packet as it is.
    void submitPacked(const GSDrawState &state, const GSPackedState &start, const uint8_t *data, const uint8_t *regs,
                      uint32_t nreg, uint32_t nloop, uint32_t vertices)
    {
        std::lock_guard<std::mutex> lock(m_producer);
        if (!m_haveState || std::memcmp(&m_state, &state, sizeof(m_state)) != 0)
        {
            std::memcpy(static_cast<void *>(&m_state), &state, sizeof(m_state));
            m_haveState = true;
            put(Type::State, &m_state, sizeof(m_state), nullptr, 0u);
        }
        PackedHeader ph;
        std::memcpy(static_cast<void *>(&ph.start), &start, sizeof(start));
        std::memcpy(ph.regs, regs, nreg);
        ph.nreg = nreg;
        ph.nloop = nloop;
        put(Type::Packed, &ph, sizeof(ph), data, nloop * nreg * 16u);
        const uint32_t before = m_draws;
        m_draws += vertices;
        if ((before >> 9) != (m_draws >> 9))
            wake();
    }
    // A skinPersp record (gs_skin.h), or a plainPersp one (gs_plain.h): decoded on the thread into the PACKED loop it
    // stands for.
    void submitSkinned(const GSDrawState &state, const GSPackedState &start, uint32_t bytes, void (*write)(const void *, uint8_t *),
                       const void *source, uint32_t nloop, bool plain)
    {
        std::lock_guard<std::mutex> lock(m_producer);
        if (!m_haveState || std::memcmp(&m_state, &state, sizeof(m_state)) != 0)
        {
            std::memcpy(static_cast<void *>(&m_state), &state, sizeof(m_state));
            m_haveState = true;
            put(Type::State, &m_state, sizeof(m_state), nullptr, 0u);
        }
        PackedHeader ph;
        std::memcpy(static_cast<void *>(&ph.start), &start, sizeof(start));
        ph.regs[0] = 2u, ph.regs[1] = 1u, ph.regs[2] = 4u;
        ph.nreg = 3u;
        ph.nloop = nloop;
        put(plain ? Type::Plain : Type::Skinned, &ph, sizeof(ph), bytes, write, source);
        const uint32_t before = m_draws;
        m_draws += nloop;
        if ((before >> 9) != (m_draws >> 9))
            wake();
    }
    void loadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) { post(Type::LoadClut, &tex0, sizeof(tex0), &texclut, sizeof(texclut)); }
    void beginTransfer(const GSTransferCommand &c) { post(Type::BeginTransfer, &c, sizeof(c)); }
    void upload(const uint8_t *data, uint32_t bytes)
    {
        for (uint32_t done = 0u; done < bytes;)
        {
            // Pieces that end on a pixel and a quadword in every format.
            const uint32_t n = std::min<uint32_t>(bytes - done, 48u * 4096u);
            post(Type::Upload, data + done, n);
            done += n;
        }
    }
    void textureFlush() { post(Type::TextureFlush, nullptr, 0u); }
    void finish() { post(Type::Finish, nullptr, 0u); }
    void latch(const GSPresentationRequest &request)
    {
        // At most one whole frame waits in the queue. Not on the VU1 thread (latches posted at the vertical blank's
        // place in its queue, ps2x::vblatch): waiting there held up the game's next frame (speed dips to ~90%); the
        // ring's size bounds it, and Present() shows the newest latch the worker ran.
        if (!ps2x::vu1thread::onWorker() && m_consumed.load(std::memory_order_acquire) < m_latchSeq)
        {
            const auto t0 = std::chrono::steady_clock::now();
            waitFor(m_latchSeq);
            const uint64_t ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            ps2x::perf::latchWaitNs.fetch_add(ns, std::memory_order_relaxed);
            if (ns > ps2x::perf::latchWaitMaxNs.load(std::memory_order_relaxed))
                ps2x::perf::latchWaitMaxNs.store(ns, std::memory_order_relaxed);
        }
        post(Type::Latch, &request, sizeof(request));
        m_latchSeq = m_written.load(std::memory_order_relaxed);
        wake();
    }
    void waitForLatch() { waitFor(m_latchSeq); }
    // Runs `fn` on the thread after everything queued so far.
    void call(std::function<void()> fn)
    {
        std::function<void()> *ptr = &fn;
        uint64_t seq;
        {
            std::lock_guard<std::mutex> lock(m_producer);
            put(Type::Call, &ptr, sizeof(ptr), nullptr, 0u);
            seq = m_written.load(std::memory_order_relaxed);
        }
        wake();
        waitFor(seq);
    }

private:
    struct PackedHeader { GSPackedState start; uint8_t regs[16]; uint32_t nreg; uint32_t nloop; };
    enum class Type : uint32_t { Skip, State, Draw, Triangles, Packed, Skinned, Plain, LoadClut, BeginTransfer, Upload, TextureFlush, Finish, Latch, Call };
    struct Header { uint32_t bytes; Type type; uint32_t payload; uint32_t pad; };
    static constexpr uint64_t kRing = 8u << 20u;

    void post(Type type, const void *a, uint32_t na, const void *b = nullptr, uint32_t nb = 0u)
    {
        std::lock_guard<std::mutex> lock(m_producer);
        put(type, a, na, b, nb);
        if ((++m_draws & 127u) == 0u || type == Type::Finish)
            wake();
    }
    void put(Type type, const void *a, uint32_t na, const void *b, uint32_t nb) // m_producer held
    {
        put(type, a, na, nb, nullptr, b);
    }
    // As above, with the `nb` bytes after `a` written in place by write(source, at) (or copied from `source` when
    // write is null): a record built straight into the ring is not copied twice.
    void put(Type type, const void *a, uint32_t na, uint32_t nb, void (*write)(const void *, uint8_t *), const void *source)
    {
        const uint32_t bytes = (static_cast<uint32_t>(sizeof(Header)) + na + nb + 15u) & ~15u;
        uint64_t w = m_written.load(std::memory_order_relaxed);
        const uint64_t tail = kRing - w % kRing;
        const uint64_t need = bytes <= tail ? bytes : tail + bytes;
        if (w + need - m_consumed.load(std::memory_order_acquire) > kRing)
        {
            const auto t0 = std::chrono::steady_clock::now();
            // Blocks until the thread has consumed another 1 MB (it notifies m_doneCv then): a sleep loop is a busy
            // loop on the web (Emscripten's nanosleep spins on the clock) and took a core from the browser's GPU process.
            while (w + need - m_consumed.load(std::memory_order_acquire) > kRing)
            {
                wake();
                std::unique_lock<std::mutex> lock(m_doneMutex);
                m_waiters.fetch_add(1);
                if (w + need - m_consumed.load() > kRing && !m_quit.load())
                    m_doneCv.wait_for(lock, std::chrono::milliseconds(1));
                m_waiters.fetch_sub(1);
            }
            ps2x::perf::ringFullNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()),
                                             std::memory_order_relaxed);
        }
        if (bytes > tail)
        {
            const Header skip{static_cast<uint32_t>(tail), Type::Skip, 0u, 0u};
            std::memcpy(m_ring.get() + w % kRing, &skip, sizeof(skip));
            w += tail;
        }
        uint8_t *p = m_ring.get() + w % kRing;
        const Header h{bytes, type, na + nb, 0u};
        std::memcpy(p, &h, sizeof(h));
        if (na != 0u)
            std::memcpy(p + sizeof(h), a, na);
        if (nb != 0u)
        {
            if (write)
                write(source, p + sizeof(h) + na);
            else
                std::memcpy(p + sizeof(h) + na, source, nb);
        }
        m_written.store(w + bytes, std::memory_order_release);
    }
    void wake()
    {
        if (!m_sleeping.load())
            return;
#if defined(__EMSCRIPTEN__)
        if (m_direct)
        {
            emscripten_futex_wake(writtenWord(), INT_MAX); // resolves the tick's Atomics.waitAsync
            return;
        }
#endif
        { std::lock_guard<std::mutex> lock(m_sleepMutex); }
        m_sleepCv.notify_one();
    }
    void waitFor(uint64_t seq)
    {
        if (m_consumed.load(std::memory_order_acquire) >= seq)
            return;
        wake();
        std::unique_lock<std::mutex> lock(m_doneMutex);
        m_waiters.fetch_add(1);
        while (m_consumed.load() < seq && !m_quit.load())
            m_doneCv.wait_for(lock, std::chrono::milliseconds(1));
        m_waiters.fetch_sub(1);
    }
    void run()
    {
        m_id.store(std::this_thread::get_id(), std::memory_order_relaxed);
        ThreadNaming::SetCurrentThreadName("GSThread");
#if defined(__linux__)
        ps2x::startThreadProfiler("gs"); // PS2X_PROFILE=1 PS2X_PROFILE_THREAD=gs
#endif
#if defined(__EMSCRIPTEN__)
        if (m_direct)
        {
            // Direct display: the thread returns to the browser between batches (tick()), which shows what it drew on
            // the page's canvas. Nothing here may need the stack after this.
            g_webDirect.store(EM_ASM_INT({ return GL.offscreenCanvases["screen"] ? 1 : 0; }) != 0);
            std::fprintf(stderr, "[gs:gpu] web: GS thread on the event loop, %s\n",
                         g_webDirect.load() ? "drawing frames straight into #screen" : "no #screen here: frames posted as bitmaps");
            ps2x_gs_post_tick(this);
            emscripten_exit_with_live_runtime();
        }
#endif
        while (!m_quit.load(std::memory_order_relaxed))
        {
            if (runOne())
                continue;
            idle();
            const uint64_t r = m_consumed.load(std::memory_order_relaxed);
            std::unique_lock<std::mutex> lock(m_sleepMutex);
            m_sleeping.store(true);
            if (r == m_written.load() && !m_quit.load())
            {
                const auto t0 = std::chrono::steady_clock::now();
                m_sleepCv.wait_for(lock, std::chrono::microseconds(500));
                ps2x::perf::gsIdleNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()),
                                               std::memory_order_relaxed);
            }
            m_sleeping.store(false);
        }
    }
    void idle()
    {
        if (m_waiters.load() != 0)
            notifyDone();
        m_backend.serviceIdle(); // presents and write-backs the host thread asked for
    }
    // Runs the next ring record; false when the ring is empty.
    bool runOne()
    {
        const uint64_t r = m_consumed.load(std::memory_order_relaxed);
        if (r == m_written.load(std::memory_order_acquire))
            return false;
        const uint8_t *p = m_ring.get() + r % kRing;
        Header h;
        std::memcpy(&h, p, sizeof(h));
        const uint8_t *d = p + sizeof(h);
        switch (h.type)
        {
        case Type::Skip:
            break;
        case Type::State:
            std::memcpy(static_cast<void *>(&m_batch.state), d, sizeof(m_batch.state));
            break;
        case Type::Draw:
            m_batch.vertexCount = static_cast<uint8_t>(h.payload / sizeof(GSVertex));
            std::memcpy(static_cast<void *>(m_batch.vertices.data()), d, h.payload);
            m_backend.Submit(m_batch);
            break;
        case Type::Triangles:
            m_backend.SubmitRun(m_batch, d, static_cast<uint32_t>(h.payload / (3u * sizeof(GSVertex))));
            break;
        case Type::Packed:
        case Type::Skinned:
        case Type::Plain:
        {
            PackedHeader ph;
            std::memcpy(static_cast<void *>(&ph), d, sizeof(ph));
            if (!m_packedRun)
                m_packedRun.reset(new GSVertex[kPackedRun * 3u]);
            GSVertex *run = m_packedRun.get();
            uint32_t n = 0u;
            const uint8_t *loops = d + sizeof(ph);
            uint32_t skipTris = 0u; // triangles already recorded (the shader path's first one)
            uint32_t triIndex = 0u;
            const bool unwrapAll = h.type == Type::Skinned && ph.start.count == 0u && ph.start.type == GS_PRIM_TRISTRIP;
            if (h.type == Type::Skinned)
                m_skinXyw.clear();
            if (h.type == Type::Plain)
            {
                m_skinXyw.clear(); // the program clips nothing it hands over: nothing to unwrap
#if !defined(__EMSCRIPTEN__)
                const unsigned int control = _mm_getcsr();
                _mm_setcsr(control | _MM_ROUND_TOWARD_ZERO | 0x8040u); // the VU's rounding, FTZ | DAZ
#endif
                const bool ok = ps2x::plain::decodeRecord(loops, h.payload - sizeof(ph), m_skinPacket);
#if !defined(__EMSCRIPTEN__)
                _mm_setcsr(control);
#endif
                if (!ok || m_skinPacket.size() != static_cast<size_t>(ph.nloop) * 48u)
                {
                    std::fprintf(stderr, "[gpuplain] bad record dropped\n");
                    break;
                }
                loops = m_skinPacket.data();
            }
            if (h.type == Type::Skinned)
            {
                if (!m_skinScratch)
                    m_skinScratch.reset(new uint8_t[16384]());
                // PS2X_GPU_SKIN_SHADER=1: the first triangle on the CPU (it sets up the draw), the strip on the GPU.
                static const bool shader = [] { const char *e = std::getenv("PS2X_GPU_SKIN_SHADER"); return e && *e == '1'; }();
                float sb[4];
                const ps2x::skin::Bounds vis = shader ? ps2x::skin::screenBounds(loops, h.payload - sizeof(ph), sb)
                                                      : ps2x::skin::kUnbounded;
                if (vis == ps2x::skin::kInvisible)
                {
                    ++m_skinInvisible; // the program would have drawn nothing
                    break;
                }
                if (shader && vis == ps2x::skin::kUnbounded)
                    ++m_skinWhy[2];
                if (vis == ps2x::skin::kBounded && ph.start.count == 0u && ph.start.type == GS_PRIM_TRISTRIP &&
                    ph.start.keepZ == gsKeepZFraction() && ph.nloop >= 3u)
                {
                    uint8_t head[3 * 48];
                    float headXyw[9];
                    GSPackedState s0 = ph.start;
                    GSVertex tri[3];
                    bool got = false;
                    const bool unwrap = ps2x::skin::decodeVertices(loops, h.payload - sizeof(ph), m_skinScratch.get(), 3u, head, headXyw);
                    gsDecodePacked(s0, head, ph.regs, ph.nreg, 3u, [&](const GSVertex *t)
                                   { std::memcpy(static_cast<void *>(tri), t, sizeof(tri)); got = true; });
                    if (got && unwrap && !skinUnwrap(tri, headXyw, 0u)) // behind the camera: the CPU path below drops it
                    {
                        got = false;
                        ++m_skinWhy[0];
                    }
                    if (got)
                    {
                        const int done = m_backend.SubmitSkinRun(m_batch, tri, loops, h.payload - sizeof(ph), ph.nloop - 2u, sb);
                        if (done == 1)
                        {
                            if ((++m_skinShaderRecords & 0xFFFFu) == 0u)
                                std::fprintf(stderr, "[gpuskin] shader: %llu records drawn by the pass, %llu on the CPU, %llu not drawn (outside the guard band)\n",
                                             (unsigned long long)m_skinShaderRecords, (unsigned long long)m_skinShaderFallbacks,
                                             (unsigned long long)m_skinInvisible);
                            if (m_skinCheck)
                                checkSkinBounds(loops, h.payload - sizeof(ph), ph);
                            break;
                        }
                        if (done == 2)
                        {
                            skipTris = 1u;
                            ++m_skinWhy[1];
                        }
                    }
                }
                if (shader)
                {
                    ++m_skinShaderFallbacks;
                    if ((m_skinShaderFallbacks & 0x3FFFu) == 0u)
                        std::fprintf(stderr, "[gpuskin] shader: %llu records drawn by the pass, %llu on the CPU (unbounded %llu, first triangle behind the camera %llu, refused %llu), %llu not drawn (outside the guard band)\n",
                                     (unsigned long long)m_skinShaderRecords, (unsigned long long)m_skinShaderFallbacks,
                                     (unsigned long long)m_skinWhy[2], (unsigned long long)m_skinWhy[0],
                                     (unsigned long long)m_skinWhy[1], (unsigned long long)m_skinInvisible);
                }
#if !defined(__EMSCRIPTEN__)
                const unsigned int control = _mm_getcsr();
                _mm_setcsr(control | _MM_ROUND_TOWARD_ZERO | 0x8040u); // the VU's rounding, FTZ | DAZ
#endif
                const bool ok = ps2x::skin::decodeRecord(loops, h.payload - sizeof(ph), m_skinScratch.get(), m_skinPacket, &m_skinXyw);
#if !defined(__EMSCRIPTEN__)
                _mm_setcsr(control);
#endif
                if (!ok || m_skinPacket.size() != static_cast<size_t>(ph.nloop) * 48u)
                {
                    std::fprintf(stderr, "[gpuskin] bad record dropped\n");
                    break;
                }
                loops = m_skinPacket.data();
            }
            gsDecodePacked(ph.start, loops, ph.regs, ph.nreg, ph.nloop, [&](const GSVertex *tri)
            {
                const uint32_t t = triIndex++;
                if (skipTris != 0u)
                {
                    --skipTris;
                    return;
                }
                std::memcpy(static_cast<void *>(run + n * 3u), tri, 3u * sizeof(GSVertex));
                if (!m_skinXyw.empty() && unwrapAll && !skinUnwrap(run + n * 3u, m_skinXyw.data(), t))
                    return; // behind the camera
                if (++n == kPackedRun)
                {
                    m_backend.SubmitRun(m_batch, reinterpret_cast<const uint8_t *>(run), n);
                    n = 0u;
                }
            });
            if (n != 0u)
                m_backend.SubmitRun(m_batch, reinterpret_cast<const uint8_t *>(run), n);
            break;
        }
        case Type::LoadClut:
        {
            GSTex0Reg tex0;
            GSTexClutReg texclut;
            std::memcpy(static_cast<void *>(&tex0), d, sizeof(tex0));
            std::memcpy(static_cast<void *>(&texclut), d + sizeof(tex0), sizeof(texclut));
            m_backend.LoadClut(tex0, texclut);
            break;
        }
        case Type::BeginTransfer:
        {
            GSTransferCommand c;
            std::memcpy(static_cast<void *>(&c), d, sizeof(c));
            m_backend.BeginTransfer(c);
            break;
        }
        case Type::Upload:
            m_backend.UploadImage(d, h.payload);
            break;
        case Type::TextureFlush:
            m_backend.TextureFlush();
            break;
        case Type::Finish:
            m_backend.Sync(GSSyncReason::Finish);
            break;
        case Type::Latch:
        {
            GSPresentationRequest request;
            std::memcpy(static_cast<void *>(&request), d, sizeof(request));
            m_backend.latchPoint(request);
            break;
        }
        case Type::Call:
        {
            std::function<void()> *fn;
            std::memcpy(&fn, d, sizeof(fn));
            (*fn)();
            break;
        }
        }
        m_consumed.store(r + h.bytes);
        if (m_waiters.load() != 0 &&
            (h.type == Type::Call || h.type == Type::Latch || ((r ^ (r + h.bytes)) >> 20u) != 0u))
            notifyDone(); // a call or latch done, or another 1 MB free for a producer waiting on a full ring
        return true;
    }
    void notifyDone()
    {
        { std::lock_guard<std::mutex> lock(m_doneMutex); }
        m_doneCv.notify_all();
    }

    GSGpuBackend &m_backend;
    std::unique_ptr<uint8_t[]> m_ring;
    std::atomic<uint64_t> m_written{0u}, m_consumed{0u};
    std::mutex m_producer; // EE thread and (latch, snapshots) host thread
    bool m_haveState = false;
    GSDrawState m_state{};
    uint32_t m_draws = 0u;
    std::atomic<uint64_t> m_latchSeq{0u};
    std::atomic<bool> m_quit{false}, m_sleeping{false};
    std::atomic<int> m_waiters{0};
    std::mutex m_sleepMutex, m_doneMutex;
    std::condition_variable m_sleepCv, m_doneCv;
    std::thread m_thread;
    static constexpr uint32_t kPackedRun = 512u; // triangles per SubmitRun, as the front end's runs
    std::unique_ptr<GSVertex[]> m_packedRun;     // thread only
    std::unique_ptr<uint8_t[]> m_skinScratch;    // thread only: VU memory image for gs_skin.h records
    std::vector<uint8_t> m_skinPacket;           // thread only
    std::vector<float> m_skinXyw;                // thread only: 698 records' unwrapped positions
    uint64_t m_skinShaderRecords = 0u, m_skinShaderFallbacks = 0u; // records drawn by the skinning pass, or not
    uint64_t m_skinWhy[3] = {};
    uint64_t m_skinInvisible = 0u;
    const bool m_skinCheck = [] { const char *e = std::getenv("PS2X_GPU_SKIN_CHECK"); return e && *e == '1'; }();
    uint64_t m_boundsChecked = 0u, m_boundsBad = 0u, m_bounds698 = 0u;

    // PS2X_GPU_SKIN_CHECK=1 with the shader path: every vertex the CPU would draw lies inside screenBounds().
    void checkSkinBounds(const uint8_t *rec, size_t bytes, const PackedHeader &ph)
    {
        float sb[4];
        if (ps2x::skin::screenBounds(rec, bytes, sb) != ps2x::skin::kBounded)
            return;
#if !defined(__EMSCRIPTEN__)
        const unsigned int control = _mm_getcsr();
        _mm_setcsr(control | _MM_ROUND_TOWARD_ZERO | 0x8040u);
#endif
        const bool ok = ps2x::skin::decodeRecord(rec, bytes, m_skinScratch.get(), m_skinPacket, &m_skinXyw);
#if !defined(__EMSCRIPTEN__)
        _mm_setcsr(control);
#endif
        if (!ok)
            return;
        if (!m_skinXyw.empty())
            ++m_bounds698;
        ++m_boundsChecked;
        float worst = 0.0f;
        for (uint32_t i = 0; i < ph.nloop; ++i)
        {
            int32_t xyzf[4];
            std::memcpy(xyzf, m_skinPacket.data() + i * 48u + 32u, 16u);
            float x = static_cast<float>(static_cast<uint16_t>(xyzf[0])) / 16.0f;
            float y = static_cast<float>(static_cast<uint16_t>(xyzf[1])) / 16.0f;
            if (!m_skinXyw.empty())
                x = static_cast<float>(ps2x::skin::ftoi4(m_skinXyw[3u * i])) / 16.0f,
                y = static_cast<float>(ps2x::skin::ftoi4(m_skinXyw[3u * i + 1u])) / 16.0f;
            worst = std::max({worst, sb[0] - x, x - sb[2], sb[1] - y, y - sb[3]});
        }
        if (worst > 0.5f && m_boundsBad++ < 10u)
            std::fprintf(stderr, "[gpuskin] vertex %.2f px outside its bounds (%u vertices)\n", worst, ph.nloop);
        if ((m_boundsChecked & 0xFFFFu) == 0u)
            std::fprintf(stderr, "[gpuskin] bounds: %llu records checked (%llu of them 698), %llu with a vertex outside; %llu by the shader\n",
                         (unsigned long long)m_boundsChecked, (unsigned long long)m_bounds698, (unsigned long long)m_boundsBad,
                         (unsigned long long)m_skinShaderRecords);
    }
    std::atomic<std::thread::id> m_id{};
    GSPrimitiveBatch m_batch{}; // thread only
#if defined(__EMSCRIPTEN__)
    bool m_direct = false, m_hasPthread = false;
    pthread_t m_pthread{};
    uint64_t m_idleSince = 0u; // thread only
    // The write counter's low half, for Atomics.waitAsync/notify (wasm is little-endian).
    void *writtenWord() { return reinterpret_cast<void *>(&m_written); }
#endif
};

#if defined(__EMSCRIPTEN__)
extern "C" EMSCRIPTEN_KEEPALIVE void ps2x_gs_tick(void *thread) { static_cast<GsCommandThread *>(thread)->tick(); }
#endif

struct GSGpuBackend::HostState
{
    std::unique_ptr<GsCommandThread> thread; // destroyed by ~GSGpuBackend before anything else
    std::thread::id worker;
    bool workerReady = false;
    bool workerFailed = false; // no worker context: fall back to the CPU rasterizer
    bool warnedThread = false;
    GLsync fence = nullptr;    // completes when the last flushed commands have executed
    uint64_t flushSerial = 0u;
    uint64_t lastFlushNs = 0u;
    std::condition_variable flushed;
    std::atomic<bool> presentRequested{false};
    PageSet hostSync;          // pages the host asked the worker to write back
    uint32_t nextSlot = 0u;    // present texture the next snapshot goes to
    std::array<uint64_t, 2> slotTarget{}; // PresentSlot::serial once every queued snapshot has landed
    // Display geometry per register state, learned by earlier presents, so latchPoint() can
    // queue the snapshot without waiting for the CPU composite.
    struct LatchKey
    {
        uint64_t pmode, display1, display2, dispfb1, dispfb2;
        bool operator==(const LatchKey &) const = default;
    };
    struct LatchGeometry
    {
        LatchKey key{};
        int32_t surface = -1;
        uint32_t x = 0u, y = 0u, w = 0u, h = 0u;
    };
    std::array<LatchGeometry, 8> known{};
    uint32_t knownNext = 0u;
    LatchGeometry latched{};   // snapshot queued by latchPoint() for the Present() that follows
    bool hasLatched = false;
    // The request of the last latch the worker ran. Present() shows that latch whatever request it was given: with
    // the latch posted from the VU1 thread (ps2x::vblatch) a newer one can run before the host presents the older.
    GSPresentationRequest lastLatchRequest{};
    bool hasLatchRequest = false;

    static LatchKey keyOf(const GSPresentationRequest &q)
    {
        return {q.pmode, q.display1, q.display2, q.dispfb1, q.dispfb2};
    }
    const LatchGeometry *find(const LatchKey &key) const
    {
        for (const LatchGeometry &g : known)
            if (g.surface >= 0 && g.key == key)
                return &g;
        return nullptr;
    }
    void learn(const LatchGeometry &g)
    {
        for (LatchGeometry &k : known)
            if (k.surface >= 0 && k.key == g.key)
            {
                k = g;
                return;
            }
        known[knownNext] = g;
        knownNext = (knownNext + 1u) % static_cast<uint32_t>(known.size());
    }
    // Host (presentation) context.
    GLuint readFbo = 0u;
    bool readbackFrames = false; // fill PresentationFrame pixels from GL (frame dumps)
    bool warnedNoDraw = false;
};

GSGpuBackend::GSGpuBackend()
    : m_rec(std::make_unique<Recorder>()), m_gl(std::make_unique<Replayer>()),
      m_host(std::make_unique<HostState>())
{
    g_options = readOptions();
    g_options_stats = g_options.stats;
    if (const char *v = std::getenv("PS2X_GS_TRACE"))
        g_traceBudget = std::atoi(v);
    if (const char *v = std::getenv("PS2X_GS_DUMP"))
    {
        g_dumpAfter = std::strtoull(v, nullptr, 10);
        g_dumpState = g_dumpAfter != 0u ? 1 : 0;
    }
    if (const char *v = std::getenv("PS2X_GS_DUMP_MIN"))
        g_dumpMinPrims = std::max<uint64_t>(1u, std::strtoull(v, nullptr, 10));
    if (const char *v = std::getenv("PS2X_GS_DITHER"))
        g_dither = std::atoi(v);
    if (const char *v = std::getenv("PS2X_GS_LAYER_DITHER"); v && *v && std::strcmp(v, "auto") != 0)
        g_layerDither = std::strcmp(v, "0") != 0 ? 1 : 0;
    if (const char *v = std::getenv("PS2X_GS_FOG_LOWRES"))
        g_lowResFog = std::strcmp(v, "0") != 0;
    if (const char *v = std::getenv("PS2X_GS_HIGHCOLOR"))
        g_highColor = std::strcmp(v, "0") != 0;
    if (const char *v = std::getenv("PS2X_GS_MIPMAP"))
        g_mipmaps = std::atoi(v);
    if (const char *v = std::getenv("PS2X_GS_DEFER"))
        g_deferMask = std::atoi(v);
    if (const char *v = std::getenv("PS2X_GS_DUMP_FBP"))
    {
        g_dumpFbp = std::strtoll(v, nullptr, 10);
        g_dumpAfter = ~0ull;
        g_dumpState = 1;
    }
    if (const char *v = std::getenv("PS2X_GS_ACCURATE16"))
        g_accurate16 = std::strcmp(v, "0") != 0 ? 1 : 0;
    if (const char *v = std::getenv("PS2X_GS_ACCURATE"))
        g_accurateBlend = std::strcmp(v, "0") != 0;
    m_rec->syncHook = [this](const PageSet &pages) { syncPagesToVram(pages); };
    const char *dump = std::getenv("PS2X_FRAME_DUMP_DIR");
#if defined(__EMSCRIPTEN__)
    (void)dump; // web: the host's context cannot read the GS thread's textures
    m_host->readbackFrames = false;
#else
    m_host->readbackFrames = (dump && *dump) || envFlag("PS2X_GS_READBACK");
#endif
    if (const char *v = std::getenv("PS2X_GS_THREAD"); !(v && std::strcmp(v, "0") == 0))
        m_host->thread = std::make_unique<GsCommandThread>(*this);
    g_active.store(this);
    std::fprintf(stderr, "[gs:gpu] backend installed (stats=%d)\n", g_options.stats ? 1 : 0);
}

GSGpuBackend::~GSGpuBackend()
{
    GSGpuBackend *self = this;
    g_active.compare_exchange_strong(self, nullptr);
    m_host->thread.reset();
    // GL objects are left to the context's teardown: the destructor may run off the GL thread.
}

// The command thread when this call must go through it; null on that thread itself or without one.
GsCommandThread *GSGpuBackend::queue() const
{
    GsCommandThread *t = m_host->thread.get();
    return t && !t->here() ? t : nullptr;
}

void GSGpuBackend::serviceIdle()
{
    yieldToHost();
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_host->workerReady)
        serviceProducer();
}

GSGpuBackend *GSGpuBackend::active() { return g_active.load(); }

bool GSGpuBackend::presentation(Presentation &out) const
{
    if (!m_gl->hasPresentation)
        return false;
    out = m_gl->presentation; // kept in GS pixels; the texture holds gsScale() pixels per GS pixel
    const uint32_t k = static_cast<uint32_t>(gsScale());
    out.texWidth *= k;
    out.texHeight *= k;
    out.srcX *= k;
    out.srcY *= k;
    out.width *= k;
    out.height *= k;
    return true;
}

bool GSGpuBackend::readPresentation(std::vector<uint8_t> &rgba, uint32_t &width, uint32_t &height) const
{
    if (!m_gl->hasPresentation)
        return false;
    Presentation p;
    presentation(p); // at the render scale
    GLuint fbo = 0u;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, p.texture, 0);
    const bool complete = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    if (complete)
    {
        rgba.resize(static_cast<size_t>(p.width) * p.height * 4u);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(static_cast<GLint>(p.srcX), static_cast<GLint>(p.srcY), static_cast<GLsizei>(p.width),
                     static_cast<GLsizei>(p.height), GL_RGBA, GL_UNSIGNED_BYTE, rgba.data());
        width = p.width;
        height = p.height;
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    return complete;
}

#if defined(__EMSCRIPTEN__)
void GSGpuBackend::showOnScreen()
{
    std::lock_guard<std::mutex> lock(m_mutex);
    if (m_host->workerReady)
        m_gl->showOnScreen();
}

// requestAnimationFrame on the GS thread (direct display).
extern "C" EMSCRIPTEN_KEEPALIVE void ps2x_gs_show()
{
    if (GSGpuBackend *b = g_active.load())
        b->showOnScreen();
}
#endif

bool GSGpuBackend::onWorker() const
{
    return m_host->workerReady && std::this_thread::get_id() == m_host->worker;
}

void GSGpuBackend::serviceProducer()
{
    if (m_host->workerFailed)
        return;
    HostState &h = *m_host;
    if (!h.workerReady)
    {
        if (!ps2x::host::gpuWorkerMakeCurrent())
        {
            h.workerFailed = true;
            std::fprintf(stderr, "[gs:gpu] no worker GL context: falling back to the CPU rasterizer\n");
            // Nothing was rasterized by GL yet; local memory is complete.
            return;
        }
        h.worker = std::this_thread::get_id();
        h.workerReady = true;
        std::fprintf(stderr, "[gs:gpu] worker GL context current on the GS producer thread '%s' (%s)\n",
                     threadName(), reinterpret_cast<const char *>(glGetString(GL_VERSION)));
    }
    else if (std::this_thread::get_id() != h.worker)
    {
        if (!h.warnedThread)
        {
            h.warnedThread = true;
            std::fprintf(stderr, "[gs:gpu] warning: GS producer call from a second thread '%s'; GL work deferred\n", threadName());
        }
        return;
    }
    if (h.hostSync.any())
    {
        const PageSet pages = h.hostSync;
        h.hostSync.reset();
        if (g_options_stats)
            m_rec->syncCause = "host-sync";
        syncPagesToVram(pages);
        m_rec->syncCause.clear();
    }
    const bool requested = h.presentRequested.exchange(false, std::memory_order_relaxed);
    // The 4 ms flush timer reads the clock on every 8th call only: this runs for every transfer, upload and CLUT load
    // (thousands a second), and a clock read is a call into JavaScript on the web.
    static thread_local uint32_t s_timerCalls = 0u;
    // PS2X_GS_FLUSH_TIMER: 1 on, 0 off. Off by default on Android: on an Adreno 840 these time-picked flushes scrambled
    // single 3D frames (noise textures, stretched triangles) while flushes at presents, at the size limit or every Nth
    // call did not, and the replayed stream drew fine. Without it the frame rate there was the same.
    static const bool s_flushTimer = []
    {
        const char *v = std::getenv("PS2X_GS_FLUSH_TIMER");
#if defined(__ANDROID__)
        return v != nullptr && v[0] == '1';
#else
        return v == nullptr || v[0] != '0';
#endif
    }();
    if (!m_rec->cmds.empty() &&
        (requested || m_rec->cmds.size() > 8192u ||
         (s_flushTimer && !m_exactPresents && (++s_timerCalls & 7u) == 0u && nowNs() - h.lastFlushNs > 4000000ull)))
        flushGpu();
}

void GSGpuBackend::flushGpu()
{
    if (!onWorker())
        return;
    Recorder &r = *m_rec;
    HostState &h = *m_host;
    h.lastFlushNs = nowNs();
    if (r.cmds.empty())
        return;
    const uint64_t t0 = h.lastFlushNs;
    m_gl->skinExpect = r.skinExpect.empty() ? nullptr : &r.skinExpect; // check mode only (glGetError is a round trip on WebGL)
    m_gl->replay(r.cmds, r.verts, r.skinData, r.skinSlots);
    r.cmds.clear();
    r.skinData.clear();
    r.skinSlots.clear();
    r.skinExpect.clear();
    if (r.pendingFirst != Recorder::kNoPending)
    {
        // A primitive is mid-record: keep its vertices, now starting at 0.
        r.verts.erase(r.verts.begin(), r.verts.begin() + static_cast<std::ptrdiff_t>(r.pendingFirst));
        r.pendingFirst = 0u;
    }
    else
        r.verts.clear();
    r.lastDrawMergeable = false;
    for (SurfaceInfo &si : r.surfaces)
        si.pending = false;
    if (h.fence)
        glDeleteSync(h.fence);
    h.fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    glFlush();
    ++h.flushSerial;
    h.flushed.notify_all();
    ++r.stats.flushes;
    r.stats.nsFlush += nowNs() - t0;
}

void GSGpuBackend::syncPagesToVram(const PageSet &pages)
{
    if (!onWorker() || pages.none())
        return;
    Recorder &r = *m_rec;
    // Native: uploads not yet copied into the render targets must get there first, or the write-back below would
    // put the targets' older pixels over them.
    if (r.transferDirty.any())
        r.flushTransfers(m_mem);
    bool replayed = false;
    std::vector<uint32_t> gl;
    GSWords raw;
    for (int32_t id = 0; id < static_cast<int32_t>(r.surfaces.size()); ++id)
    {
        if (id == r.syncExclude)
            continue;
        // Collect runs of dirty tiles per row, then write each run back.
        std::vector<std::array<uint32_t, 3>> runs; // row, first col, end col
        r.forDirtyTilesOver(id, pages, [&](uint32_t, uint32_t row, uint32_t col)
                            {
                                if (!runs.empty() && runs.back()[0] == row && runs.back()[2] == col)
                                    ++runs.back()[2];
                                else
                                    runs.push_back({row, col, col + 1u});
                            });
        if (runs.empty())
            continue;
        {
            // Deferred tiles hold stale blocks in GL: fill them before reading the tile back.
            SurfaceInfo &ds = r.surfaces[static_cast<size_t>(id)];
            if (!ds.deferred.empty())
            {
                r.refreshCause = "writeback-deferred";
                for (const auto &run : runs)
                    for (uint32_t c = run[1]; c < run[2]; ++c)
                        r.resolveDeferred(m_mem, id, run[0] * ds.bw + c);
                replayed = false;
            }
        }
        if (!replayed)
        {
            flushGpu(); // the tiles' draws must have executed
            replayed = true;
        }
        SurfaceInfo &s = r.surfaces[static_cast<size_t>(id)];
        const uint32_t th = pageDims(s.psm).h;
        const uint64_t t0 = nowNs();
        for (const auto &run : runs)
        {
            const uint32_t x = run[1] * 64u;
            const uint32_t y = run[0] * th;
            const uint32_t w = std::min((run[2] - run[1]) * 64u, s.width - x);
            const uint32_t hgt = std::min(th, s.height - y);
            for (uint32_t c = run[1]; c < run[2]; ++c)
                s.gpuDirty.reset(run[0] * s.bw + c);
            ++r.tileGen;
            if (static_cast<size_t>(id) >= m_gl->surfaces.size() || !m_gl->surfaces[static_cast<size_t>(id)].tex)
                continue;
            m_mem.ReadRectRaw(s.psm, s.bp, s.bw, x, y, w, hgt, raw);
            if (s.depth)
            {
                const float scale = (s.psm & 0x0Fu) == 0u ? 4294967296.0f : ((s.psm & 0x0Fu) == 1u ? 16777216.0f : 65536.0f);
                if (!m_gl->readDepth(id, scale, x, y, w, hgt, gl))
                    continue;
                for (size_t i = 0; i < raw.size(); ++i)
                {
                    if (depthRoundTrip(s.psm, raw[i]) == gl[i])
                        continue; // unchanged by GL: keep the exact local value
                    raw[i] = (s.psm & 0x0Fu) == 1u ? ((raw[i] & 0xFF000000u) | (gl[i] & 0x00FFFFFFu)) : gl[i];
                }
            }
            else
            {
                m_gl->readColor(id, x, y, w, hgt, gl);
                for (size_t i = 0; i < raw.size(); ++i)
                    if (encodeColorTexel(s.psm, raw[i]) != gl[i])
                        raw[i] = decodeColorTexel(s.psm, gl[i], raw[i]);
            }
            m_mem.WriteRectRaw(s.psm, s.bp, s.bw, x, y, w, hgt, raw.data());
            s.writebackPx += static_cast<uint64_t>(w) * hgt;
            if (!r.syncCause.empty())
                r.writebackByCause[r.syncCause] += static_cast<uint64_t>(w) * hgt;
            ++r.stats.writebacks;
            r.stats.writebackPixels += static_cast<uint64_t>(w) * hgt;
        }
        r.stats.nsWriteback += nowNs() - t0;
    }
}

void GSGpuBackend::Initialize(uint8_t *vram, uint32_t vramSize)
{
    if (GsCommandThread *q = queue())
        return q->call([&] { Initialize(vram, vramSize); });
    std::lock_guard<std::mutex> lock(m_mutex);
    m_mem.Initialize(vram, vramSize);
    m_rec->vram = vramSize >= kVramPages * 8192u ? vram : nullptr;
    m_rec->reset();
}

void GSGpuBackend::Reset()
{
    if (GsCommandThread *q = queue())
        return q->call([&] { Reset(); });
    std::lock_guard<std::mutex> lock(m_mutex);
    m_mem.Reset();
    m_rec->reset();
    // Surfaces and queued commands (snapshots included) are gone.
    m_host->known = {};
    m_host->hasLatched = false;
    for (size_t i = 0; i < m_host->slotTarget.size(); ++i)
        m_host->slotTarget[i] = m_gl->presentSlots[i].serial;
}

void GSGpuBackend::pushSnapshot(int32_t surface, uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
    Command c;
    c.type = Command::Type::Snapshot;
    c.surface = surface;
    c.id = m_host->nextSlot;
    c.x = x;
    c.y = y;
    c.w = w;
    c.h = h;
    m_rec->push(std::move(c));
    ++m_host->slotTarget[m_host->nextSlot];
    m_host->presentRequested.store(true, std::memory_order_relaxed);
}

namespace
{
    GSGpuBackend::PageSet displayPages(const GSPresentationRequest &request, const PresentationFrame &frame);
}

void GSGpuBackend::latchPoint(const GSPresentationRequest &request)
{
    if (GsCommandThread *q = queue())
        return q->latch(request);
    yieldToHost();
    std::lock_guard<std::mutex> lock(m_mutex);
    HostState &h = *m_host;
    h.hasLatched = false;
    h.lastLatchRequest = request;
    h.hasLatchRequest = true;
    if (h.workerFailed)
        return;
    const HostState::LatchGeometry *g = h.find(HostState::keyOf(request));
    // Native model: a frame Present() builds from local memory lacks what GL drew there. Write those tiles back now,
    // in command order (counted fallback).
    const auto syncDisplay = [&]
    {
        if (!m_host->thread || !m_host->thread->here())
            return;
        PresentationFrame shape;
        shape.width = 1024u;
        shape.height = 512u;
        PageSet pages = displayPages(request, shape);
        if (request.hasPreferredSource)
            markRect(pages, request.preferredSource.psm, request.preferredSource.fbp * 32u,
                     std::max<uint32_t>(request.preferredSource.fbw, 1u), 0u, 0u, 640u, 512u);
        m_rec->flushTransfers(m_mem);
        m_rec->flushWriter(m_mem);
        if (!m_rec->dirtyOver(pages, -1))
            return;
        ++m_rec->stats.nativeFallbackOther;
        if (g_options_stats)
            m_rec->syncCause = "display";
        syncPagesToVram(pages);
        m_rec->syncCause.clear();
    };
    if (!g || static_cast<size_t>(g->surface) >= m_rec->surfaces.size())
        return syncDisplay();
    const SurfaceInfo &si = m_rec->surfaces[static_cast<size_t>(g->surface)];
    const int32_t x0 = static_cast<int32_t>(g->x), y0 = static_cast<int32_t>(g->y);
    const int32_t x1 = x0 + static_cast<int32_t>(g->w) - 1, y1 = y0 + static_cast<int32_t>(g->h) - 1;
    if (m_host->thread && m_host->thread->here())
    {
        // Still in command order: bring tiles that local memory holds newer pixels for up to date now.
        // Left to Present(), the frame would be copied after later draws, or come from local memory
        // that lacks the GL-only tiles.
        m_rec->flushTransfers(m_mem);
        m_rec->flushWriter(m_mem);
        m_rec->ensureFresh(m_mem, g->surface, x0, y0, x1, y1, "latch");
    }
    bool deferredInRect = false;
    if (!si.deferred.empty())
        m_rec->forTiles(g->surface, x0, y0, x1, y1, [&](uint32_t t) { deferredInRect = deferredInRect || si.deferred.count(t) != 0u; });
    if (deferredInRect || m_rec->anyTile(si.stale, g->surface, x0, y0, x1, y1))
        return syncDisplay(); // local memory is newer: Present() shows the CPU frame
    if (static_cast<size_t>(g->surface) >= m_gl->surfaces.size() && !si.pending)
        return;
    pushSnapshot(g->surface, g->x, g->y, g->w, g->h);
    h.latched = *g;
    h.hasLatched = true;
}

// Per-primitive timing: only worth two clock reads when someone is looking at the numbers.

void GSGpuBackend::SubmitTriangles(const GSDrawState &state, const GSVertex *vertices, uint32_t count)
{
    if (GsCommandThread *q = queue())
        return q->submitTriangles(state, vertices, count);
    GSRasterBackend::SubmitTriangles(state, vertices, count);
}

bool GSGpuBackend::SubmitSkinned(const GSDrawState &state, const GSPackedState &start, uint32_t bytes,
                                 void (*write)(const void *, uint8_t *), const void *source, uint32_t nloop, bool plain)
{
    static const bool enabled = [] { const char *e = std::getenv("PS2X_GS_PACKED"); return !(e && *e == '0'); }();
    GsCommandThread *q = queue();
    if (!enabled || !q)
        return false;
    q->submitSkinned(state, start, bytes, write, source, nloop, plain);
    return true;
}

bool GSGpuBackend::SubmitPacked(const GSDrawState &state, const GSPackedState &start, const uint8_t *data,
                                const uint8_t *regs, uint32_t nreg, uint32_t nloop)
{
    // PS2X_GS_PACKED=0 decodes on the VU1 thread instead (A/B on the web: same fps, slightly fewer speed dips on).
    static const bool enabled = [] { const char *e = std::getenv("PS2X_GS_PACKED"); return !(e && *e == '0'); }();
    GsCommandThread *q = queue();
    if (!enabled || !q || nreg > 16u)
        return false;
    q->submitPacked(state, start, data, regs, nreg, nloop, nloop * gsPackedVertexRegs(regs, nreg));
    return true;
}

void GSGpuBackend::SubmitRun(GSPrimitiveBatch &batch, const uint8_t *vertices, uint32_t count)
{
    batch.vertexCount = 3u;
    if (count == 0u)
        return;
    if (!onWorker())
    {
        for (uint32_t i = 0; i < count; ++i)
        {
            std::memcpy(static_cast<void *>(batch.vertices.data()), vertices + i * 3u * sizeof(GSVertex), 3u * sizeof(GSVertex));
            Submit(batch);
        }
        return;
    }
    yieldToHost();
    const uint64_t tLockWait = statNs();
    std::lock_guard<std::mutex> lock(m_mutex);
    m_rec->stats.nsLockWait += statNs() - tLockWait;
    // As Submit: the producer is serviced at least every 64th primitive.
    static thread_local uint32_t s_runCount = 0u;
    const uint32_t before = s_runCount;
    s_runCount += count;
    if ((before >> 6) != (s_runCount >> 6) || !m_host->workerReady || m_host->hostSync.any() ||
        m_host->presentRequested.load(std::memory_order_relaxed))
        serviceProducer();
    const uint64_t t0 = statNs();
    for (uint32_t i = 0; i < count; ++i)
    {
        std::memcpy(static_cast<void *>(batch.vertices.data()), vertices + i * 3u * sizeof(GSVertex), 3u * sizeof(GSVertex));
        m_rec->record(m_mem, batch, i != 0u); // one state for the whole run
        if (i == 0u && count > 1u && m_rec->recordRun(m_mem, batch, vertices + 3u * sizeof(GSVertex), count - 1u))
            break;
    }
    m_rec->stats.nsRecord += statNs() - t0;
}

int GSGpuBackend::SubmitSkinRun(GSPrimitiveBatch &batch, const GSVertex *first, const uint8_t *record, uint32_t bytes,
                                uint32_t tris, const float *bounds)
{
    if (!onWorker())
        return 0;
    batch.vertexCount = 3u;
    yieldToHost();
    const uint64_t tLockWait = statNs();
    std::lock_guard<std::mutex> lock(m_mutex);
    m_rec->stats.nsLockWait += statNs() - tLockWait;
    static thread_local uint32_t s_runCount = 0u;
    const uint32_t before = s_runCount;
    s_runCount += tris;
    if ((before >> 6) != (s_runCount >> 6) || !m_host->workerReady || m_host->hostSync.any() ||
        m_host->presentRequested.load(std::memory_order_relaxed))
        serviceProducer();
    const uint64_t t0 = statNs();
    std::memcpy(static_cast<void *>(batch.vertices.data()), first, 3u * sizeof(GSVertex));
    m_rec->record(m_mem, batch, false);
    const bool all = m_rec->recordSkinned(m_mem, batch, record, bytes, tris, bounds);
    m_rec->stats.nsRecord += statNs() - t0;
    return all ? 1 : 2;
}

void GSGpuBackend::Submit(const GSPrimitiveBatch &batch)
{
    if (GsCommandThread *q = queue())
        return q->submit(batch);
    yieldToHost();
    const uint64_t tLockWait = statNs();
    std::lock_guard<std::mutex> lock(m_mutex);
    m_rec->stats.nsLockWait += statNs() - tLockWait;
    // The flush timer reads the clock: every 64th primitive is often enough for a 4 ms period.
    static thread_local uint32_t s_submitCount = 0u;
    if ((++s_submitCount & 63u) == 0u || !m_host->workerReady || m_host->hostSync.any() ||
        m_host->presentRequested.load(std::memory_order_relaxed) || !onWorker())
        serviceProducer();
    if (batch.vertexCount == 0u)
        return;
    if (!onWorker())
    {
        // No worker context, or a call from a foreign thread: nothing can draw it.
        if (!m_host->warnedNoDraw)
        {
            m_host->warnedNoDraw = true;
            std::fprintf(stderr, "[gs:gpu] warning: draw outside the GL worker dropped\n");
        }
        return;
    }
    const uint64_t t0 = statNs();
    m_rec->record(m_mem, batch);
    m_rec->stats.nsRecord += statNs() - t0;
}

void GSGpuBackend::LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    if (GsCommandThread *q = queue())
        return q->loadClut(tex0, texclut);
    yieldToHost();
    std::lock_guard<std::mutex> lock(m_mutex);
    serviceProducer();
    // Same load decision as GSLocalMemory::LoadClut.
    if (isIndexedPsm(tex0.psm))
    {
        bool load = false;
        auto &cbp = m_rec->clutCbp;
        switch (tex0.cld)
        {
        case 1u:
            load = true;
            break;
        case 2u:
            cbp[0] = tex0.cbp;
            load = true;
            break;
        case 3u:
            cbp[1] = tex0.cbp;
            load = true;
            break;
        case 4u:
            load = cbp[0] != tex0.cbp;
            cbp[0] = tex0.cbp;
            break;
        case 5u:
            load = cbp[1] != tex0.cbp;
            cbp[1] = tex0.cbp;
            break;
        default:
            break;
        }
        if (load && onWorker())
        {
            // The CLUT is read from local memory: GL-rendered pages there go back first. Only the pages it really
            // reads: this game keeps CLUTs in the last page (cbp 16380), and the next-page guess of markRect()
            // wrapped to page 0, where the frame buffer starts, so each load read a frame-buffer tile back from GL.
            PageSet pages;
            if (tex0.csm == 0u)
                markRectExact(pages, tex0.cpsm, tex0.cbp, 1u, 0u, 0u, 16u, 16u);
            else
                markRectExact(pages, tex0.cpsm, tex0.cbp, std::max<uint32_t>(texclut.cbw, 1u),
                              static_cast<uint32_t>(texclut.cou) << 4u, texclut.cov, 256u, 1u);
            if (g_options_stats)
                m_rec->syncCause = "clut";
            if (m_rec->glOwns(pages))
            {
                ++m_rec->stats.nativeFallbackClut;
                syncPagesToVram(pages);
            }
            m_rec->syncCause.clear();
        }
        if (load)
        {
            const uint64_t t0 = statNs();
            m_rec->loadClut(m_mem, tex0, texclut);
            m_rec->stats.nsClut += statNs() - t0;
        }
    }
    m_mem.LoadClut(tex0, texclut);
}

void GSGpuBackend::BeginTransfer(const GSTransferCommand &command)
{
    if (GsCommandThread *q = queue())
        return q->beginTransfer(command);
    yieldToHost();
    const uint64_t tLockWait = statNs();
    std::lock_guard<std::mutex> lock(m_mutex);
    m_rec->stats.nsLockWait += statNs() - tLockWait;
    serviceProducer();
    const uint64_t t0 = statNs();
    const GSBitBltBuf &b = command.bitbltbuf;
    if (onWorker())
    {
        // Sources are read and destinations partially overwritten in local memory.
        PageSet pages, source, full;
        if (command.direction == 1u || command.direction == 2u)
            markRect(source, b.spsm, b.sbp, b.sbw, command.trxpos.ssax, command.trxpos.ssay,
                     command.trxreg.rrw, command.trxreg.rrh);
        if (command.direction == 0u || command.direction == 2u)
        {
            markRect(pages, b.dpsm, b.dbp, b.dbw, command.trxpos.dsax, command.trxpos.dsay,
                     command.trxreg.rrw, command.trxreg.rrh);
            if (command.trxreg.rrw != 0u && command.trxreg.rrh != 0u)
                full = Recorder::fullPages(b.dpsm, b.dbp, b.dbw, static_cast<int32_t>(command.trxpos.dsax),
                                           static_cast<int32_t>(command.trxpos.dsay),
                                           static_cast<int32_t>(command.trxpos.dsax + command.trxreg.rrw) - 1,
                                           static_cast<int32_t>(command.trxpos.dsay + command.trxreg.rrh) - 1) &
                       ~source;
            // Wholly overwritten destination pages: their GL content is dead, not written back.
            m_rec->discardDirty(full, -1);
            pages &= ~full;
        }
        {
            // An upload only adds its rectangle (flushTransfers() copies it into the render targets): nothing needs to
            // come back from GL. Local memory read as a source still does, when GL drew there.
            pages = source;
            if (m_rec->glOwns(pages))
                ++m_rec->stats.nativeFallbackOther;
            else
                pages.reset();
            if (command.direction == 0u || command.direction == 2u)
            {
                const PageSet inexact =
                    m_rec->inexactUploadPages({static_cast<uint8_t>(b.dpsm), static_cast<uint32_t>(b.dbp), std::max<uint32_t>(b.dbw, 1u), command.trxpos.dsax, command.trxpos.dsay,
                                               command.trxreg.rrw, command.trxreg.rrh}) & ~full;
                if (inexact.any())
                {
                    ++m_rec->stats.nativeFallbackOther;
                    pages |= inexact;
                }
            }
        }
        if (g_options_stats)
            m_rec->syncCause = "transfer";
        syncPagesToVram(pages);
        m_rec->syncCause.clear();
    }
    m_mem.BeginTransfer(command);
    m_rec->hostTransferActive = false;
    if (command.direction == 0u || command.direction == 2u)
    {
        ++m_rec->stats.transfers;
        if (trace())
            std::fprintf(stderr, "[gs:gpu:trace] transfer dir=%u dbp=%u dbw=%u dpsm=0x%x pos=(%u,%u) size=%ux%u\n",
                         command.direction, b.dbp, b.dbw, b.dpsm, command.trxpos.dsax, command.trxpos.dsay,
                         command.trxreg.rrw, command.trxreg.rrh);
        m_rec->markTransfer(b.dpsm, b.dbp, b.dbw, command.trxpos.dsax, command.trxpos.dsay,
                            command.trxreg.rrw, command.trxreg.rrh);
        m_rec->transfer = command;
        m_rec->hostTransferActive = command.direction == 0u;
    }
    m_rec->stats.nsTransfer += statNs() - t0;
}

void GSGpuBackend::UploadImage(const uint8_t *data, uint32_t sizeBytes)
{
    if (GsCommandThread *q = queue())
        return q->upload(data, sizeBytes);
    yieldToHost();
    const uint64_t tLockWait = statNs();
    std::lock_guard<std::mutex> lock(m_mutex);
    m_rec->stats.nsLockWait += statNs() - tLockWait;
    const uint64_t t0 = statNs();
    m_mem.UploadImage(data, sizeBytes);
    m_rec->stats.nsUpload += statNs() - t0;
    ++m_rec->stats.uploads;
    // Data that lands after the destination was last marked is picked up by
    // flushTransfers(), which re-marks an open host->local transfer.
}

void GSGpuBackend::Flush() {}

void GSGpuBackend::TextureFlush()
{
    if (GsCommandThread *q = queue())
        return q->textureFlush();
    yieldToHost();
    std::lock_guard<std::mutex> lock(m_mutex);
    m_mem.TextureFlush();
}

void GSGpuBackend::Sync(GSSyncReason reason)
{
    // Presentation and debug syncs come from the host thread (the present latch): they must
    // not bind the worker context there or replay anything.
    if (reason != GSSyncReason::Finish)
        return;
    if (GsCommandThread *q = queue())
        return q->finish();
    std::lock_guard<std::mutex> lock(m_mutex);
    serviceProducer();
    if (onWorker())
        flushGpu(); // end of a batch of drawing: start the GPU on it
}

bool GSGpuBackend::ClearFramebuffer(const GSContext &context, uint32_t rgba)
{
    if (GsCommandThread *q = queue())
    {
        bool ok = false;
        q->call([&] { ok = ClearFramebuffer(context, rgba); });
        return ok;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    serviceProducer();
    const uint32_t x0 = context.scissor.x0;
    const uint32_t y0 = context.scissor.y0;
    const uint32_t x1 = std::max<uint32_t>(x0, context.scissor.x1);
    const uint32_t y1 = std::max<uint32_t>(y0, context.scissor.y1);
    if (onWorker())
    {
        PageSet pages;
        markRect(pages, context.frame.psm, GSInternal::framePageBaseToBlock(context.frame.fbp),
                 std::max<uint32_t>(context.frame.fbw, 1u), x0, y0, x1 - x0 + 1u, y1 - y0 + 1u);
        if (g_options_stats)
            m_rec->syncCause = "clear";
        // The cleared rectangle reaches GL through flushTransfers().
        m_rec->syncCause.clear();
    }
    const bool ok = m_mem.ClearFramebuffer(context, rgba);
    if (ok)
    {
        ++m_rec->stats.clears;
        m_rec->markTransfer(context.frame.psm, GSInternal::framePageBaseToBlock(context.frame.fbp),
                            std::max<uint32_t>(context.frame.fbw, 1u), x0, y0, x1 - x0 + 1u, y1 - y0 + 1u);
    }
    return ok;
}

uint32_t GSGpuBackend::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    if (GsCommandThread *q = queue())
    {
        uint32_t n = 0u;
        q->call([&] { n = ConsumeLocalToHostBytes(dst, maxBytes); });
        return n;
    }
    return m_mem.ConsumeLocalToHostBytes(dst, maxBytes);
}

uint32_t GSGpuBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    if (GsCommandThread *q = queue())
    {
        uint32_t value = 0u;
        q->call([&] { value = ReadVram(psm, base, bw, x, y); });
        return value;
    }
    {
        auto *self = const_cast<GSGpuBackend *>(this);
        std::lock_guard<std::mutex> lock(m_mutex);
        if (onWorker())
        {
            PageSet pages;
            markRect(pages, static_cast<uint8_t>(psm), base, bw, x, y, 1u, 1u);
            if (g_options_stats)
                m_rec->syncCause = "readvram";
            if (m_rec->glOwns(pages))
                ++m_rec->stats.nativeFallbackOther;
            self->syncPagesToVram(pages);
            m_rec->syncCause.clear();
        }
    }
    return m_mem.ReadVram(psm, base, bw, x, y);
}

void GSGpuBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    if (GsCommandThread *q = queue())
        return q->call([&] { WriteVram(psm, base, bw, x, y, value); });
    std::lock_guard<std::mutex> lock(m_mutex);
    serviceProducer();
    if (onWorker())
    {
        PageSet pages;
        markRect(pages, static_cast<uint8_t>(psm), base, bw, x, y, 1u, 1u);
        if (g_options_stats)
            m_rec->syncCause = "writevram";
        m_rec->syncCause.clear();
    }
    m_mem.WriteVram(psm, base, bw, x, y, value);
    m_rec->markTransfer(static_cast<uint8_t>(psm), base, bw, x, y, 1u, 1u);
}

void GSGpuBackend::SnapshotVram(std::vector<uint8_t> &out) const
{
    if (GsCommandThread *q = queue())
        return q->call([&] { SnapshotVram(out); });
    {
        auto *self = const_cast<GSGpuBackend *>(this);
        std::lock_guard<std::mutex> lock(m_mutex);
        PageSet all;
        all.set();
        if (onWorker())
            self->syncPagesToVram(all);
        else
            m_host->hostSync |= all; // written back on the producer's next call
    }
    m_mem.SnapshotVram(out);
}

void GSGpuBackend::SaveLocalMemory(std::vector<uint8_t> &vram, std::array<uint16_t, 512> &clut, std::array<uint32_t, 2> &clutCbp) const
{
    if (GsCommandThread *q = queue())
        return q->call([&] { SaveLocalMemory(vram, clut, clutCbp); });
    {
        auto *self = const_cast<GSGpuBackend *>(this);
        std::lock_guard<std::mutex> lock(m_mutex);
        PageSet all;
        all.set();
        if (onWorker())
            self->syncPagesToVram(all);
    }
    m_mem.SaveState(vram, clut, clutCbp);
}

bool GSGpuBackend::RestoreLocalMemory(const std::vector<uint8_t> &vram, const std::array<uint16_t, 512> &clut, const std::array<uint32_t, 2> &clutCbp)
{
    if (GsCommandThread *q = queue())
    {
        bool ok = false;
        q->call([&] { ok = RestoreLocalMemory(vram, clut, clutCbp); });
        return ok;
    }
    std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_mem.RestoreState(vram, clut, clutCbp))
        return false;
    // Render targets and textures are rebuilt from local memory as the game draws again.
    m_rec->reset();
    m_rec->clut = clut;
    m_rec->clutCbp = clutCbp;
    ++m_rec->clutGen;
    m_host->known = {};
    m_host->hasLatched = false;
    for (size_t i = 0; i < m_host->slotTarget.size(); ++i)
        m_host->slotTarget[i] = m_gl->presentSlots[i].serial;
    return true;
}

GSTransferSnapshot GSGpuBackend::GetTransferSnapshot() const { return m_mem.GetTransferSnapshot(); }

PresentationFrame GSGpuBackend::Present(const GSPresentationRequest &request)
{
    GsCommandThread *q = queue();
    if (q)
        q->waitForLatch(); // the frame shown ends at its latch
    PresentationFrame frame = presentAuthoritative(request);
    if (q && m_exactPresents)
    {
        // Write-backs and the flush this present asked for happen now, before any later command, instead of
        // whenever the worker next looks.
        q->call([this]
                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    serviceProducer();
                });
    }
    return frame;
}

namespace
{
    void printStats(const Stats &stats)
    {
        std::fprintf(stderr,
                     "[gs:gpu:stats] presents gpu=%llu (merged-as-crt1=%llu) cpu=%llu prims=%llu draws=%llu accurate=%llu skipped=%llu surfaces=%llu "
                     "tex decodes=%llu texels=%llu hits=%llu refreshes=%llu px=%llu transfers=%llu clears=%llu "
                     "lines=%llu points=%llu | approx: date=%llu blendAd=%llu over1=%llu fbmskPartial=%llu pabe=%llu fbaConflict=%llu\n",
                     (unsigned long long)stats.presentsGpu, (unsigned long long)stats.presentsMergedAsCircuit1,
                     (unsigned long long)stats.presentsCpu,
                     (unsigned long long)stats.prims, (unsigned long long)stats.draws, (unsigned long long)stats.accurateDraws, (unsigned long long)stats.skippedPrims,
                     (unsigned long long)stats.surfaces, (unsigned long long)stats.texDecodes, (unsigned long long)stats.texTexels,
                     (unsigned long long)stats.texHits, (unsigned long long)stats.refreshes, (unsigned long long)stats.refreshPixels,
                     (unsigned long long)stats.transfers, (unsigned long long)stats.clears, (unsigned long long)stats.lines,
                     (unsigned long long)stats.points, (unsigned long long)stats.date, (unsigned long long)stats.blendAd,
                     (unsigned long long)stats.blendOverOne, (unsigned long long)stats.fbmskPartial,
                     (unsigned long long)stats.pabe, (unsigned long long)stats.fbaConflict);
        auto ms = [](uint64_t ns) { return static_cast<double>(ns) / 1.0e6; };
        std::fprintf(stderr,
                     "[gs:gpu:time] ms total: record=%.0f transfer=%.0f upload=%.0f (n=%llu) presentLocked=%.0f "
                     "| inside record/present: decode=%.0f refresh=%.0f clut=%.0f\n",
                     ms(stats.nsRecord), ms(stats.nsTransfer), ms(stats.nsUpload),
                     (unsigned long long)stats.uploads, ms(stats.nsPresentLocked),
                     ms(stats.nsDecode), ms(stats.nsRefresh), ms(stats.nsClut));
        if (stats.hdGlyphs != 0u)
            std::fprintf(stderr, "[gs:gpu] high-resolution glyph textures: %llu\n", (unsigned long long)stats.hdGlyphs);
        if (stats.indexTextures + stats.paletteUploads != 0u)
            std::fprintf(stderr, "[gs:gpu:palette] indexDecodes=%llu paletteUploads=%llu palettes=%zu\n",
                         (unsigned long long)stats.indexTextures, (unsigned long long)stats.paletteUploads, (size_t)stats.palettesCached);
        if (stats.flushes != 0u)
            std::fprintf(stderr,
                         "[gs:gpu:auth] lockWait=%.0fms texHashHits=%llu variantHits=%llu rtTextures=%llu discardedTiles=%llu skippedRefreshTiles=%llu deferredResolved=%llu flushes=%llu flush=%.0fms writebacks=%llu px=%llu writeback=%.0fms staleDirty=%llu "
                         "presents stale=%llu waits=%llu timeouts=%llu hostSync=%llu hostReadback=%.0fms\n",
                         ms(stats.nsLockWait), (unsigned long long)stats.texHashHits, (unsigned long long)stats.texVariantHits,
                         (unsigned long long)stats.rtTextures,
                         (unsigned long long)stats.discardedTiles,
                         (unsigned long long)stats.skippedRefreshTiles, (unsigned long long)stats.deferredResolved,
                         (unsigned long long)stats.flushes, ms(stats.nsFlush), (unsigned long long)stats.writebacks,
                         (unsigned long long)stats.writebackPixels, ms(stats.nsWriteback), (unsigned long long)stats.staleDirty,
                         (unsigned long long)stats.presentsStale, (unsigned long long)stats.presentWaits,
                         (unsigned long long)stats.presentWaitTimeouts, (unsigned long long)stats.hostSyncRequests,
                         ms(stats.nsHostReadback));
        if (stats.nativeRectRefreshes + stats.nativeAliasTransfers + stats.nativeOffsetTextures != 0u)
            std::fprintf(stderr,
                         "[gs:gpu:native] rectRefreshes=%llu lazy=%llu offsetTextures=%llu aliasTransfers=%llu fallbacks texture=%llu clut=%llu other=%llu\n",
                         (unsigned long long)stats.nativeRectRefreshes, (unsigned long long)stats.nativeLazyTransfers,
                         (unsigned long long)stats.nativeOffsetTextures,
                         (unsigned long long)stats.nativeAliasTransfers, (unsigned long long)stats.nativeFallbackTexture,
                         (unsigned long long)stats.nativeFallbackClut, (unsigned long long)stats.nativeFallbackOther);
    }

    // Pages the displayed region of `frame` reads, from the read circuit's DISPFB.
    GSGpuBackend::PageSet displayPages(const GSPresentationRequest &request, const PresentationFrame &frame)
    {
        GSGpuBackend::PageSet pages;
        for (int c = 0; c < 2; ++c)
        {
            if ((request.pmode & (1u << c)) == 0u)
                continue;
            const uint64_t dispfb = c == 0 ? request.dispfb1 : request.dispfb2;
            const GSFrameReg df = decodeDisplayFrame(dispfb);
            const uint32_t ox = static_cast<uint32_t>((dispfb >> 32) & 0x7FFu);
            const uint32_t oy = static_cast<uint32_t>((dispfb >> 43) & 0x7FFu);
            markRect(pages, df.psm, GSInternal::framePageBaseToBlock(df.fbp), df.fbw ? df.fbw : 10u, ox, oy,
                     std::max<uint32_t>(frame.width, 1u), std::max<uint32_t>(frame.height, 1u));
        }
        if (frame.width != 0u && frame.height != 0u && frame.sourceFbp != 0u)
            markRect(pages, GS_PSM_CT32, GSInternal::framePageBaseToBlock(frame.sourceFbp), 10u, 0u, 0u, frame.width, frame.height);
        return pages;
    }
}

// Host thread. The producer renders with GL; this only picks what to show: the GL render
// target when it holds everything the display reads, else the frame GSLocalMemory builds from
// local memory (after asking the producer to write GL-only tiles back).
PresentationFrame GSGpuBackend::presentAuthoritative(const GSPresentationRequest &given)
{
    const uint64_t tWait = nowNs();
    g_hostWantsLock.fetch_add(1, std::memory_order_acq_rel);
    std::unique_lock<std::mutex> lock(m_mutex);
    g_hostWantsLock.fetch_sub(1, std::memory_order_acq_rel);
    const uint64_t tHeld = nowNs();
    noteMaxNs(ps2x::perf::hostLockWaitMaxNs, tHeld - tWait);
    struct HoldTimer
    {
        uint64_t t0;
        ~HoldTimer() { noteMaxNs(ps2x::perf::hostLockHoldMaxNs, nowNs() - t0); }
    } holdTimer{tHeld};
    Recorder &r = *m_rec;
    HostState &h = *m_host;
    const GSPresentationRequest request = h.thread && h.hasLatchRequest ? h.lastLatchRequest : given;
    if (h.workerFailed)
    {
        lock.unlock();
        return m_mem.Present(request);
    }
    const uint64_t tLock = nowNs();
    r.flushTransfers(m_mem);
    r.flushWriter(m_mem);
    // Only the size and buffers of the shown frame: its pixels come from GL, or from memory further down where
    // memory is what shows. Building them every present cost a 4 MB copy and a full-frame conversion.
    PresentationFrame frame = m_mem.PresentGeometry(request);

    int32_t surface = -1;
    uint32_t srcX = 0u, srcY = 0u;
    bool useGl = false;
    int32_t snapSlot = -1; // present texture holding this latch's frame
    GLuint readbackTex = 0u;
    uint64_t readbackNs = 0u;
    const bool haveTarget = r.choosePresentSurface(m_mem, request, frame, surface, srcX, srcY, false);
    if (haveTarget)
    {
        const SurfaceInfo &si = r.surfaces[static_cast<size_t>(surface)];
        const int32_t x0 = static_cast<int32_t>(srcX), y0 = static_cast<int32_t>(srcY);
        const int32_t x1 = x0 + static_cast<int32_t>(frame.width) - 1, y1 = y0 + static_cast<int32_t>(frame.height) - 1;
        HostState::LatchGeometry geometry{HostState::keyOf(request), surface, srcX, srcY, frame.width, frame.height};
        const bool latchedHere = h.hasLatched && h.latched.key == geometry.key && h.latched.surface == surface &&
                                 h.latched.x == srcX && h.latched.y == srcY && h.latched.w == frame.width &&
                                 h.latched.h == frame.height;
        h.hasLatched = false; // one present per latch
        bool deferredInRect = false;
        if (!si.deferred.empty())
            r.forTiles(surface, x0, y0, x1, y1, [&](uint32_t t) { deferredInRect = deferredInRect || si.deferred.count(t) != 0u; });
        if (!latchedHere && h.thread && m_gl->hasPresentation && m_gl->presentation.texWidth == frame.width &&
            m_gl->presentation.texHeight == frame.height)
        {
            // Nothing was copied at the latch (a display setup not seen before): the buffer may already be
            // half redrawn, so keep the last frame once. The next latch knows this setup.
            h.learn(geometry);
            h.presentRequested.store(true, std::memory_order_relaxed);
            ++r.stats.presentsStale;
            useGl = true;
        }
        else if (!latchedHere && (deferredInRect || r.anyTile(si.stale, surface, x0, y0, x1, y1)))
        {
            // Local memory is newer somewhere (e.g. an uploaded movie frame): show it, and
            // bring the render target up to date for later frames.
            PageSet pages;
            markRect(pages, si.psm, si.bp, si.bw, srcX, srcY, frame.width, frame.height);
            if (r.dirtyOver(pages, surface))
            {
                h.hostSync |= pages;
                ++r.stats.hostSyncRequests;
            }
            else
                r.ensureFresh(m_mem, surface, x0, y0, x1, y1, "present");
            if (r.anyTile(si.gpuDirty, surface, x0, y0, x1, y1))
            {
                h.hostSync |= pages;
                ++r.stats.hostSyncRequests;
            }
            if (h.thread)
                h.learn(geometry);
            h.presentRequested.store(true, std::memory_order_relaxed);
            ++r.stats.presentsStale;
        }
        else if (static_cast<size_t>(surface) < m_gl->surfaces.size() || si.pending)
        {
            // Snapshot the display rect at the latch, so later draws into the same buffer never
            // show half-finished. latchPoint() has queued it already unless the geometry is new.
            const uint32_t slot = h.nextSlot;
            const uint64_t target = h.slotTarget[slot] + (latchedHere ? 0u : 1u);
            if (!latchedHere)
                pushSnapshot(surface, srcX, srcY, frame.width, frame.height);
            h.learn(geometry);
            ++r.stats.presentWaits;
            const auto snapshotDone = [&] { return m_gl->presentSlots[slot].serial >= target; };
            const auto waitStart = std::chrono::steady_clock::now();
            const bool snapped = m_exactPresents ? (h.flushed.wait(lock, snapshotDone), true)
                                                 : h.flushed.wait_for(lock, std::chrono::milliseconds(8), snapshotDone);
            ps2x::perf::presentWaitNs.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - waitStart).count()),
                                                std::memory_order_relaxed);
            if (snapped)
            {
                h.nextSlot = slot ^ 1u;
                snapSlot = static_cast<int32_t>(slot);
            }
            else
                ++r.stats.presentWaitTimeouts; // the snapshot lands later; keep showing the last one
            useGl = true;
        }
    }
    else
    {
        const PageSet pages = displayPages(request, frame);
        if (r.dirtyOver(pages, -1))
        {
            h.hostSync |= pages;
            h.presentRequested.store(true, std::memory_order_relaxed);
            ++r.stats.hostSyncRequests;
        }
    }

    if (useGl)
    {
        // The picture is the GL one: the frame keeps its size, and its pixels are filled only for frame dumps.
        if (frame.width != 0u && frame.height != 0u)
            frame.pixels.assign(static_cast<size_t>(640u) * 512u * 4u, 0u);
        // A timed-out snapshot keeps the previous presentation (the last completed frame).
        if (snapSlot >= 0)
        {
            const Replayer::PresentSlot &ps = m_gl->presentSlots[static_cast<size_t>(snapSlot)];
#if !defined(__EMSCRIPTEN__) // web: one GS context, frames reach the host as bitmaps (postFrameToPage)
            if (h.fence)
                glWaitSync(h.fence, 0, GL_TIMEOUT_IGNORED); // host context: sample after the copy
#endif
            m_gl->presentation = {ps.tex, ps.w, ps.h, 0u, 0u, ps.w, ps.h};
            m_gl->hasPresentation = true;
        }
        ++r.stats.presentsGpu;
        // Also after a timeout: dump what the window keeps showing, not stale local memory.
        if (m_gl->hasPresentation && m_gl->presentation.texWidth == frame.width &&
            m_gl->presentation.texHeight == frame.height && h.readbackFrames && frame.pixels.size() >= static_cast<size_t>(640u) * frame.height * 4u &&
            frame.width <= 640u)
            readbackTex = m_gl->presentation.texture; // read after releasing the lock (below)
    }
    else
    {
        m_gl->hasPresentation = false;
        ++r.stats.presentsCpu;
    }
    if (!useGl && frame.width != 0u && frame.height != 0u)
    {
        lock.unlock(); // several ms: the producer may flip and clear the latched buffer meanwhile
        frame = m_mem.Present(request);
        lock.lock();
    }
    if (readbackTex != 0u)
    {
        // The producer keeps drawing meanwhile: only the host context and its own FBO are used,
        // and the present texture is not rewritten before the next snapshot.
        lock.unlock();
        {
            const uint64_t t0 = nowNs();
            if (!h.readFbo)
                glGenFramebuffers(1, &h.readFbo);
            glBindFramebuffer(GL_FRAMEBUFFER, h.readFbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, readbackTex, 0);
            glPixelStorei(GL_PACK_ALIGNMENT, 4);
            if (const uint32_t k = static_cast<uint32_t>(gsScale()); k > 1u)
            {
                // Frame dumps stay at GS size: the middle sample of each block.
                std::vector<uint32_t> big(static_cast<size_t>(frame.width) * k * frame.height * k);
                glReadPixels(0, 0, static_cast<GLsizei>(frame.width * k), static_cast<GLsizei>(frame.height * k), GL_RGBA,
                             GL_UNSIGNED_BYTE, big.data());
                for (uint32_t y = 0; y < frame.height; ++y)
                    for (uint32_t x = 0; x < frame.width; ++x)
                        std::memcpy(frame.pixels.data() + (static_cast<size_t>(y) * 640u + x) * 4u,
                                    &big[(static_cast<size_t>(y) * k + k / 2u) * frame.width * k + x * k + k / 2u], 4u);
            }
            else
            {
                glPixelStorei(GL_PACK_ROW_LENGTH, 640);
                glReadPixels(0, 0, static_cast<GLsizei>(frame.width), static_cast<GLsizei>(frame.height), GL_RGBA,
                             GL_UNSIGNED_BYTE, frame.pixels.data());
                glPixelStorei(GL_PACK_ROW_LENGTH, 0);
            }
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            for (size_t i = 3; i < frame.pixels.size(); i += 4)
                frame.pixels[i] = 0xFFu;
            readbackNs = nowNs() - t0;
        }
        lock.lock();
        r.stats.nsHostReadback += readbackNs;
    }
    r.stats.nsPresentLocked += nowNs() - tLock;
    ++g_presentCount;
    // PS2X_GS_DUMP=N: print every primitive recorded between two presents, once, after N.
    if (g_dumpState == 2 && g_dumpedPrims >= g_dumpMinPrims)
    {
        g_dumping.store(false);
        g_dumpState = 3;
        std::fprintf(stderr, "[gs:gpu:dump] end of interval, present %llu\n", static_cast<unsigned long long>(g_presentCount));
    }
    else if (g_dumpState == 1 && g_presentCount >= g_dumpAfter && haveTarget && frame.height >= 448u)
    {
        g_dumpState = 2;
        g_dumping.store(true);
        std::fprintf(stderr, "[gs:gpu:dump] begin interval after present %llu\n", static_cast<unsigned long long>(g_presentCount));
    }
    // PS2X_PERF_LOG=1 prints these every 60 pictures, next to its per-second [perf] lines.
    static const uint64_t statsEvery = std::getenv("PS2X_PERF_LOG") ? 60u : 300u;
    if (g_options.stats && (g_presentCount % statsEvery) == 0u)
    {
        std::fprintf(stderr, "[gs:gpu:present] target=%d gl=%d %s\n", haveTarget ? surface : -1, useGl ? 1 : 0, r.lastPresent);
        const Stats stats = r.stats;
        printStats(stats);
        uint64_t dropped = 0u;
#if defined(__EMSCRIPTEN__)
        dropped = m_gl->m_framesDropped;
#endif
        std::fprintf(stderr, "[gs:gpu:tex] cached=%zu (%.0f MB of %.0f MB) framesNotPosted=%llu\n", r.textures.size(),
                     static_cast<double>(r.textureBytes) / 1048576.0, static_cast<double>(kTextureBudgetBytes) / 1048576.0,
                     static_cast<unsigned long long>(dropped));
        {
            uint64_t idxN = 0u, idxMB = 0u, rgbaN = 0u, rgbaMB = 0u, varN = 0u, varMB = 0u;
            for (const auto &[k, e] : r.textures)
            {
                (e.indexes ? idxN : rgbaN) += 1u;
                (e.indexes ? idxMB : rgbaMB) += e.glBytes;
                varN += e.variants.size();
                for (const auto &v : e.variants)
                    varMB += v.glBytes;
            }
            std::fprintf(stderr, "[gs:gpu:tex] index entries=%llu (%.0f MB) colour entries=%llu (%.0f MB) variants=%llu (%.0f MB)\n",
                         (unsigned long long)idxN, idxMB / 1048576.0, (unsigned long long)rgbaN, rgbaMB / 1048576.0,
                         (unsigned long long)varN, varMB / 1048576.0);
        }
        for (size_t i = 0; i < r.surfaces.size(); ++i)
        {
            const SurfaceInfo &si = r.surfaces[i];
            std::fprintf(stderr, "[gs:gpu:surf] %zu %s bp=%u bw=%u psm=0x%x refreshPx=%llu writebackPx=%llu\n", i,
                         si.depth ? "depth" : "color", si.bp, si.bw, si.psm, (unsigned long long)si.refreshPx,
                         (unsigned long long)si.writebackPx);
        }
        for (const auto &[cause, px] : r.refreshByCause)
            std::fprintf(stderr, "[gs:gpu:refresh-cause] %s px=%llu\n", cause.c_str(), (unsigned long long)px);
        {
            std::vector<std::pair<uint64_t, std::string>> top;
            for (const auto &[k, n] : r.decodeByReason)
                top.emplace_back(n, k);
            std::sort(top.rbegin(), top.rend());
            for (size_t i = 0; i < top.size() && i < 12u; ++i)
                std::fprintf(stderr, "[gs:gpu:decode] %llu x %s\n", (unsigned long long)top[i].first, top[i].second.c_str());
        }
        for (const auto &[cause, px] : r.writebackByCause)
            std::fprintf(stderr, "[gs:gpu:writeback-cause] %s px=%llu\n", cause.c_str(), (unsigned long long)px);
    }
    return frame;
}
