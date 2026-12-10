#pragma once

// OpenGL ES 3.0 / WebGL2 GS raster backend.
//
// Primitives are only rasterized by GL, on the GS producer thread through a shared surfaceless worker context.
// Local memory (GSLocalMemory, no rasterizer) only receives uploads (image transfers, clears, pokes): textures and CLUTs are decoded
// from it. Uploads reach the GL render targets as exact rectangles, a texture lying in a render target GL drew is
// sampled straight from it, and GL pixels never go back to local memory except as counted fallbacks: a texture, CLUT,
// readback or displayed frame over GL-drawn memory that no render target can serve directly, an upload into another
// layout's GL-drawn tiles, and one view of memory re-reading tiles another view drew (PS2X_GS_STATS=1 prints them as
// [gs:gpu:native]). Tiles changed in local memory are re-read before GL draws over them ("stale").
//
// Only compiled for hosts with a GLES3 context (PS2X_HAS_GLES3). Not included by
// ps2_runtime.h / gs_frontend.h, so changing it does not rebuild recompiled code.

#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_local_memory.h"

#include <bitset>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

class GsCommandThread; // gs_gpu_backend.cpp

class GSGpuBackend final : public GSRasterBackend
{
public:
    GSGpuBackend();
    ~GSGpuBackend() override;

    // The installed instance (set by the constructor, cleared by the destructor), so the
    // runtime's present path can reach it without widening the GSRasterBackend interface.
    static GSGpuBackend *active();

    struct Presentation
    {
        uint32_t texture = 0u; // GL texture name of the displayed render target
        uint32_t texWidth = 0u;
        uint32_t texHeight = 0u;
        uint32_t srcX = 0u;
        uint32_t srcY = 0u;
        uint32_t width = 0u;
        uint32_t height = 0u;
    };
    // Host thread only. The render target chosen by the last Present(), when the displayed
    // frame maps to one directly (single read circuit, no preferred-source substitution).
    bool presentation(Presentation &out) const;

    // Host thread, with the GS state lock held so no draw can slip in after `request` was read:
    // queues the snapshot of the displayed buffer that the following Present() will show.
    void latchPoint(const GSPresentationRequest &request);

    void Initialize(uint8_t *vram, uint32_t vramSize) override;
    void Reset() override;

    void Submit(const GSPrimitiveBatch &batch) override;
    void SubmitTriangles(const GSDrawState &state, const GSVertex *vertices, uint32_t count) override;
    bool SubmitPacked(const GSDrawState &state, const GSPackedState &start, const uint8_t *data, const uint8_t *regs,
                      uint32_t nreg, uint32_t nloop) override;
    // A skinPersp or plainPersp call (src/lib/gs/gs_skin.h, gs_plain.h records) the GS thread turns into the PACKED loop
    // SubmitPacked() would take. write(source, at) writes the record's `bytes` straight into the GS ring.
    bool SubmitSkinned(const GSDrawState &state, const GSPackedState &start, uint32_t bytes, void (*write)(const void *, uint8_t *),
                       const void *source, uint32_t nloop, bool plain);
    // GPU thread: a run of `count` triangles (3 GSVertex each) under batch.state, recorded under one lock.
    void SubmitRun(GSPrimitiveBatch &batch, const uint8_t *vertices, uint32_t count);
    // GS thread, PS2X_GPU_SKIN_SHADER: records `first` (the strip's first triangle, decoded on the CPU) and then the
    // whole skinPersp record as a draw of the skinning pass; `bounds` from gs_skin.h screenBounds(). 0: nothing recorded; 1: all of it; 2: only `first`
    // (the caller records the other triangles).
    int SubmitSkinRun(GSPrimitiveBatch &batch, const GSVertex *first, const uint8_t *record, uint32_t bytes, uint32_t tris,
                      const float *bounds);
    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override;
    void BeginTransfer(const GSTransferCommand &command) override;
    void UploadImage(const uint8_t *data, uint32_t sizeBytes) override;

    void Flush() override;
    void TextureFlush() override;
    void Sync(GSSyncReason reason) override;
    void LatchPoint(const GSPresentationRequest &request) override { latchPoint(request); }
    PresentationFrame Present(const GSPresentationRequest &request) override;
    // Host thread, after Present(): reads the displayed render target (the area presentation() names) as RGBA8,
    // top row first. For tools that compare frames; false when the last Present() chose no render target.
    bool readPresentation(std::vector<uint8_t> &rgba, uint32_t &width, uint32_t &height) const;
    // For replays: Present() waits for the latched frame however long it takes (instead of showing the last frame
    // again after 8 ms), the worker handles what a present asks for before any later command, and nothing is
    // flushed on a timer. The live game keeps the bounds so a slow frame cannot stall the window.
    void setExactPresents(bool exact) { m_exactPresents = exact; }

    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override;
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override;

    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override;
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override;
    void SnapshotVram(std::vector<uint8_t> &out) const override;
    void SaveLocalMemory(std::vector<uint8_t> &vram, std::array<uint16_t, 512> &clut, std::array<uint32_t, 2> &clutCbp) const override;
    bool RestoreLocalMemory(const std::vector<uint8_t> &vram, const std::array<uint16_t, 512> &clut, const std::array<uint32_t, 2> &clutCbp) override;
    GSTransferSnapshot GetTransferSnapshot() const override;

    static constexpr uint32_t kVramPages = 512u; // 4 MiB / 8 KiB
    using PageSet = std::bitset<kVramPages>;

    struct Recorder; // producer-side state (gs_gpu_backend.cpp)
    struct Replayer; // GL state of the context that rasterizes (gs_gpu_backend.cpp)
    struct HostState; // presentation-context state (authoritative mode)

    // Authoritative mode, producer thread, m_mutex held.
    bool onWorker() const;
    void serviceProducer();        // worker setup + flushes requested by the host thread
    void serviceIdle();            // command thread: nothing queued
#if defined(__EMSCRIPTEN__)
    void showOnScreen();           // web direct display, GS thread: draw the next snapshot into the page's canvas
#endif
    void flushGpu();               // replay recorded commands into GL
    void syncPagesToVram(const PageSet &pages); // write gpuDirty tiles over `pages` back

private:
    GsCommandThread *queue() const;
    void pushSnapshot(int32_t surface, uint32_t x, uint32_t y, uint32_t w, uint32_t h); // m_mutex held
    PresentationFrame presentAuthoritative(const GSPresentationRequest &request);

    bool m_exactPresents = false;
    GSLocalMemory m_mem; // uploads land here; textures and CLUTs are decoded from it
    mutable std::mutex m_mutex; // serializes producer calls against Present()'s hand-off
    std::unique_ptr<Recorder> m_rec;
    std::unique_ptr<Replayer> m_gl;
    std::unique_ptr<HostState> m_host;
};
