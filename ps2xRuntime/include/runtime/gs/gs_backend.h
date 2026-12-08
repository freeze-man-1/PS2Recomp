#pragma once

#include "runtime/gs/gs_types.h"

#include <array>
#include <cstdint>
#include <vector>

class GSRasterBackend
{
public:
    virtual ~GSRasterBackend() = default;

    virtual void Initialize(uint8_t *vram, uint32_t vramSize) = 0;
    virtual void Reset() = 0;

    virtual void Submit(const GSPrimitiveBatch &batch) = 0;
    // `count` triangles (3 vertices each) that share `state`, in draw order. The same as one Submit() per triangle;
    // a backend can take them in one call instead.
    virtual void SubmitTriangles(const GSDrawState &state, const GSVertex *vertices, uint32_t count)
    {
        GSPrimitiveBatch batch{};
        batch.state = state;
        batch.vertexCount = 3u;
        for (uint32_t i = 0; i < count; ++i)
        {
            for (uint32_t v = 0; v < 3u; ++v)
                batch.vertices[v] = vertices[i * 3u + v];
            Submit(batch);
        }
    }
    // A PACKED GIF loop of triangles (see gs_packed.h) starting from `start`, drawn under `state`: true when the
    // backend took it (it decodes the packet itself, later); false and the front end decodes it.
    virtual bool SubmitPacked(const GSDrawState &, const struct GSPackedState &, const uint8_t *, const uint8_t *, uint32_t, uint32_t)
    {
        return false;
    }
    virtual void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) = 0;

    virtual void BeginTransfer(const GSTransferCommand &command) = 0;
    virtual void UploadImage(const uint8_t *data, uint32_t sizeBytes) = 0;

    virtual void Flush() = 0;
    virtual void TextureFlush() = 0;
    virtual void Sync(GSSyncReason reason) = 0;
    // Called with the front end's state lock held, right before the Flush/Sync/Present that shows `request`:
    // nothing can be drawn between the moment `request` was read and this call.
    virtual void LatchPoint(const GSPresentationRequest &) {}
    virtual PresentationFrame Present(const GSPresentationRequest &request) = 0;

    virtual bool ClearFramebuffer(const GSContext &context, uint32_t rgba) = 0;
    virtual uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) = 0;

    virtual uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const = 0;
    virtual void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) = 0;
    virtual void SnapshotVram(std::vector<uint8_t> &out) const = 0;
    virtual GSTransferSnapshot GetTransferSnapshot() const = 0;

    // Save states. SaveLocalMemory: local memory with everything drawn so far in it, and the CLUT buffer.
    // RestoreLocalMemory: puts them back and forgets every cached texture and render target; false when the backend
    // cannot.
    virtual void SaveLocalMemory(std::vector<uint8_t> &vram, std::array<uint16_t, 512> &clut, std::array<uint32_t, 2> &clutCbp) const
    {
        SnapshotVram(vram);
        clut.fill(0u);
        clutCbp.fill(0u);
    }
    virtual bool RestoreLocalMemory(const std::vector<uint8_t> &, const std::array<uint16_t, 512> &, const std::array<uint32_t, 2> &)
    {
        return false;
    }
};
