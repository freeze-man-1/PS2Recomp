#pragma once

// The CPU rasterizer: the reference renderer (PS2X_GS=cpu). Draws into GSLocalMemory, which also handles transfers,
// CLUTs, clears and presentation.

#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_local_memory.h"

class GSCpuBackend final : public GSRasterBackend, public GSLocalMemory
{
public:
    GSCpuBackend() = default;

    void Initialize(uint8_t *vram, uint32_t vramSize) override { GSLocalMemory::Initialize(vram, vramSize); }
    void Reset() override { GSLocalMemory::Reset(); }

    void Submit(const GSPrimitiveBatch &batch) override;
    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override { GSLocalMemory::LoadClut(tex0, texclut); }
    void BeginTransfer(const GSTransferCommand &command) override { GSLocalMemory::BeginTransfer(command); }
    void UploadImage(const uint8_t *data, uint32_t sizeBytes) override { GSLocalMemory::UploadImage(data, sizeBytes); }

    void Flush() override;
    void TextureFlush() override { GSLocalMemory::TextureFlush(); }
    void Sync(GSSyncReason reason) override;
    PresentationFrame Present(const GSPresentationRequest &request) override { return GSLocalMemory::Present(request); }

    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override { return GSLocalMemory::ClearFramebuffer(context, rgba); }
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override
    {
        return GSLocalMemory::ConsumeLocalToHostBytes(dst, maxBytes);
    }

    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override
    {
        return GSLocalMemory::ReadVram(psm, base, bw, x, y);
    }
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override
    {
        GSLocalMemory::WriteVram(psm, base, bw, x, y, value);
    }
    void SnapshotVram(std::vector<uint8_t> &out) const override { GSLocalMemory::SnapshotVram(out); }
    void SaveLocalMemory(std::vector<uint8_t> &vram, std::array<uint16_t, 512> &clut, std::array<uint32_t, 2> &clutCbp) const override
    {
        GSLocalMemory::SaveState(vram, clut, clutCbp);
    }
    bool RestoreLocalMemory(const std::vector<uint8_t> &vram, const std::array<uint16_t, 512> &clut, const std::array<uint32_t, 2> &clutCbp) override
    {
        return GSLocalMemory::RestoreState(vram, clut, clutCbp);
    }
    GSTransferSnapshot GetTransferSnapshot() const override { return GSLocalMemory::GetTransferSnapshot(); }

private:
    // Everything WritePixel needs that is the same for every pixel of a primitive (registers decoded, the
    // alpha-test outcomes, the frame and Z buffer address setup), built once per primitive by SetupPixelPipe().
    struct PixelPipe;

    void DrawPrimitive(const GSPrimitiveBatch &batch);
    void DrawSprite(const GSPrimitiveBatch &batch, const PixelPipe &pipe);
    void DrawTriangle(const GSPrimitiveBatch &batch, const PixelPipe &pipe);
    void DrawLine(const GSPrimitiveBatch &batch, const PixelPipe &pipe);
    void SetupPixelPipe(const GSDrawState &state, PixelPipe &pipe) const;
    void WritePixel(const PixelPipe &pipe, int x, int y, int z, uint8_t r, uint8_t g, uint8_t b, uint8_t a, uint8_t fog);
    uint32_t SampleTexture(const GSDrawState &state, float s, float t, float q, uint16_t u, uint16_t v);
    void PrepareTextureRegion(const GSPrimitiveBatch &batch);
    void SetupTextureSampler(const GSDrawState &state);

    // SampleTexture's view of the primitive's texture registers, decoded once per primitive.
    struct TextureSampler
    {
        int texW = 1, texH = 1;
        float texWf = 1.0f, texHf = 1.0f;
        uint8_t wrapU = 0, wrapV = 0;
        uint16_t minU = 0, maxU = 0, minV = 0, maxV = 0;
        bool fixedUv = false, linear = false;
    };
    TextureSampler m_sampler;
    // DrawSprite's per-column texture coordinates.
    std::vector<float> m_spriteColumnS;
    std::vector<uint16_t> m_spriteColumnU;

    // The texels one primitive can sample, decoded once before it is drawn (CLUT, TEXA and swizzle applied), so
    // a pixel reads an array instead of decoding up to four texels. Samples outside it decode as before.
    struct TextureRegion
    {
        bool valid = false;
        int u0 = 0, v0 = 0, w = 0, h = 0;
        std::vector<uint32_t> texels;
    };
    TextureRegion m_region;
};
