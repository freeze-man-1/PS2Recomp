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
    void DrawPrimitive(const GSPrimitiveBatch &batch);
    void DrawSprite(const GSPrimitiveBatch &batch);
    void DrawTriangle(const GSPrimitiveBatch &batch);
    void DrawLine(const GSPrimitiveBatch &batch);
    void WritePixel(const GSDrawState &state, int x, int y, int z, uint8_t r, uint8_t g, uint8_t b, uint8_t a, uint8_t fog);
    uint32_t SampleTexture(const GSDrawState &state, float s, float t, float q, uint16_t u, uint16_t v);
};
