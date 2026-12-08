#pragma once

// The GS's 4 MB of local memory and everything that reads or writes it without drawing: image transfers (host to
// local, local to local, local to host), CLUT loads, framebuffer clears, texture decoding and building the displayed
// frame from the read circuits.
//
// The GPU renderer keeps one as its texture store: this game uploads 8-bit indexed textures as 32-bit images at half
// width (and other formats in other layouts), and only the GS's own memory layout turns one into the other.
// GSCpuBackend adds the CPU rasterizer on top (the reference renderer, PS2X_GS=cpu).

#include "runtime/gs/gs_backend.h"
#include "runtime/gs/gs_texture_page_cache.h"

#include <array>
#include <mutex>
#include <vector>

class GSLocalMemory
{
public:
    GSLocalMemory();

    void Initialize(uint8_t *vram, uint32_t vramSize);
    void Reset();

    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut);
    void BeginTransfer(const GSTransferCommand &command);
    void UploadImage(const uint8_t *data, uint32_t sizeBytes);
    void TextureFlush();
    bool ClearFramebuffer(const GSContext &context, uint32_t rgba);
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes);
    // The frame the read circuits show, built from local memory.
    PresentationFrame Present(const GSPresentationRequest &request);
    // What Present() would show (size, display and source buffers) without building its pixels: `pixels` stays
    // empty. Reads live memory under the lock instead of copying it.
    PresentationFrame PresentGeometry(const GSPresentationRequest &request);

    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const;
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value);
    void SnapshotVram(std::vector<uint8_t> &out) const;
    GSTransferSnapshot GetTransferSnapshot() const;
    // Save states: local memory and the CLUT buffer. RestoreState also drops transfers in progress and cached pages.
    void SaveState(std::vector<uint8_t> &vram, std::array<uint16_t, 512> &clut, std::array<uint32_t, 2> &clutCbp) const;
    bool RestoreState(const std::vector<uint8_t> &vram, const std::array<uint16_t, 512> &clut, const std::array<uint32_t, 2> &clutCbp);

    // The TEX0 texture of `state` over [0,width) x [0,height), RGBA8 per texel, point sampled as the GS samples
    // in-range texel coordinates (CLUT, TEXA, swizzle); coordinates past the texture size repeat.
    void DecodeTextureRgba(const GSDrawState &state, uint32_t width, uint32_t height, std::vector<uint32_t> &out);
    // An indexed (T8, T4, T8H, T4HL, T4HH) TEX0 texture over [0,width) x [0,height) as raw palette indexes, one byte
    // per texel, row-major; width and height within the texture size.
    void DecodeTextureIndices(const GSDrawState &state, uint32_t width, uint32_t height, std::vector<uint8_t> &out);
    // The colours of indexes 0..255 of an indexed TEX0 texture (CLUT and TEXA applied, RGBA8); a 4-bit texture uses 0..15.
    void BuildPalette(const GSDrawState &state, uint32_t out[256]);
    // Writes raw values (row-major) into a rect, as WriteVram() would.
    void WriteRectRaw(uint32_t psm, uint32_t basePtr, uint32_t bw, uint32_t x0, uint32_t y0,
                      uint32_t width, uint32_t height, const uint32_t *values);
    // Raw ReadVram() values of a rect, row-major.
    void ReadRectRaw(uint32_t psm, uint32_t basePtr, uint32_t bw, uint32_t x0, uint32_t y0,
                     uint32_t width, uint32_t height, std::vector<uint32_t> &out) const;

protected:
    void ResetUnlocked();
    void LoadClutUnlocked(const GSTex0Reg &tex0, const GSTexClutReg &texclut);
    uint32_t ReadVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const;
    uint32_t ReadTextureVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y);
    void WriteVramUnlocked(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value);
    uint32_t LookupCLUT(const GSDrawState &state, uint8_t index, uint8_t cpsm, uint8_t csm, uint8_t csa, uint8_t sourcePsm);
    // One texel of the TEX0 texture as RGBA8 (CLUT and TEXA applied); x and y already wrapped.
    uint32_t TexelUnlocked(const GSDrawState &state, uint32_t x, uint32_t y);

    void PerformLocalToLocalTransfer();
    void PerformLocalToHostTransfer();
    PresentationFrame PresentFromLocalMemory(const GSPresentationRequest &request, bool withPixels = true);
    bool FrameHasNonBlackUnlocked(const GSFrameReg &frame, uint32_t width, uint32_t height, bool frameBaseIsPages,
                                  uint32_t sourceOriginX, uint32_t sourceOriginY) const;
    bool CopyFrameToHostRgba(const GSFrameReg &frame,
                             uint32_t width,
                             uint32_t height,
                             std::vector<uint8_t> &outPixels,
                             bool preserveAlpha,
                             bool useLocalMemoryLayout,
                             bool frameBaseIsPages,
                             uint32_t sourceOriginX,
                             uint32_t sourceOriginY) const;

    using WriteVramFunc = void (*)(uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
    using ReadVramFunc = uint32_t (*)(uint8_t *, uint32_t, uint32_t, uint32_t, uint32_t);

    static constexpr size_t kPsmHandlerCount = 1u << 6u;
    mutable std::mutex m_mutex;
    uint8_t *m_vram = nullptr;
    uint32_t m_vramSize = 0;
    std::array<ReadVramFunc, kPsmHandlerCount> m_readVramFuncs{};
    std::array<WriteVramFunc, kPsmHandlerCount> m_writeVramFuncs{};
    std::array<uint16_t, 512> m_clut{};
    std::array<uint32_t, 2> m_clutCbp{};
    GSMem::TexturePageCache m_texturePageCache;

    GSTransferCommand m_transfer{};
    GSTransferSnapshot m_transferState{};
    std::vector<uint8_t> m_localToHostBuffer;
    size_t m_localToHostReadPos = 0;
};
