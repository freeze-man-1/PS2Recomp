#pragma once

// GS memory-use catalogue (stage 1 of docs/native-gs-plan.md in the game repository).
//
// A raster backend that draws nothing. It follows a replayed GS stream, remembers for every 256-byte block of
// local memory which call wrote it last (texture transfer, colour or depth drawing, clear, local copy) and in which
// format, and checks every read against that: textures, CLUT loads, the displayed buffer, the area a draw covers
// (its old contents still show where the draw blends or leaves gaps) and transfers that read local memory.
// Reads are grouped by (reader, writer) pair, so the report lists each way the game reuses memory, with counts.

#include "runtime/gs/gs_backend.h"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

class GSCatalogueBackend final : public GSRasterBackend
{
public:
    GSCatalogueBackend();

    std::string report() const;

    void Initialize(uint8_t *vram, uint32_t vramSize) override;
    void Reset() override {}
    void Submit(const GSPrimitiveBatch &batch) override;
    void SubmitTriangles(const GSDrawState &state, const GSVertex *vertices, uint32_t count) override;
    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override;
    void BeginTransfer(const GSTransferCommand &command) override;
    void UploadImage(const uint8_t *, uint32_t) override {}
    void Flush() override {}
    void TextureFlush() override {}
    void Sync(GSSyncReason) override {}
    void LatchPoint(const GSPresentationRequest &) override { ++m_frame; }
    PresentationFrame Present(const GSPresentationRequest &request) override;
    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override;
    uint32_t ConsumeLocalToHostBytes(uint8_t *, uint32_t) override { return 0u; }
    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override;
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override;
    void SnapshotVram(std::vector<uint8_t> &out) const override { out.clear(); }
    GSTransferSnapshot GetTransferSnapshot() const override { return {}; }

    enum class Kind : uint8_t
    {
        Initial,     // not written since the clip started
        Transfer,    // host -> local image transfer
        Color,       // drawn into as a colour buffer
        Depth,       // drawn into as a depth buffer
        Clear,       // ClearFramebuffer
        LocalCopy,   // local -> local transfer
        Poke,        // WriteVram
        Texture,     // read kinds from here on
        Clut,
        Display,
        Target,      // the area a draw covers, in the draw's colour format
        DepthTarget, // the same for its depth buffer
        Readback,    // local -> host transfer
        CopySource,  // local -> local transfer source
        Peek,        // ReadVram
    };

    struct Surface
    {
        Kind kind = Kind::Initial;
        uint8_t psm = 0u;
        uint16_t bw = 0u; // 64-pixel units
        uint32_t base = 0u; // block
    };

private:
    struct Writer
    {
        Surface surface;
        uint32_t frame = 0u;
    };

    struct Key
    {
        Surface reader;
        Surface writer;
        bool operator==(const Key &o) const;
    };
    struct KeyHash
    {
        size_t operator()(const Key &k) const;
    };
    struct Use
    {
        uint64_t calls = 0u;
        uint64_t blocks = 0u;
        uint32_t firstFrame = UINT32_MAX;
        uint32_t lastFrame = 0u;
        uint32_t minAge = UINT32_MAX; // frames between the write and the read, smallest seen
    };

    // Visits the blocks a rectangle of a buffer covers.
    template <typename Fn>
    void forBlocks(uint8_t psm, uint32_t base, uint32_t bw, int32_t x0, int32_t y0, int32_t x1, int32_t y1, Fn &&fn) const;
    void write(const Surface &s, int32_t x0, int32_t y0, int32_t x1, int32_t y1);
    void read(const Surface &s, int32_t x0, int32_t y0, int32_t x1, int32_t y1) const; // one read call
    void draw(const GSDrawState &state, const GSVertex *v, uint32_t count);

    std::vector<Writer> m_blocks; // 16384 blocks
    uint32_t m_frame = 0u;
    mutable std::unordered_map<Key, Use, KeyHash> m_uses;
    mutable std::unordered_map<Key, uint64_t, KeyHash> m_callBlocks; // scratch for one read call
    uint64_t m_draws = 0u, m_transfers = 0u, m_cluts = 0u;
    uint32_t m_clutCbp[2] = {0u, 0u}; // CBP0/CBP1 for CLD 2-5
};
