#pragma once

// GS stream recording and replay: the exact sequence of calls the GS front end makes on its raster
// backend, saved to a file so it can be replayed through any backend, with the same input every time.
//
// Recording: GSStreamRecorder wraps the real backend and forwards every call. Starting at a display
// latch it writes the backend's local memory (after a full flush and sync) and then every call, up to
// a number of latches. The runtime installs it when PS2X_GS_RECORD=<file> is set:
//   PS2X_GS_RECORD_START=<latches to skip, default 0>  PS2X_GS_RECORD_FRAMES=<latches, default 600>
//
// A path ending in ".zst" is written and read through the zstd command (about 4x smaller).
//
// Replay: replayGsStream() feeds a file to a fresh backend and reports each Present().
// ps2x_gs_replay (src/tools/gs_replay.cpp) is the command-line tool around it.
//
// The file stores the structs as they are laid out in memory, so it is only valid for builds with the
// same struct layouts; the header records their sizes and replay refuses a file that does not match.

#include "runtime/gs/gs_backend.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

class GSStreamRecorder final : public GSRasterBackend
{
public:
    struct Options
    {
        std::string path;
        uint64_t startLatch = 0u; // latches to let pass before recording starts
        uint64_t latches = 600u;  // latches to record
        bool onKey = false;       // PS2X_GS_RECORD_START=key: each F9 press records `latches` into <path>-<n>
    };

    GSStreamRecorder(std::unique_ptr<GSRasterBackend> inner, Options options);
    ~GSStreamRecorder() override;

    GSRasterBackend *inner() const { return m_inner.get(); }
    bool recording() const;

    void Initialize(uint8_t *vram, uint32_t vramSize) override;
    void Reset() override;
    void Submit(const GSPrimitiveBatch &batch) override;
    void SubmitTriangles(const GSDrawState &state, const GSVertex *vertices, uint32_t count) override;
    void LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut) override;
    void BeginTransfer(const GSTransferCommand &command) override;
    void UploadImage(const uint8_t *data, uint32_t sizeBytes) override;
    void Flush() override;
    void TextureFlush() override;
    void Sync(GSSyncReason reason) override;
    void LatchPoint(const GSPresentationRequest &request) override;
    PresentationFrame Present(const GSPresentationRequest &request) override;
    bool ClearFramebuffer(const GSContext &context, uint32_t rgba) override;
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes) override;
    uint32_t ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const override;
    void WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value) override;
    void SnapshotVram(std::vector<uint8_t> &out) const override;
    GSTransferSnapshot GetTransferSnapshot() const override;

private:
    void begin();  // m_lock held
    void finish(); // m_lock held
    void put(const void *data, size_t size) const; // m_lock held, recording
    template <typename T>
    void putValue(const T &value) const { put(&value, sizeof(T)); }

    std::unique_ptr<GSRasterBackend> m_inner;
    Options m_options;
    mutable std::mutex m_lock;
    mutable FILE *m_file = nullptr;
    mutable uint64_t m_bytes = 0u; // written so far, before compression
    bool m_active = false;
    bool m_done = false;
    uint64_t m_latches = 0u;     // latches seen
    uint64_t m_recorded = 0u;    // latches recorded
    bool m_keyWasDown = false;   // onKey: F9 seen down at the previous latch
    bool m_keyArmed = false;     // onKey: F9 pressed, recording starts at the next latch between transfers
    unsigned m_clips = 0u;       // onKey: clips started
    std::string m_basePath;      // onKey: the path the clip numbers go into
};

struct GSStreamReplayStats
{
    uint64_t calls = 0u;
    uint64_t presents = 0u;
    uint64_t latches = 0u;
    uint64_t readMismatches = 0u; // ReadVram / ConsumeLocalToHostBytes results that differ from the recording
    bool truncated = false;       // the file ends inside a record (the recording process was stopped)
    std::string error;            // empty when the file was read to its end
};

// Replays `path` into `backend`, which must be newly constructed (replay calls Initialize()). `vram` receives the
// local memory the backend is initialized with and must stay alive as long as the backend. `onPresent` runs after
// every Present() with its 0-based index; return false to stop.
GSStreamReplayStats replayGsStream(const std::string &path,
                                   GSRasterBackend &backend,
                                   std::vector<uint8_t> &vram,
                                   const std::function<bool(uint64_t index, const GSPresentationRequest &request,
                                                            const PresentationFrame &frame)> &onPresent);

// Installs a GSStreamRecorder around `backend` when PS2X_GS_RECORD is set; otherwise returns it unchanged.
std::unique_ptr<GSRasterBackend> wrapWithGsStreamRecorderFromEnv(std::unique_ptr<GSRasterBackend> backend);
