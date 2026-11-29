#include "runtime/gs/gs_stream.h"
#include "ps2_host_backend.h"

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <type_traits>

// File layout (little-endian, structs as laid out in memory):
//   "PS2XGSR\0", u32 version, u32 count, u32 sizes[count] (kLayout), u32 vramSize, vram bytes
//   then records: u8 op, payload (see Op), until Op::End or the end of the file.

namespace
{
    constexpr char kMagic[8] = {'P', 'S', '2', 'X', 'G', 'S', 'R', '\0'};
    constexpr uint32_t kVersion = 1u;

    enum class Op : uint8_t
    {
        Submit = 1,          // GSPrimitiveBatch
        SubmitTriangles = 2, // GSDrawState, u32 count, GSVertex[count * 3]
        LoadClut = 3,        // GSTex0Reg, GSTexClutReg
        BeginTransfer = 4,   // GSTransferCommand
        UploadImage = 5,     // u32 size, bytes
        Flush = 6,
        TextureFlush = 7,
        Sync = 8,            // u8 reason
        LatchPoint = 9,      // GSPresentationRequest
        Present = 10,        // GSPresentationRequest
        ClearFramebuffer = 11, // GSContext, u32 rgba
        ConsumeLocalToHost = 12, // u32 maxBytes, u32 returned, u32 FNV-1a of the returned bytes
        ReadVram = 13,       // u32 psm, base, bw, x, y, result
        WriteVram = 14,      // u32 psm, base, bw, x, y, value
        Reset = 15,
        SnapshotVram = 16,
        End = 17,
    };

    static_assert(std::is_trivially_copyable_v<GSPrimitiveBatch>);
    static_assert(std::is_trivially_copyable_v<GSDrawState>);
    static_assert(std::is_trivially_copyable_v<GSVertex>);
    static_assert(std::is_trivially_copyable_v<GSTransferCommand>);
    static_assert(std::is_trivially_copyable_v<GSPresentationRequest>);
    static_assert(std::is_trivially_copyable_v<GSContext>);

    const uint32_t kLayout[] = {
        sizeof(GSVertex), sizeof(GSDrawState), sizeof(GSPrimitiveBatch), sizeof(GSTex0Reg),
        sizeof(GSTexClutReg), sizeof(GSTransferCommand), sizeof(GSPresentationRequest), sizeof(GSContext),
    };
    constexpr uint32_t kLayoutCount = sizeof(kLayout) / sizeof(kLayout[0]);

    uint32_t fnv1a(const uint8_t *data, uint32_t size)
    {
        uint32_t h = 2166136261u;
        for (uint32_t i = 0; i < size; ++i)
            h = (h ^ data[i]) * 16777619u;
        return h;
    }

    bool isZstdPath(const std::string &path)
    {
        return path.size() > 4u && path.compare(path.size() - 4u, 4u, ".zst") == 0;
    }

    // "<path>.zst" goes through the zstd command (compressed on its own threads, about 4x smaller); anything else
    // is a plain file.
    FILE *openStream(const std::string &path, bool write)
    {
        if (!isZstdPath(path))
            return std::fopen(path.c_str(), write ? "wb" : "rb");
        std::string quoted = "'";
        for (char c : path)
            quoted += (c == '\'') ? std::string("'\\''") : std::string(1, c);
        quoted += "'";
        const std::string command = write ? "zstd -q -1 -T4 -f -o " + quoted + " -" : "zstd -q -dc " + quoted;
#if defined(_WIN32)
        return _popen(command.c_str(), write ? "wb" : "rb");
#else
        return popen(command.c_str(), write ? "w" : "r");
#endif
    }

    void closeStream(FILE *f, const std::string &path)
    {
        if (isZstdPath(path))
#if defined(_WIN32)
            _pclose(f);
#else
            pclose(f);
#endif
        else
            std::fclose(f);
    }

    uint64_t envU64(const char *name, uint64_t fallback)
    {
        const char *v = std::getenv(name);
        if (!v || !*v)
            return fallback;
        return std::strtoull(v, nullptr, 10);
    }
}

GSStreamRecorder::GSStreamRecorder(std::unique_ptr<GSRasterBackend> inner, Options options)
    : m_inner(std::move(inner)), m_options(std::move(options))
{
}

GSStreamRecorder::~GSStreamRecorder()
{
    std::lock_guard<std::mutex> lock(m_lock);
    if (m_active)
        finish();
}

bool GSStreamRecorder::recording() const
{
    std::lock_guard<std::mutex> lock(m_lock);
    return m_active;
}

void GSStreamRecorder::put(const void *data, size_t size) const
{
    if (size != 0u && std::fwrite(data, 1, size, m_file) != size)
        std::cerr << "[gs:record] write failed" << std::endl;
    m_bytes += size;
}

void GSStreamRecorder::begin()
{
    m_file = openStream(m_options.path, true);
    if (!m_file)
    {
        std::cerr << "[gs:record] cannot open " << m_options.path << std::endl;
        m_done = true;
        return;
    }
    std::setvbuf(m_file, nullptr, _IOFBF, 8u << 20);
    // Everything queued reaches local memory first, so the snapshot holds the whole picture.
    m_inner->Flush();
    m_inner->Sync(GSSyncReason::DebugReadback);
    std::vector<uint8_t> vram;
    m_inner->SnapshotVram(vram);

    put(kMagic, sizeof(kMagic));
    putValue(kVersion);
    putValue(kLayoutCount);
    put(kLayout, sizeof(kLayout));
    putValue(static_cast<uint32_t>(vram.size()));
    put(vram.data(), vram.size());
    m_active = true;
    std::cerr << "[gs:record] started at latch " << m_latches << " -> " << m_options.path << std::endl;
}

void GSStreamRecorder::finish()
{
    putValue(Op::End);
    closeStream(m_file, m_options.path);
    m_file = nullptr;
    m_active = false;
    m_done = true;
    std::cerr << "[gs:record] finished: " << m_recorded << " latches, " << (m_bytes >> 20) << " MiB before compression" << std::endl;
}

// Each call is written under m_lock and then forwarded without it: a backend call may wait for another thread
// that is itself about to record a call.
#define GS_RECORD(...)                       \
    do                                       \
    {                                        \
        std::lock_guard<std::mutex> l(m_lock); \
        if (m_active)                        \
        {                                    \
            __VA_ARGS__;                     \
        }                                    \
    } while (0)

void GSStreamRecorder::Initialize(uint8_t *vram, uint32_t vramSize)
{
    m_inner->Initialize(vram, vramSize);
}

void GSStreamRecorder::Reset()
{
    GS_RECORD(putValue(Op::Reset));
    m_inner->Reset();
}

void GSStreamRecorder::Submit(const GSPrimitiveBatch &batch)
{
    GS_RECORD(putValue(Op::Submit); putValue(batch));
    m_inner->Submit(batch);
}

void GSStreamRecorder::SubmitTriangles(const GSDrawState &state, const GSVertex *vertices, uint32_t count)
{
    GS_RECORD(putValue(Op::SubmitTriangles); putValue(state); putValue(count); put(vertices, sizeof(GSVertex) * 3u * count));
    m_inner->SubmitTriangles(state, vertices, count);
}

void GSStreamRecorder::LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    GS_RECORD(putValue(Op::LoadClut); putValue(tex0); putValue(texclut));
    m_inner->LoadClut(tex0, texclut);
}

void GSStreamRecorder::BeginTransfer(const GSTransferCommand &command)
{
    GS_RECORD(putValue(Op::BeginTransfer); putValue(command));
    m_inner->BeginTransfer(command);
}

void GSStreamRecorder::UploadImage(const uint8_t *data, uint32_t sizeBytes)
{
    GS_RECORD(putValue(Op::UploadImage); putValue(sizeBytes); put(data, sizeBytes));
    m_inner->UploadImage(data, sizeBytes);
}

void GSStreamRecorder::Flush()
{
    GS_RECORD(putValue(Op::Flush));
    m_inner->Flush();
}

void GSStreamRecorder::TextureFlush()
{
    GS_RECORD(putValue(Op::TextureFlush));
    m_inner->TextureFlush();
}

void GSStreamRecorder::Sync(GSSyncReason reason)
{
    GS_RECORD(putValue(Op::Sync); putValue(reason));
    m_inner->Sync(reason);
}

void GSStreamRecorder::LatchPoint(const GSPresentationRequest &request)
{
    {
        std::lock_guard<std::mutex> lock(m_lock);
        if (m_active && m_recorded >= m_options.latches)
            finish();
        if (m_options.onKey)
        {
            const bool down = ps2x::host::keyDown(ps2x::host::Key::F9);
            if (down && !m_keyWasDown && !m_active)
            {
                if (m_basePath.empty())
                    m_basePath = m_options.path;
                // clip.zst -> clip-1.zst: the number goes before the first '.' of the file name.
                const size_t slash = m_basePath.find_last_of('/');
                const size_t dot = m_basePath.find('.', slash == std::string::npos ? 0u : slash + 1u);
                const std::string n = "-" + std::to_string(++m_clips);
                m_options.path = dot == std::string::npos ? m_basePath + n : m_basePath.substr(0, dot) + n + m_basePath.substr(dot);
                m_keyArmed = true;
                m_done = false;
                m_recorded = 0u;
                m_bytes = 0u;
                std::cerr << "[gs:record] F9: recording " << m_options.latches << " latches -> " << m_options.path << std::endl;
            }
            m_keyWasDown = down;
        }
        if (!m_active && !m_done && (m_options.onKey ? m_keyArmed : m_latches >= m_options.startLatch))
        {
            // Start only between transfers: a transfer under way has state the snapshot does not hold.
            const GSTransferSnapshot t = m_inner->GetTransferSnapshot();
            if (t.totalPixels == 0u || t.copiedPixels >= t.totalPixels)
            {
                begin();
                m_keyArmed = false;
            }
        }
        ++m_latches;
        if (m_active)
        {
            putValue(Op::LatchPoint);
            putValue(request);
            ++m_recorded;
            std::fflush(m_file);
        }
    }
    m_inner->LatchPoint(request);
}

PresentationFrame GSStreamRecorder::Present(const GSPresentationRequest &request)
{
    GS_RECORD(putValue(Op::Present); putValue(request));
    return m_inner->Present(request);
}

bool GSStreamRecorder::ClearFramebuffer(const GSContext &context, uint32_t rgba)
{
    GS_RECORD(putValue(Op::ClearFramebuffer); putValue(context); putValue(rgba));
    return m_inner->ClearFramebuffer(context, rgba);
}

uint32_t GSStreamRecorder::ConsumeLocalToHostBytes(uint8_t *dst, uint32_t maxBytes)
{
    const uint32_t n = m_inner->ConsumeLocalToHostBytes(dst, maxBytes);
    GS_RECORD(putValue(Op::ConsumeLocalToHost); putValue(maxBytes); putValue(n); putValue(fnv1a(dst, n)));
    return n;
}

uint32_t GSStreamRecorder::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    const uint32_t value = m_inner->ReadVram(psm, base, bw, x, y);
    const uint32_t args[6] = {psm, base, bw, x, y, value};
    GS_RECORD(putValue(Op::ReadVram); put(args, sizeof(args)));
    return value;
}

void GSStreamRecorder::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t value)
{
    const uint32_t args[6] = {psm, base, bw, x, y, value};
    GS_RECORD(putValue(Op::WriteVram); put(args, sizeof(args)));
    m_inner->WriteVram(psm, base, bw, x, y, value);
}

void GSStreamRecorder::SnapshotVram(std::vector<uint8_t> &out) const
{
    GS_RECORD(putValue(Op::SnapshotVram));
    m_inner->SnapshotVram(out);
}

GSTransferSnapshot GSStreamRecorder::GetTransferSnapshot() const
{
    return m_inner->GetTransferSnapshot();
}

#undef GS_RECORD

namespace
{
    class Reader
    {
    public:
        explicit Reader(FILE *f) : m_file(f) {}
        bool read(void *dst, size_t size)
        {
            if (size == 0u)
                return true;
            return std::fread(dst, 1, size, m_file) == size;
        }
        template <typename T>
        bool get(T &value) { return read(&value, sizeof(T)); }

    private:
        FILE *m_file;
    };
}

GSStreamReplayStats replayGsStream(const std::string &path,
                                   GSRasterBackend &backend,
                                   std::vector<uint8_t> &vram,
                                   const std::function<bool(uint64_t, const GSPresentationRequest &, const PresentationFrame &)> &onPresent)
{
    GSStreamReplayStats stats{};
    FILE *f = openStream(path, false);
    if (!f)
    {
        stats.error = "cannot open " + path;
        return stats;
    }
    std::setvbuf(f, nullptr, _IOFBF, 8u << 20);
    Reader in(f);
    char magic[8]{};
    uint32_t version = 0u, count = 0u;
    if (!in.read(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(magic)) != 0 || !in.get(version) || version != kVersion ||
        !in.get(count) || count != kLayoutCount)
    {
        closeStream(f, path);
        stats.error = "not a GS stream of this version";
        return stats;
    }
    uint32_t layout[kLayoutCount]{};
    if (!in.read(layout, sizeof(layout)) || std::memcmp(layout, kLayout, sizeof(layout)) != 0)
    {
        closeStream(f, path);
        stats.error = "recorded with different GS struct layouts";
        return stats;
    }
    uint32_t vramSize = 0u;
    if (!in.get(vramSize) || vramSize > (64u << 20))
    {
        closeStream(f, path);
        stats.error = "bad local memory size";
        return stats;
    }
    vram.assign(vramSize, 0u);
    if (!in.read(vram.data(), vramSize))
    {
        closeStream(f, path);
        stats.error = "file ends inside local memory";
        return stats;
    }
    backend.Initialize(vram.data(), vramSize);

    GSPrimitiveBatch batch{};
    GSDrawState state{};
    GSPresentationRequest request{};
    std::vector<GSVertex> vertices;
    std::vector<uint8_t> bytes;
    bool stop = false;
    while (!stop)
    {
        Op op{};
        if (!in.get(op))
        {
            stats.truncated = true; // no End: the recording process did not exit cleanly
            break;
        }
        ++stats.calls;
        bool ok = true;
        switch (op)
        {
        case Op::Submit:
            if ((ok = in.get(batch)))
                backend.Submit(batch);
            break;
        case Op::SubmitTriangles:
        {
            uint32_t n = 0u;
            if ((ok = in.get(state) && in.get(n) && n <= (1u << 20)))
            {
                vertices.resize(static_cast<size_t>(n) * 3u);
                if ((ok = in.read(vertices.data(), vertices.size() * sizeof(GSVertex))))
                    backend.SubmitTriangles(state, vertices.data(), n);
            }
            break;
        }
        case Op::LoadClut:
        {
            GSTex0Reg tex0{};
            GSTexClutReg clut{};
            if ((ok = in.get(tex0) && in.get(clut)))
                backend.LoadClut(tex0, clut);
            break;
        }
        case Op::BeginTransfer:
        {
            GSTransferCommand c{};
            if ((ok = in.get(c)))
                backend.BeginTransfer(c);
            break;
        }
        case Op::UploadImage:
        {
            uint32_t n = 0u;
            if ((ok = in.get(n) && n <= (64u << 20)))
            {
                bytes.resize(n);
                if ((ok = in.read(bytes.data(), n)))
                    backend.UploadImage(bytes.data(), n);
            }
            break;
        }
        case Op::Flush:
            backend.Flush();
            break;
        case Op::TextureFlush:
            backend.TextureFlush();
            break;
        case Op::Sync:
        {
            GSSyncReason r{};
            if ((ok = in.get(r)))
                backend.Sync(r);
            break;
        }
        case Op::LatchPoint:
            if ((ok = in.get(request)))
            {
                ++stats.latches;
                backend.LatchPoint(request);
            }
            break;
        case Op::Present:
            if ((ok = in.get(request)))
            {
                const PresentationFrame frame = backend.Present(request);
                if (onPresent && !onPresent(stats.presents, request, frame))
                    stop = true;
                ++stats.presents;
            }
            break;
        case Op::ClearFramebuffer:
        {
            GSContext ctx{};
            uint32_t rgba = 0u;
            if ((ok = in.get(ctx) && in.get(rgba)))
                backend.ClearFramebuffer(ctx, rgba);
            break;
        }
        case Op::ConsumeLocalToHost:
        {
            uint32_t maxBytes = 0u, n = 0u, hash = 0u;
            if ((ok = in.get(maxBytes) && in.get(n) && in.get(hash) && maxBytes <= (64u << 20)))
            {
                bytes.resize(maxBytes);
                const uint32_t got = backend.ConsumeLocalToHostBytes(bytes.data(), maxBytes);
                if (got != n || fnv1a(bytes.data(), got) != hash)
                    ++stats.readMismatches;
            }
            break;
        }
        case Op::ReadVram:
        {
            uint32_t a[6]{};
            if ((ok = in.read(a, sizeof(a))) && backend.ReadVram(a[0], a[1], a[2], a[3], a[4]) != a[5])
                ++stats.readMismatches;
            break;
        }
        case Op::WriteVram:
        {
            uint32_t a[6]{};
            if ((ok = in.read(a, sizeof(a))))
                backend.WriteVram(a[0], a[1], a[2], a[3], a[4], a[5]);
            break;
        }
        case Op::Reset:
            backend.Reset();
            break;
        case Op::SnapshotVram:
        {
            std::vector<uint8_t> scratch;
            backend.SnapshotVram(scratch);
            break;
        }
        case Op::End:
            --stats.calls;
            stop = true;
            break;
        default:
            stats.error = "unknown record " + std::to_string(static_cast<int>(op));
            stop = true;
            break;
        }
        if (!ok)
        {
            stats.truncated = true;
            break;
        }
    }
    closeStream(f, path);
    return stats;
}

std::unique_ptr<GSRasterBackend> wrapWithGsStreamRecorderFromEnv(std::unique_ptr<GSRasterBackend> backend)
{
    const char *path = std::getenv("PS2X_GS_RECORD");
    if (!path || !*path || !backend)
        return backend;
    GSStreamRecorder::Options options;
    options.path = path;
    const char *start = std::getenv("PS2X_GS_RECORD_START");
    options.onKey = start && std::strcmp(start, "key") == 0;
    options.startLatch = options.onKey ? 0u : envU64("PS2X_GS_RECORD_START", 0u);
    options.latches = envU64("PS2X_GS_RECORD_FRAMES", 600u);
    if (options.onKey)
        std::cerr << "[gs:record] F9 records " << options.latches << " latches into " << path << " (numbered)" << std::endl;
    else
        std::cerr << "[gs:record] will record " << options.latches << " latches after " << options.startLatch << " to " << path << std::endl;
    return std::make_unique<GSStreamRecorder>(std::move(backend), std::move(options));
}
