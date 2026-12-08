#pragma once
// Positioned reads from host files through a small cache of open handles.
//
// Disc reads used to open, seek, read and close the file for every request. That is cheap on a native file
// system, but in the web build every file operation goes through the browser's Origin Private File System as a
// proxied call, and the reads cost the game thread about a third of its time during movies.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <string>

namespace ps2x::hostfile
{
    // Reads up to byteCount bytes at offset into dst. Returns the number of bytes read, or -1 if the file cannot
    // be opened.
    inline long long readAt(const std::filesystem::path &path, uint64_t offset, void *dst, size_t byteCount)
    {
        struct Slot
        {
            std::string path;
            std::FILE *file = nullptr;
            uint64_t lastUse = 0;
        };
#ifdef __EMSCRIPTEN__
        // Emscripten's OPFS backend opens a read-only file as a Blob, and then every read is an asynchronous
        // blob.slice().arrayBuffer() round trip through the browser. A read-write open gets a synchronous access
        // handle instead, which reads directly. Nothing is written.
        static constexpr const char *kMode = "r+b";
#else
        static constexpr const char *kMode = "rb";
#endif
        static std::mutex mutex;
        static Slot slots[6];
        static uint64_t clock = 0;

        std::lock_guard<std::mutex> lock(mutex);
        const std::string key = path.string();
        Slot *slot = nullptr;
        for (Slot &s : slots)
            if (s.file && s.path == key)
                slot = &s;
        if (!slot)
        {
            slot = &slots[0];
            for (Slot &s : slots)
                if (!s.file || s.lastUse < slot->lastUse)
                    slot = &s;
            if (slot->file)
                std::fclose(slot->file);
#ifdef _WIN32
            slot->file = ::_wfopen(path.c_str(), L"rb");
#else
            slot->file = std::fopen(key.c_str(), kMode);
#endif
            slot->path = slot->file ? key : std::string();
            if (!slot->file)
                return -1;
            // Large reads go straight through; the buffer serves the many small sequential ones.
            std::setvbuf(slot->file, nullptr, _IOFBF, 256 * 1024);
        }
        slot->lastUse = ++clock;
#ifdef _WIN32
        if (_fseeki64(slot->file, static_cast<long long>(offset), SEEK_SET) != 0)
#else
        if (fseeko(slot->file, static_cast<off_t>(offset), SEEK_SET) != 0)
#endif
            return 0;
        return static_cast<long long>(std::fread(dst, 1, byteCount, slot->file));
    }
}
