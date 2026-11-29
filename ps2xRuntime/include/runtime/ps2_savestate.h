#pragma once

// Save states: the whole machine written to a file and read back later, in the same build of the game.
//
// A state is taken and restored on the EE executor between two guest functions, where every thread's state is in its
// record (threads have no host stacks). A save waits until no interrupt handler or callback is running, so nothing is
// half done on the guest side. A load can happen at any such point: it replaces every thread and drops the host-side
// work of the machine it replaces (DMA queues, a movie, a memory card command). Work that cannot be written down
// (a pending DMA transfer, a movie, a memory card command, a wait that resumes through host code) makes the request
// a save wait for a later point; it is given up after a few seconds with the reason.
//
// A state holds EE RAM, scratchpad, the EE kernel (threads, semaphores, event flags, alarms, handlers, timers), the
// CPU, VU0/VU1, DMA/VIF/GS registers, GS local memory and drawing state, IOP memory, and whatever the game's native
// overrides add through registerSection() (sound voices, open files). Things fixed at boot (loaded modules, RPC
// bindings, SIF handlers) are not written: a state is loaded into a game that has already booted.
//
// Hosts call requestSave()/requestLoad() from any thread; the scheduler calls serviceAtIdle(). PS2X_STATE_DIR names
// the folder for slot files (default: "states" beside the disc folder or image); PS2X_STATE_LOAD=<file> loads a state at the first idle point after
// PS2X_STATE_LOAD_DELAY seconds (default 0) and PS2X_STATE_SAVE=<file> saves one PS2X_STATE_SAVE_DELAY seconds in,
// for scripted tests.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

class PS2Runtime;

namespace ps2x::savestate
{
    class Writer
    {
    public:
        void bytes(const void *data, size_t size)
        {
            const auto *p = static_cast<const uint8_t *>(data);
            m_data.insert(m_data.end(), p, p + size);
        }
        template <typename T>
        void pod(const T &value)
        {
            static_assert(std::is_trivially_copyable_v<T>, "pod() needs a trivially copyable type");
            bytes(&value, sizeof(T));
        }
        void u32(uint32_t v) { pod(v); }
        void u64(uint64_t v) { pod(v); }
        void str(const std::string &s)
        {
            u32(static_cast<uint32_t>(s.size()));
            bytes(s.data(), s.size());
        }
        void blob(const std::vector<uint8_t> &v)
        {
            u64(v.size());
            bytes(v.data(), v.size());
        }
        template <typename T>
        void podVector(const std::vector<T> &v)
        {
            static_assert(std::is_trivially_copyable_v<T>, "podVector() needs a trivially copyable type");
            u64(v.size());
            bytes(v.data(), v.size() * sizeof(T));
        }
        [[nodiscard]] std::vector<uint8_t> &data() { return m_data; }

    private:
        std::vector<uint8_t> m_data;
    };

    // Reads what a Writer wrote. A read past the end sets failed() and returns zeros, so loaders check once at the end.
    class Reader
    {
    public:
        Reader(const uint8_t *data, size_t size) : m_p(data), m_end(data + size) {}
        bool bytes(void *out, size_t size)
        {
            if (m_failed || static_cast<size_t>(m_end - m_p) < size)
            {
                m_failed = true;
                std::memset(out, 0, size);
                return false;
            }
            std::memcpy(out, m_p, size);
            m_p += size;
            return true;
        }
        template <typename T>
        T pod()
        {
            static_assert(std::is_trivially_copyable_v<T>, "pod() needs a trivially copyable type");
            T value;
            bytes(&value, sizeof(T));
            return value;
        }
        template <typename T>
        void pod(T &value)
        {
            static_assert(std::is_trivially_copyable_v<T>, "pod() needs a trivially copyable type");
            bytes(&value, sizeof(T));
        }
        uint32_t u32() { return pod<uint32_t>(); }
        uint64_t u64() { return pod<uint64_t>(); }
        std::string str()
        {
            const uint32_t n = u32();
            if (n > remaining())
            {
                m_failed = true;
                return {};
            }
            std::string s(reinterpret_cast<const char *>(m_p), n);
            m_p += n;
            return s;
        }
        std::vector<uint8_t> blob()
        {
            const uint64_t n = u64();
            if (n > remaining())
            {
                m_failed = true;
                return {};
            }
            std::vector<uint8_t> v(m_p, m_p + n);
            m_p += n;
            return v;
        }
        template <typename T>
        std::vector<T> podVector()
        {
            static_assert(std::is_trivially_copyable_v<T>, "podVector() needs a trivially copyable type");
            const uint64_t n = u64();
            if (n > remaining() / sizeof(T))
            {
                m_failed = true;
                return {};
            }
            std::vector<T> v(static_cast<size_t>(n));
            bytes(v.data(), v.size() * sizeof(T));
            return v;
        }
        [[nodiscard]] size_t remaining() const { return static_cast<size_t>(m_end - m_p); }
        [[nodiscard]] bool failed() const { return m_failed; }
        void fail() { m_failed = true; }

    private:
        const uint8_t *m_p;
        const uint8_t *m_end;
        bool m_failed = false;
    };

    // State kept outside the runtime (a game's native overrides). busy() returns why a state cannot be taken right
    // now, or an empty string. load() returns false when the data does not fit (the load is then abandoned, and the
    // machine may be left part restored: it is reported as an error).
    struct Section
    {
        std::string name;
        std::function<std::string()> busy;
        std::function<void(Writer &)> save;
        std::function<bool(Reader &)> load;
    };
    void registerSection(Section section);

    // From any thread. The path is used as given; slotPath() builds one for a numbered slot.
    void requestSave(const std::string &path);
    void requestLoad(const std::string &path);
    // A save or load is still waiting to be carried out.
    bool pending();
    [[nodiscard]] std::string slotPath(int slot);

    // The last finished (or given up) request: a message for the window title or the console, and a counter that
    // changes with every message.
    [[nodiscard]] uint64_t messageSerial();
    [[nodiscard]] std::string message();

    // EE executor, between two guest functions. Cheap when nothing is requested. True when a state was loaded (the
    // scheduler then starts its loop again with the restored threads).
    bool serviceAtIdle(PS2Runtime &runtime);
}
