#include "runtime/ps2_settings.h"

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <system_error>

#include <cstdio>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <process.h>
#else
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <climits>
#endif
#endif

namespace ps2x::settings
{
    namespace
    {
        std::string trim(const std::string &s)
        {
            const auto b = s.find_first_not_of(" \t\r\n");
            if (b == std::string::npos)
                return {};
            const auto e = s.find_last_not_of(" \t\r\n");
            return s.substr(b, e - b + 1);
        }

        std::filesystem::path envPath(const char *name)
        {
            const char *v = std::getenv(name);
            return v && *v ? std::filesystem::path(v) : std::filesystem::path();
        }

#if defined(_WIN32)
        std::filesystem::path knownWindowsDir(const wchar_t *var)
        {
            wchar_t buf[MAX_PATH * 2];
            const DWORD n = GetEnvironmentVariableW(var, buf, static_cast<DWORD>(std::size(buf)));
            if (n == 0 || n >= std::size(buf))
                return {};
            return std::filesystem::path(buf);
        }
#endif

        std::filesystem::path homeDir()
        {
#if defined(_WIN32)
            return knownWindowsDir(L"USERPROFILE");
#else
            return envPath("HOME");
#endif
        }
    }

    std::filesystem::path executableDir()
    {
        std::error_code ec;
#if defined(_WIN32)
        wchar_t buf[MAX_PATH * 4];
        const DWORD n = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(std::size(buf)));
        if (n > 0 && n < std::size(buf))
            return std::filesystem::path(buf).parent_path();
#elif defined(__APPLE__)
        char buf[PATH_MAX * 2];
        uint32_t size = sizeof(buf);
        if (_NSGetExecutablePath(buf, &size) == 0)
            return std::filesystem::weakly_canonical(std::filesystem::path(buf), ec).parent_path();
#else
        const auto self = std::filesystem::read_symlink("/proc/self/exe", ec);
        if (!ec)
            return self.parent_path();
#endif
        return std::filesystem::current_path(ec);
    }

    bool portable()
    {
        static const bool s_portable = []
        {
            std::error_code ec;
            return std::filesystem::exists(executableDir() / "portable.txt", ec);
        }();
        return s_portable;
    }

    std::filesystem::path configDir()
    {
        if (auto p = envPath("PS2X_CONFIG_DIR"); !p.empty())
            return p;
        if (portable())
            return executableDir();
#if defined(_WIN32)
        if (auto p = knownWindowsDir(L"APPDATA"); !p.empty())
            return p / kAppName;
#elif defined(__APPLE__)
        if (auto h = homeDir(); !h.empty())
            return h / "Library" / "Application Support" / kAppName;
#else
        if (auto p = envPath("XDG_CONFIG_HOME"); !p.empty() && p.is_absolute())
            return p / kAppName;
        if (auto h = homeDir(); !h.empty())
            return h / ".config" / kAppName;
#endif
        return executableDir();
    }

    std::filesystem::path dataDir()
    {
        if (auto p = envPath("PS2X_DATA_DIR"); !p.empty())
            return p;
        if (portable() || !envPath("PS2X_CONFIG_DIR").empty())
            return configDir();
#if defined(_WIN32)
        if (auto p = knownWindowsDir(L"LOCALAPPDATA"); !p.empty())
            return p / kAppName;
#elif defined(__APPLE__)
        return configDir();
#else
        if (auto p = envPath("XDG_DATA_HOME"); !p.empty() && p.is_absolute())
            return p / kAppName;
        if (auto h = homeDir(); !h.empty())
            return h / ".local" / "share" / kAppName;
#endif
        return configDir();
    }

    std::filesystem::path settingsPath() { return configDir() / "settings.ini"; }

    std::string Settings::get(const std::string &key, const std::string &fallback) const
    {
        const auto it = m_values.find(key);
        return it == m_values.end() ? fallback : it->second;
    }

    int Settings::getInt(const std::string &key, int fallback) const
    {
        const auto it = m_values.find(key);
        if (it == m_values.end() || it->second.empty())
            return fallback;
        char *end = nullptr;
        const long v = std::strtol(it->second.c_str(), &end, 10);
        return end && *end == '\0' ? static_cast<int>(v) : fallback;
    }

    float Settings::getFloat(const std::string &key, float fallback) const
    {
        const auto it = m_values.find(key);
        if (it == m_values.end() || it->second.empty())
            return fallback;
        std::istringstream in(it->second);
        in.imbue(std::locale::classic());
        float v = fallback;
        return (in >> v) ? v : fallback;
    }

    bool Settings::getBool(const std::string &key, bool fallback) const
    {
        const auto it = m_values.find(key);
        if (it == m_values.end())
            return fallback;
        std::string v = it->second;
        std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (v == "1" || v == "true" || v == "yes" || v == "on")
            return true;
        if (v == "0" || v == "false" || v == "no" || v == "off")
            return false;
        return fallback;
    }

    bool Settings::has(const std::string &key) const { return m_values.count(key) != 0; }
    void Settings::set(const std::string &key, const std::string &value) { m_values[key] = value; }
    void Settings::setInt(const std::string &key, int value) { m_values[key] = std::to_string(value); }
    void Settings::setBool(const std::string &key, bool value) { m_values[key] = value ? "1" : "0"; }
    void Settings::erase(const std::string &key) { m_values.erase(key); }

    void Settings::setFloat(const std::string &key, float value)
    {
        std::ostringstream out;
        out.imbue(std::locale::classic());
        out << value;
        m_values[key] = out.str();
    }

    void Settings::eraseSection(const std::string &section)
    {
        const std::string prefix = section + ".";
        for (auto it = m_values.lower_bound(prefix); it != m_values.end() && it->first.compare(0, prefix.size(), prefix) == 0;)
            it = m_values.erase(it);
    }

    bool Settings::load(const std::filesystem::path &path)
    {
        std::ifstream in(path, std::ios::binary);
        if (!in)
            return false;
        std::string section;
        for (std::string line; std::getline(in, line);)
        {
            line = trim(line);
            if (line.empty() || line[0] == '#' || line[0] == ';')
                continue;
            if (line.front() == '[' && line.back() == ']')
            {
                section = trim(line.substr(1, line.size() - 2));
                continue;
            }
            const auto eq = line.find('=');
            if (eq == std::string::npos)
                continue;
            const std::string name = trim(line.substr(0, eq));
            if (name.empty())
                continue;
            m_values[section.empty() ? name : section + "." + name] = trim(line.substr(eq + 1));
        }
        return true;
    }

    bool Settings::save(const std::filesystem::path &path) const
    {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
        std::filesystem::path tmp = path;
        tmp += ".tmp";
        {
            std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
            if (!out)
                return false;
            out << "# Spectral Force Chronicle recompiled: settings. Written by the launcher and the in-game options (F10).\n";
            std::string current;
            bool first = true;
            for (const auto &[key, value] : m_values)
            {
                const auto dot = key.find('.');
                const std::string section = dot == std::string::npos ? std::string() : key.substr(0, dot);
                const std::string name = dot == std::string::npos ? key : key.substr(dot + 1);
                if (first || section != current)
                {
                    out << (first ? "" : "\n") << "[" << section << "]\n";
                    current = section;
                    first = false;
                }
                out << name << " = " << value << "\n";
            }
            if (!out)
                return false;
        }
        std::filesystem::rename(tmp, path, ec);
        if (ec)
        {
            // Windows cannot rename over an open file; fall back to copy.
            std::filesystem::copy_file(tmp, path, std::filesystem::copy_options::overwrite_existing, ec);
            std::filesystem::remove(tmp);
        }
        return !ec;
    }

    Settings &global()
    {
        static Settings s_settings = []
        {
            Settings s;
            s.load(settingsPath());
            return s;
        }();
        return s_settings;
    }

    bool saveGlobal() { return global().save(settingsPath()); }

    void setEnv(const char *name, const std::string &value)
    {
#if defined(_WIN32)
        _putenv_s(name, value.c_str());
#else
        ::setenv(name, value.c_str(), 1);
#endif
    }

    std::filesystem::path pathFromUtf8(const std::string &text)
    {
        return std::filesystem::path(std::u8string(text.begin(), text.end()));
    }

    std::string pathToUtf8(const std::filesystem::path &path)
    {
        const std::u8string u = path.u8string();
        return std::string(u.begin(), u.end());
    }

    namespace
    {
        std::vector<std::string> g_launchArgs;  // argv as main() got it
        std::vector<std::string> g_setFromFile; // variables applyToEnvironment() set
    }

    void rememberLaunch(int argc, char *argv[])
    {
        g_launchArgs.assign(argv, argv + argc);
    }

    bool canRestart()
    {
        return !g_launchArgs.empty();
    }

    void restartProcess()
    {
        if (g_launchArgs.empty())
            return;
        saveGlobal();
#if defined(__EMSCRIPTEN__)
        // No exec in a browser: the page reloads and starts the game again (tools/web/index.html reads the flag).
        std::fprintf(stderr, "[options] restarting: reloading the page\n");
        MAIN_THREAD_EM_ASM({
            try { sessionStorage.setItem("ps2x-autostart", "1"); } catch (e) {}
            location.reload();
        });
        return;
#endif
        for (const std::string &name : g_setFromFile)
        {
#if defined(_WIN32)
            _putenv_s(name.c_str(), "");
#else
            ::unsetenv(name.c_str());
#endif
        }
        std::fprintf(stderr, "[options] restarting with the saved settings\n");
        std::fflush(stdout);
        std::fflush(stderr);
#if defined(_WIN32)
        wchar_t exe[MAX_PATH * 4];
        const DWORD n = GetModuleFileNameW(nullptr, exe, static_cast<DWORD>(std::size(exe)));
        if (n == 0 || n >= std::size(exe))
            return;
        // A new process with the same command line (arguments quoted), then this one ends.
        std::wstring cmd = L"\"" + std::wstring(exe) + L"\"";
        for (size_t i = 1; i < g_launchArgs.size(); ++i)
        {
            const std::wstring a = pathFromUtf8(g_launchArgs[i]).wstring();
            cmd += L" \"" + a + L"\"";
        }
        STARTUPINFOW si{};
        si.cb = sizeof(si);
        PROCESS_INFORMATION pi{};
        if (!CreateProcessW(exe, cmd.data(), nullptr, nullptr, FALSE, 0, nullptr, nullptr, &si, &pi))
            return;
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        std::_Exit(0);
#else
        std::vector<char *> args;
        for (std::string &a : g_launchArgs)
            args.push_back(a.data());
        args.push_back(nullptr);
        // The window, audio and GL device files must not stay open in the new program.
        for (int fd = 3; fd < 1024; ++fd)
            ::close(fd);
#if defined(__APPLE__)
        char exe[PATH_MAX * 2];
        uint32_t size = sizeof(exe);
        if (_NSGetExecutablePath(exe, &size) == 0)
            ::execv(exe, args.data());
#else
        ::execv("/proc/self/exe", args.data());
#endif
        std::fprintf(stderr, "[options] restart failed\n");
        std::_Exit(1); // the files are closed: this process cannot go on
#endif
    }

    const std::vector<Switch> &switches()
    {
        static const std::vector<Switch> list = []
        {
            const std::vector<Switch> all = {
                // ---- Speed
                {"PS2X_GPU_SKIN", "Speed", "Skinned characters on the drawing thread",
                 "The VU1 thread hands each skinned character (the game's skinPersp program) to the drawing thread\n"
                 "instead of computing its vertices itself. Needed by the shader below; needs triangle runs.\n"
                 "Native, crowded battle with the camera turning: 57 -> 60 fps.",
                 true, -1, "PS2X_GS_RUNS", 0, false},
                {"PS2X_GPU_SKIN_SHADER", "Speed", "Skinned characters in a GPU shader",
                 "The GPU computes skinned characters' vertices (GPU renderer only).\n"
                 "Web, a crowded battle: 56 -> 59 fps, slow seconds 16% -> 5%. Native: about the same.",
                 false, 1, "PS2X_GPU_SKIN", 0, false},
                {"PS2X_VU1_THREAD", "Speed", "3D geometry on its own thread (VU1)",
                 "Runs the PS2's vector unit 1 programs beside the game instead of on the game thread.", true, -1,
                 nullptr, 0, false},
                {"PS2X_GS_THREAD", "Speed", "Drawing on its own thread",
                 "The GPU renderer records and draws on its own thread. Off also turns off the VU1 thread.", true, -1,
                 nullptr, 1, false},
                {"PS2X_VBLANK_LATCH", "Speed", "Pictures handed over at the vertical blank",
                 "The VU1 thread marks each finished picture at the blank; the window shows the latest one.\n"
                 "Off: the window takes each picture itself, as before (web battle: 48 instead of 56 pictures/s).",
                 true, -1, "PS2X_VU1_THREAD", 0, false},
                {"PS2X_WEB_DIRECT", "Speed", "Draw straight into the page",
                 "The drawing thread owns the page's canvas instead of posting each picture to it as a bitmap.\n"
                 "Same speed; posting bitmaps grew the browser's GPU process by ~8 KB a frame (160 -> 290 MB\n"
                 "in 3.5 minutes) until a long session crashed it. Off: bitmaps (the fallback without support).",
                 false, 1, nullptr, 2, false},
                // ---- Picture
                {"PS2X_GS_HIGHCOLOR", "Picture", "Smooth colour in 16-bit pictures",
                 "Keeps 8 bits per channel where the PS2 cut to 5 and skips the dither that hid it (no moving\n"
                 "contour lines on lit characters). Off: exact 5-bit output, as on the PS2.",
                 true, -1, nullptr, 0, false},
                {"PS2X_GS_DITHER", "Picture", "Dither",
                 "The PS2's 4x4 dither on 16-bit pictures (opaque draws). Off: no dither.", true, -1, nullptr, 0,
                 false},
                {"PS2X_GS_ACCURATE", "Picture", "Accurate blending",
                 "Blends in the shader exactly as the PS2 does. Off: the GPU's fixed blending, approximate.", true, -1,
                 nullptr, 0, false},
                {"PS2X_GS_MIPMAP", "Picture", "Mipmaps", "Smaller copies of textures for distant surfaces, as the game asks.",
                 true, -1, nullptr, 0, false},
                {"PS2X_GS_HWFILTER", "Picture", "Texture filtering by the GPU",
                 "Bilinear filtering in the GPU's samplers where it gives the PS2's result. Off: in the shader.", true,
                 -1, nullptr, 0, false},
                // ---- Advanced
                {"PS2X_GS_RUNS", "Advanced (for testing)", "Batch triangles into runs",
                 "Hands the renderer runs of triangles instead of one call per triangle.", true, -1, nullptr, 0, false},
                {"PS2X_GS_PACKED", "Advanced (for testing)", "Packed vertex data to the drawing thread",
                 "The drawing thread decodes the game's packed vertex lists itself.", true, -1, nullptr, 0, false},
                {"PS2X_SCHED_FAST", "Advanced (for testing)", "Scheduler fast path",
                 "Skips the game threads' event processing when nothing is pending.", true, -1, nullptr, 0, false},
                {"PS2X_VIF_GATHER", "Advanced (for testing)", "Gather VIF1 DMA chains",
                 "Copies each VIF1 DMA chain into one buffer before processing it (experimental).", false, -1, nullptr, 0,
                 false},
                // ---- Diagnostics
                {"PS2X_PERF_LOG", "Diagnostics", "Speed log every second",
                 "Writes a [perf] line per second (pictures, speed, thread load) to the log.", false, -1, nullptr, 0,
                 true},
            };
            std::vector<Switch> out;
            for (const Switch &w : all)
            {
#if defined(__EMSCRIPTEN__)
                if (w.platform != 1)
                    out.push_back(w);
#else
                if (w.platform != 2)
                    out.push_back(w);
#endif
            }
            return out;
        }();
        return list;
    }

    bool switchDefault(const Switch &w)
    {
#if defined(__EMSCRIPTEN__)
        if (w.webDefault >= 0)
            return w.webDefault != 0;
#endif
        return w.builtin;
    }

    bool switchValue(const Settings &s, const Switch &w)
    {
        return s.getBool(std::string("switches.") + w.env, switchDefault(w));
    }

    bool switchRunning(const Switch &w)
    {
        const char *v = std::getenv(w.env);
        if (!v)
            return w.builtin;
        if (w.presence)
            return true;
        return *v != '\0' && *v != '0';
    }

    bool switchFromOutside(const Switch &w)
    {
        return std::getenv(w.env) &&
               std::find(g_setFromFile.begin(), g_setFromFile.end(), std::string(w.env)) == g_setFromFile.end();
    }

    void applyToEnvironment(const Settings &s)
    {
        auto put = [](const char *name, const std::string &value)
        {
            const char *cur = std::getenv(name);
            if ((!cur || !*cur) && !value.empty())
            {
                setEnv(name, value);
                g_setFromFile.emplace_back(name);
            }
        };
        put("PS2X_GS", s.get("display.renderer", "gpu"));
        put("PS2X_GS_SCALE", std::to_string(std::clamp(s.getInt("display.render_scale", 1), 1, 4)));
        put("PS2X_VSYNC", s.getBool("display.vsync", true) ? "1" : "0");
        {
            const std::string fog = s.get("display.fog_quality", "auto");
            put("PS2X_GS_LAYER_DITHER", fog == "high" ? "1" : fog == "low" ? "0" : "auto");
            put("PS2X_GS_FOG_LOWRES", fog == "low" ? "1" : "0");
        }
        // display.widescreen_shape: "16:9" (default) or "fit" (the screen's own shape, up to 21:9).
        put("PS2X_WIDESCREEN", !s.getBool("display.widescreen", false) ? "0"
                               : s.get("display.widescreen_shape", "16:9") == "fit" ? "fit" : "1");
        put("PS2X_LANG", s.get("game.language"));
        put("PS2X_LANG_DIR", s.get("paths.lang_dir"));
        put("PS2X_MC_DIR", s.get("paths.memcard_dir"));
        put("PS2X_STATE_DIR", s.get("paths.state_dir"));
        // An [env] section sets any PS2X_* variable by name (diagnostics such as "PS2X_PERF_LOG = 1"), for players who
        // start the game without a command line.
        for (const auto &[key, value] : s.values())
            if (key.rfind("env.PS2X_", 0) == 0)
                put(key.c_str() + 4, value);
        for (const Switch &w : switches())
        {
            const bool on = switchValue(s, w);
            if (on != w.builtin)
                put(w.env, on ? "1" : "0");
        }
    }

    std::vector<Language> availableLanguages(const std::filesystem::path &langDir)
    {
        std::vector<Language> out{{"ja", "Japanese (original)"}};
        std::error_code ec;
        if (langDir.empty() || !std::filesystem::is_directory(langDir, ec))
            return out;
        for (const auto &entry : std::filesystem::directory_iterator(langDir, ec))
        {
            const std::string code = entry.path().filename().string();
            if (code == "ja" || !entry.is_directory(ec) || !std::filesystem::is_directory(entry.path() / "build", ec))
                continue;
            Settings ini;
            ini.load(entry.path() / "language.ini");
            out.push_back({code, ini.get("name", code)});
        }
        std::sort(out.begin() + 1, out.end(), [](const Language &a, const Language &b) { return a.code < b.code; });
        return out;
    }
}
