#include "ps2_runtime.h"
#include "games_database.h"
#include "ps2_host_backend.h"
#include "runtime/ps2_settings.h"
#if defined(PS2X_ENABLE_DEBUG_UI) && !defined(PLATFORM_VITA)
#include "ps2_debug_panel.h"
#include "runtime/ps2_options_ui.h"
#include "runtime/ee_scheduler.h"
#endif

#ifdef _DEBUG
#include "ps2_log.h"
#endif

#include <iostream>
#if defined(_WIN32)
#include <io.h>
#endif
#include <string>
#include <filesystem>
#include <exception>
#include <algorithm>
#include <cstdlib>
#include <cstdio>

#if defined(__ANDROID__)
#include <android/log.h>
#include <unistd.h>
#include <thread>
#include <cstdio>
#include <cstring>
#endif

namespace
{
#if defined(__ANDROID__)
    int g_logcatPipeFds[2]{-1, -1};
    std::thread g_logcatThread;

    void stopLogcatRedirect()
    {
        std::fflush(stdout);
        std::fflush(stderr);
        close(STDOUT_FILENO);
        close(STDERR_FILENO);
        if (g_logcatPipeFds[1] >= 0)
        {
            close(g_logcatPipeFds[1]);
            g_logcatPipeFds[1] = -1;
        }
        if (g_logcatThread.joinable())
        {
            g_logcatThread.join();
        }
    }

    void redirectStdioToLogcat()
    {
        if (pipe(g_logcatPipeFds) != 0)
        {
            return;
        }

        setvbuf(stdout, nullptr, _IOLBF, 0);
        setvbuf(stderr, nullptr, _IONBF, 0);
        dup2(g_logcatPipeFds[1], STDOUT_FILENO);
        dup2(g_logcatPipeFds[1], STDERR_FILENO);

        g_logcatThread = std::thread([]()
                                     {
                                         FILE *reader = fdopen(g_logcatPipeFds[0], "r");
                                         if (!reader)
                                         {
                                             return;
                                         }
                                         char line[1024];
                                         while (fgets(line, sizeof(line), reader))
                                         {
                                             size_t len = std::strlen(line);
                                             if (len > 0 && line[len - 1] == '\n')
                                             {
                                                 line[len - 1] = '\0';
                                             }
                                             __android_log_write(ANDROID_LOG_INFO, "ps2x", line);
                                         }
                                         fclose(reader);
                                         g_logcatPipeFds[0] = -1;
                                     });
        if (std::atexit(stopLogcatRedirect) != 0)
        {
            close(STDOUT_FILENO);
            close(STDERR_FILENO);
            close(g_logcatPipeFds[1]);
            g_logcatPipeFds[1] = -1;
            if (g_logcatThread.joinable())
            {
                g_logcatThread.join();
            }
        }
    }
#endif

    void setupTerminateLogger() // to help on release build crashs
    {
        std::set_terminate([]()
                           {
                               std::cerr << "[terminate] unhandled exception" << std::endl;
                               const std::exception_ptr ep = std::current_exception();
                               if (ep)
                               {
                                   try
                                   {
                                       std::rethrow_exception(ep);
                                   }
                                   catch (const std::system_error &e)
                                   {
                                       std::cerr << "[terminate] std::system_error code=" << e.code().value()
                                                 << " category=" << e.code().category().name()
                                                 << " message=" << e.what() << std::endl;
                                   }
                                   catch (const std::exception &e)
                                   {
                                       std::cerr << "[terminate] std::exception: " << e.what() << std::endl;
                                   }
                                   catch (...)
                                   {
                                       std::cerr << "[terminate] non-std exception" << std::endl;
                                   }
                               }
                               std::abort(); });
    }

    std::string normalizeGameId(const std::string &folderName)
    {
        std::string result = folderName;

        size_t underscore = result.find('_');
        if (underscore != std::string::npos)
            result[underscore] = '-';

        size_t dot = result.find('.');
        if (dot != std::string::npos)
            result.erase(dot, 1);

        std::ranges::transform(result, result.begin(), [](unsigned char character)
                               { return static_cast<char>(std::toupper(character)); });

        return result;
    }

    std::filesystem::path getExecutablePath(int argc, char *argv[])
    {
        if (argc >= 2 && argv[1] && argv[1][0] != '\0')
        {
            std::cout << "Using argv boot path" << std::endl;
            return std::filesystem::path(argv[1]);
        }
#if !defined(PLATFORM_VITA) && !defined(__ANDROID__)
        // The game files the launcher set up (settings.ini: game.disc_dir, game.elf).
        {
            const auto &s = ps2x::settings::global();
            const std::string disc = s.get("game.disc_dir");
            if (!disc.empty())
            {
                std::cout << "Using the game files from " << ps2x::settings::settingsPath().string() << std::endl;
                return ps2x::settings::pathFromUtf8(disc) / s.get("game.elf", "SLPM_659.67");
            }
        }
#endif
#if defined(PS2X_DEFAULT_BOOT_ELF)
        std::cout << "Using default boot file" << std::endl;
        const std::filesystem::path configuredPath = std::filesystem::path(PS2X_DEFAULT_BOOT_ELF);
#if defined(PLATFORM_VITA)
        return configuredPath;
#endif
        if (configuredPath.is_absolute())
        {
            return configuredPath;
        }
        return (std::filesystem::current_path() / configuredPath).lexically_normal();
#else
        throw std::runtime_error("No game files set up: run the launcher (sfc-launcher) to choose your disc, or pass the "
                                 "game's ELF (the SLPM_659.67 file in the disc folder) as the first argument.");
#endif
    }
}

// PS2X_LOG_FILE=<path>: all output goes to that file. The Windows game has no console window (writing to one
// held the game back): unless its output is already redirected, it writes sfc-game.log next to settings.ini.
static void redirectStdioToLogFile()
{
    // Emptied once, then both streams append: each write lands at the end, whichever stream made it.
#if defined(_WIN32)
    std::wstring fallback;
    const wchar_t *path = _wgetenv(L"PS2X_LOG_FILE");
    if (!path || !*path)
    {
        if (const int fd = _fileno(stderr); fd >= 0 && !_isatty(fd))
            return; // started with its output redirected to a file or pipe already
        std::error_code ec;
        const std::filesystem::path dir = ps2x::settings::configDir();
        std::filesystem::create_directories(dir, ec);
        fallback = (dir / "sfc-game.log").wstring();
        path = fallback.c_str();
    }
    if (FILE *f = _wfopen(path, L"w"))
        std::fclose(f);
    if (!_wfreopen(path, L"a", stdout))
        return;
    _wfreopen(path, L"a", stderr);
#else
    const char *path = std::getenv("PS2X_LOG_FILE");
    if (!path || !*path)
        return;
    if (FILE *f = std::fopen(path, "w"))
        std::fclose(f);
    if (!std::freopen(path, "a", stdout))
        return;
    std::freopen(path, "a", stderr);
#endif
    std::setvbuf(stdout, nullptr, _IOFBF, 1u << 16);
    std::setvbuf(stderr, nullptr, _IONBF, 0);
}

#if defined(PS2X_ANDROID_SDL)
// Debug: the GS stream replayer (src/tools/gs_replay.cpp) inside the game library, so a recording replays on the phone.
#define PS2X_GS_REPLAY_EMBEDDED 1
#include "tools/gs_catalogue.cpp"
#include "tools/gs_replay.cpp"
#endif

#if defined(PS2X_ANDROID_SDL)
// Android: this is libsfcgame.so, which the app's SDL Java glue loads and runs on its SDL thread (SDLActivity's
// getMainSharedObject). The app sets PS2X_CONFIG_DIR, PS2X_MC_DIR, PS2X_STATE_DIR and PS2X_LOG_FILE first.
extern "C" __attribute__((visibility("default"))) int SDL_main(int argc, char *argv[])
#else
int main(int argc, char *argv[])
#endif
{
#if defined(PS2X_ANDROID_SDL)
    if (const char *log = std::getenv("PS2X_LOG_FILE"); log && *log)
        redirectStdioToLogFile();
    else
        redirectStdioToLogcat();
#elif defined(__ANDROID__)
    redirectStdioToLogcat();
#elif !defined(PLATFORM_VITA)
    redirectStdioToLogFile();
#endif
    setupTerminateLogger();
#if defined(PS2X_ANDROID_SDL)
    // PS2X_GS_REPLAY=<clip> [PS2X_GS_REPLAY_OUT=<dir>] [PS2X_GS_REPLAY_ARGS="--frames 200 ..."]: replay, then quit.
    if (const char *clip = std::getenv("PS2X_GS_REPLAY"); clip && *clip)
    {
        std::vector<std::string> args{"ps2x_gs_replay", clip, "--out"};
        const char *out = std::getenv("PS2X_GS_REPLAY_OUT");
        args.push_back(out && *out ? out : ".");
        if (const char *extra = std::getenv("PS2X_GS_REPLAY_ARGS"))
        {
            std::istringstream ss(extra);
            for (std::string w; ss >> w;)
                args.push_back(w);
        }
        std::vector<char *> av;
        for (std::string &x : args)
            av.push_back(x.data());
        const int rc = ps2xGsReplayMain(static_cast<int>(av.size()), av.data());
        std::fflush(stdout);
        return rc;
    }
#endif
    // Guest time follows the host clock, as in a native port (PS2X_TIMING=cycles counts cycles instead; deterministic
    // runs always do).
    EeScheduler::setHostTimingDefault(true);

    try
    {
#if !defined(PLATFORM_VITA) && (!defined(__ANDROID__) || defined(PS2X_ANDROID_SDL))
        // Settings first: they set the PS2X_* variables the runtime reads while it starts (unless already set).
        ps2x::settings::rememberLaunch(argc, argv);
        ps2x::settings::applyToEnvironment(ps2x::settings::global());
#endif
        std::filesystem::path pathObj = getExecutablePath(argc, argv);
        if (std::error_code ec; !std::filesystem::is_regular_file(pathObj, ec))
            throw std::runtime_error("Game file not found: " + pathObj.string() + " (run the launcher to set up the game files)");

        std::string filePathStr = pathObj.string();
        std::string elfName = pathObj.filename().string();
        std::string normalizedId = normalizeGameId(elfName);

        std::string windowTitle = "PS2-Recomp | ";
        const char *gameName = getGameName(normalizedId);

#if !defined(PLATFORM_VITA)
        if (gameName)
        {
            windowTitle += std::string(gameName) + " | " + elfName;
        }
        else
#endif
        {
            windowTitle += elfName;
        }

        PS2Runtime runtime;
#if defined(PS2X_ENABLE_DEBUG_UI) && !defined(PLATFORM_VITA)
        // This hook is to prevent leak rlimgui deps to recompiler etc
        PS2DebugPanel debugPanel;
        // Hidden until F1 (PS2X_DEBUG_PANEL=1 shows it from the start); F10 opens the player options.
        debugPanel.setVisible(std::getenv("PS2X_DEBUG_PANEL") && std::getenv("PS2X_DEBUG_PANEL")[0] == '1');
        runtime.setDebugUiCallbacks(
            [](PS2Runtime &rt, void *userData)
            {
                (void)rt;
                static_cast<PS2DebugPanel *>(userData)->initialize();
            },
            [](PS2Runtime &rt, void *userData)
            {
                auto *panel = static_cast<PS2DebugPanel *>(userData);
                const bool showPanel = panel->update();
                // What the last present showed (the live registers may already hold the next flip).
                ps2x::options::noteFrame(rt.gs().presentedDisplayKey(), rt.eeScheduler().currentVSyncTick());
                const bool showOptions = ps2x::options::update();
                if (!showPanel && !showOptions)
                    return;
                ps2x::host::debugUiBegin();
                if (showPanel)
                    panel->drawWindow(rt);
                if (showOptions)
                    ps2x::options::draw();
                ps2x::host::debugUiEnd();
            },
            [](PS2Runtime &rt, void *userData)
            {
                (void)rt;
                static_cast<PS2DebugPanel *>(userData)->shutdown();
            },
            &debugPanel);
#endif
        if (!runtime.initialize(windowTitle.c_str()))
        {
            std::cerr << "Failed to initialize PS2 runtime" << std::endl;
            return 1;
        }
#if defined(PS2X_ENABLE_DEBUG_UI) && !defined(PLATFORM_VITA)
        ps2x::options::applySaved();
#endif

        if (!runtime.loadELF(filePathStr))
        {
            std::cerr << "Failed to load ELF file: " << filePathStr << std::endl;
            return 1;
        }

        runtime.run();

#ifdef _DEBUG
        ps2_log::print_saved_location();
#endif
        std::cout.flush();
        std::cerr.flush();
        std::_Exit(0);
    }
    catch (const std::exception &e)
    {
        std::cerr << "[main] fatal exception: " << e.what() << std::endl;
        ps2x::host::showErrorDialog("Spectral Force Chronicle", e.what());
    }
    catch (...)
    {
        std::cerr << "[main] fatal exception: unknown" << std::endl;
    }

    std::cout.flush();
    std::cerr.flush();
    std::_Exit(1);
}
