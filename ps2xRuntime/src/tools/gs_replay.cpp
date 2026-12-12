// ps2x_gs_replay: replays a GS stream recorded with PS2X_GS_RECORD through a raster backend and saves what it shows.
//
//   ps2x_gs_replay <clip> --backend gpu|cpu --out <dir> [--png-every N] [--png N,N,...] [--frames N]
//       Writes <dir>/frames.txt (one line per Present: index, width, height, hash of the RGB pixels) and
//       <dir>/frame_<index>.png for every Nth frame (default 60; 0 = none) and each listed one.
//   ps2x_gs_replay <clip> --backend catalogue --out <dir>
//       Draws nothing; writes <dir>/catalogue.txt, every way the clip reuses GS memory (see gs_catalogue.h).
//   ps2x_gs_replay compare <dirA> <dirB>
//       Compares two frames.txt files; exits 0 when every frame matches.

#include "gs_catalogue.h"
#include "ps2_host_backend.h"
#include "runtime/gs/gs_cpu_backend.h"
#include "runtime/gs/gs_gpu_backend.h"
#include "runtime/gs/gs_stream.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <ctime>
#include <sstream>
#include <string>
#include <vector>

#include "ps2_runtime.h"

#if !defined(PS2X_GS_REPLAY_EMBEDDED)
// The runtime library refers to the generated game's function table; the replay runs no game code, so it is empty.
extern const uint32_t g_ps2RecompiledFunctionTableBase = 0u;
extern const uint32_t g_ps2RecompiledFunctionTableEnd = 0u;
extern const uint32_t g_ps2RecompiledFunctionTableSlotCount = 0u;
PS2Runtime::RecompiledFunction g_ps2RecompiledFunctionTable[1] = {};
#endif

namespace ps2x
{
    void startThreadProfiler(const char *thread); // thread_profiler.cpp
}

namespace
{
    uint64_t hashRgb(const std::vector<uint8_t> &rgba)
    {
        uint64_t h = 1469598103934665603ull;
        for (size_t i = 0; i + 3u < rgba.size(); i += 4u)
            for (size_t c = 0; c < 3u; ++c)
                h = (h ^ rgba[i + c]) * 1099511628211ull;
        return h;
    }

    struct FrameLine
    {
        uint64_t index = 0u;
        uint32_t w = 0u, h = 0u;
        uint64_t hash = 0u;
    };

    bool readFrames(const std::string &dir, std::vector<FrameLine> &out)
    {
        std::ifstream in(dir + "/frames.txt");
        if (!in)
            return false;
        std::string line;
        while (std::getline(in, line))
        {
            std::istringstream ss(line);
            FrameLine f;
            std::string hash;
            if (ss >> f.index >> f.w >> f.h >> hash)
            {
                f.hash = std::strtoull(hash.c_str(), nullptr, 16);
                out.push_back(f);
            }
        }
        return true;
    }

    int compare(const std::string &a, const std::string &b)
    {
        std::vector<FrameLine> fa, fb;
        if (!readFrames(a, fa) || !readFrames(b, fb))
        {
            std::cerr << "cannot read frames.txt in both directories" << std::endl;
            return 2;
        }
        const size_t n = std::min(fa.size(), fb.size());
        size_t differ = 0u;
        std::vector<uint64_t> first;
        for (size_t i = 0; i < n; ++i)
            if (fa[i].w != fb[i].w || fa[i].h != fb[i].h || fa[i].hash != fb[i].hash)
            {
                ++differ;
                if (first.size() < 20u)
                    first.push_back(fa[i].index);
            }
        std::cout << "frames: " << fa.size() << " vs " << fb.size() << ", compared " << n << ", differ " << differ << std::endl;
        if (!first.empty())
        {
            std::cout << "first differing:";
            for (uint64_t i : first)
                std::cout << ' ' << i;
            std::cout << std::endl;
        }
        return (differ == 0u && fa.size() == fb.size()) ? 0 : 1;
    }

    int usage()
    {
        std::cerr << "usage: ps2x_gs_replay <clip> --backend gpu|cpu|catalogue --out <dir> [--png-every N] [--png N,N,...] [--frames N]\n"
                     "       ps2x_gs_replay compare <dirA> <dirB>"
                  << std::endl;
        return 2;
    }
}

#if defined(PS2X_GS_REPLAY_EMBEDDED)
// Built into the Android game library (src/main.cpp, debug): PS2X_GS_REPLAY=<clip> starts this instead of the game.
int ps2xGsReplayMain(int argc, char **argv)
#else
int main(int argc, char **argv)
#endif
{
    if (argc >= 2 && std::strcmp(argv[1], "compare") == 0)
        return argc == 4 ? compare(argv[2], argv[3]) : usage();
    if (argc < 2)
        return usage();

    const std::string clip = argv[1];
    std::string backendName = "gpu";
    std::string outDir;
    uint64_t pngEvery = 60u;
    uint64_t maxFrames = UINT64_MAX;
    std::set<uint64_t> pngList;
    for (int i = 2; i < argc; ++i)
    {
        const std::string arg = argv[i];
        const bool hasValue = i + 1 < argc;
        if (arg == "--backend" && hasValue)
            backendName = argv[++i];
        else if (arg == "--out" && hasValue)
            outDir = argv[++i];
        else if (arg == "--png-every" && hasValue)
            pngEvery = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--frames" && hasValue)
            maxFrames = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--png" && hasValue)
        {
            std::stringstream ss(argv[++i]);
            std::string item;
            while (std::getline(ss, item, ','))
                pngList.insert(std::strtoull(item.c_str(), nullptr, 10));
        }
        else
            return usage();
    }
    if (outDir.empty() || (backendName != "gpu" && backendName != "cpu" && backendName != "catalogue"))
        return usage();

    if (backendName == "catalogue")
    {
        GSCatalogueBackend catalogue;
        std::vector<uint8_t> vram;
        const GSStreamReplayStats stats = replayGsStream(clip, catalogue, vram,
                                                         [&](uint64_t index, const GSPresentationRequest &, const PresentationFrame &)
                                                         { return index + 1u < maxFrames; });
        std::ofstream(outDir + "/catalogue.txt") << catalogue.report();
        std::cout << "catalogued " << stats.calls << " calls, " << stats.presents << " presents"
                  << (stats.truncated ? ", file truncated" : "") << " -> " << outDir << "/catalogue.txt" << std::endl;
        if (!stats.error.empty())
        {
            std::cerr << "error: " << stats.error << std::endl;
            return 1;
        }
        return 0;
    }

    ps2x::host::WindowConfig window;
    window.title = "ps2x_gs_replay";
    window.width = 640;
    window.height = 480;
    window.resizable = false;
    window.hidden = true;
    window.audio = false;
    // The host layer writes the PNGs and owns the GL contexts the GPU backend renders with.
    if (!ps2x::host::initWindow(window))
    {
        std::cerr << "no host window/GL context" << std::endl;
        return 1;
    }

    std::unique_ptr<GSRasterBackend> backend;
    GSGpuBackend *gpu = nullptr;
    if (backendName == "gpu")
    {
        if (!ps2x::host::gpuAvailable())
        {
            std::cerr << "GPU backend needs a GLES3 worker context" << std::endl;
            return 1;
        }
        auto g = std::make_unique<GSGpuBackend>();
        gpu = g.get();
        gpu->setExactPresents(true);
        backend = std::move(g);
    }
    else
        backend = std::make_unique<GSCpuBackend>();

    std::ofstream frames(outDir + "/frames.txt");
    if (!frames)
    {
        std::cerr << "cannot write " << outDir << "/frames.txt" << std::endl;
        return 1;
    }

    ps2x::startThreadProfiler("replay"); // PS2X_PROFILE=1 PS2X_PROFILE_THREAD=replay
    std::vector<uint8_t> vram;
    std::vector<uint8_t> pixels;
    uint64_t empty = 0u;
    auto lastPresent = std::chrono::steady_clock::now();
    auto cpuMs = []
    {
        timespec t{};
        clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
        return static_cast<double>(t.tv_sec) * 1e3 + static_cast<double>(t.tv_nsec) / 1e6;
    };
    double lastCpu = cpuMs();
    auto threadMs = []
    {
        timespec t{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
        return static_cast<double>(t.tv_sec) * 1e3 + static_cast<double>(t.tv_nsec) / 1e6;
    };
    double lastThread = threadMs();
    const GSStreamReplayStats stats = replayGsStream(
        clip, *backend, vram,
        [&](uint64_t index, const GSPresentationRequest &, const PresentationFrame &frame)
        {
            uint32_t w = 0u, h = 0u;
            pixels.clear();
            if (gpu)
            {
                if (!gpu->readPresentation(pixels, w, h))
                    pixels.clear();
            }
            else if (frame && frame.width <= 640u)
            {
                // The CPU backend returns a 640-pixel-wide host buffer with the picture at its top left.
                w = frame.width;
                h = frame.height;
                const size_t stride = 640u * 4u;
                if (frame.pixels.size() >= stride * h)
                {
                    pixels.resize(static_cast<size_t>(w) * h * 4u);
                    for (uint32_t y = 0; y < h; ++y)
                        std::memcpy(pixels.data() + static_cast<size_t>(y) * w * 4u, frame.pixels.data() + y * stride, w * 4u);
                }
            }
            if (pixels.size() != static_cast<size_t>(w) * h * 4u)
                pixels.clear();
            if (pixels.empty())
            {
                ++empty;
                w = h = 0u;
            }
            for (size_t i = 3; i < pixels.size(); i += 4u)
                pixels[i] = 255u;
            // The fifth column is the wall time since the previous present (ms): replay work plus, in exact-present
            // mode, the GPU time of the frame. The sixth is the CPU time of all threads over it (ms), the seventh that of
            // the replay thread alone (the backend's own work, without the driver's threads).
            const auto now = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(now - lastPresent).count();
            lastPresent = now;
            const double cpu = cpuMs();
            const double cpuDelta = cpu - lastCpu;
            lastCpu = cpu;
            const double thr = threadMs();
            const double thrDelta = thr - lastThread;
            lastThread = thr;
            char line[192];
            std::snprintf(line, sizeof(line), "%llu %u %u %016llx %.2f %.2f %.2f\n", static_cast<unsigned long long>(index), w, h,
                          static_cast<unsigned long long>(hashRgb(pixels)), ms, cpuDelta, thrDelta);
            frames << line;
            if (!pixels.empty() && ((pngEvery != 0u && index % pngEvery == 0u) || pngList.count(index) != 0u))
            {
                char path[1024];
                std::snprintf(path, sizeof(path), "%s/frame_%06llu.png", outDir.c_str(), static_cast<unsigned long long>(index));
                ps2x::host::writePng(path, pixels.data(), static_cast<int>(w), static_cast<int>(h));
            }
            return index + 1u < maxFrames;
        });

    backend.reset();
    ps2x::host::closeWindow();
    std::cout << "replayed " << stats.calls << " calls, " << stats.latches << " latches, " << stats.presents << " presents ("
              << empty << " without a picture), read mismatches " << stats.readMismatches
              << (stats.truncated ? ", file truncated" : "") << std::endl;
    if (!stats.error.empty())
    {
        std::cerr << "error: " << stats.error << std::endl;
        return 1;
    }
    return 0;
}
