// SDL3 implementation of the host platform layer (ps2_host_backend.h).
//
// Presentation uses an OpenGL ES 3.0 context (WebGL2 under Emscripten) that the GPU GS backend
// renders into as well. Input is snapshotted into atomics once per host frame so the guest
// GameThread can query it without touching SDL concurrently with event processing.
#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#include <emscripten/html5_webgl.h>
#endif
#include <cstdlib>
#include "runtime/gs/gs_widescreen.h"
#include "ps2_host_backend.h"
#include "host_sdl3_internal.h"
#include "host_sdl3_touch.h"
#include "runtime/ps2_savestate.h"
#include "runtime/ps2_settings.h"

#include <SDL3/SDL.h>
#include "runtime/ps2_gl.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#include "stb_image_write.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace ps2x::pacing
{
    extern std::atomic<bool> g_presentsFollowGame; // ps2_runtime.cpp
}

namespace ps2x::host
{
    namespace
    {
        SDL_Window *g_window = nullptr;
        SDL_GLContext g_glContext = nullptr;
        SDL_GLContext g_workerContext = nullptr; // shared, surfaceless, for the GS thread
        // Windows (WGL) cannot bind a context without a window: the GS thread gets a hidden one of its own.
        SDL_Window *g_workerWindow = nullptr;
        // EGL entry points for binding the worker context without a surface. SDL's
        // SDL_GL_MakeCurrent(nullptr, ctx) releases the context on Wayland instead.
        void *g_eglDisplay = nullptr;
        using EglMakeCurrentFn = unsigned int (*)(void *, void *, void *, void *);
        EglMakeCurrentFn g_eglMakeCurrent = nullptr;
        using EglQuerySurfaceFn = unsigned int (*)(void *, void *, int, int *);
        EglQuerySurfaceFn g_eglQuerySurface = nullptr;
        bool g_eglSurfaceless = false;
        GLuint g_frameTex = 0u;
        GLuint g_blitProgram = 0u;
        GLint g_blitUvRect = -1;
        GLuint g_blitVao = 0u;
        uint32_t g_texWidth = 0u;
        uint32_t g_texHeight = 0u;
        bool g_vsync = false;
        uint64_t g_nextFrameNs = 0u;
        bool g_quitRequested = false;
        sdl3::EventHook g_eventHook = nullptr;

        // Input snapshot (written by the host thread in beginFrame, read from any thread).
        std::atomic<uint32_t> g_keyBits{0u};
        uint32_t g_prevKeyBits = 0u;
        uint32_t g_pressedBits = 0u;
        static_assert(static_cast<int>(Key::Count) <= 32, "key bitset too small");

        struct PadSlot
        {
            SDL_Gamepad *pad = nullptr;
            std::atomic<bool> present{false};
            std::atomic<uint32_t> buttons{0u};
            std::array<std::atomic<float>, static_cast<size_t>(PadAxis::Count)> axes{};
        };
        std::array<PadSlot, kMaxGamepads> g_pads;

        SDL_AudioDeviceID g_audioDevice = 0u;
        std::mutex g_soundMutex;
        std::unordered_map<SoundHandle, SDL_AudioStream *> g_sounds;
        SoundHandle g_nextSound = 1u;

        constexpr SDL_Scancode kDefaultScancodes[static_cast<size_t>(Key::Count)] = {
            SDL_SCANCODE_UP, SDL_SCANCODE_DOWN, SDL_SCANCODE_LEFT, SDL_SCANCODE_RIGHT,
            SDL_SCANCODE_W, SDL_SCANCODE_A, SDL_SCANCODE_S, SDL_SCANCODE_D,
            SDL_SCANCODE_X, SDL_SCANCODE_C, SDL_SCANCODE_Z, SDL_SCANCODE_V,
            SDL_SCANCODE_Q, SDL_SCANCODE_E, SDL_SCANCODE_1, SDL_SCANCODE_3,
            SDL_SCANCODE_SPACE, SDL_SCANCODE_ESCAPE, SDL_SCANCODE_RETURN, SDL_SCANCODE_TAB,
            SDL_SCANCODE_LSHIFT, SDL_SCANCODE_RSHIFT, SDL_SCANCODE_LCTRL, SDL_SCANCODE_RCTRL,
            SDL_SCANCODE_KP_0, SDL_SCANCODE_KP_1, SDL_SCANCODE_F1,
            SDL_SCANCODE_I, SDL_SCANCODE_J, SDL_SCANCODE_K, SDL_SCANCODE_L, SDL_SCANCODE_F9,
        };

        // Pad slot codes: an SDL_GamepadButton, or sdl3::kPadCodeLeftTrigger / kPadCodeRightTrigger (analog triggers
        // read as buttons past half travel).
        constexpr int kDefaultPadCodes[] = {
            SDL_GAMEPAD_BUTTON_DPAD_UP, SDL_GAMEPAD_BUTTON_DPAD_DOWN,
            SDL_GAMEPAD_BUTTON_DPAD_LEFT, SDL_GAMEPAD_BUTTON_DPAD_RIGHT,
            SDL_GAMEPAD_BUTTON_SOUTH, SDL_GAMEPAD_BUTTON_EAST,
            SDL_GAMEPAD_BUTTON_WEST, SDL_GAMEPAD_BUTTON_NORTH,
            SDL_GAMEPAD_BUTTON_LEFT_SHOULDER, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER,
            sdl3::kPadCodeLeftTrigger, sdl3::kPadCodeRightTrigger,
            SDL_GAMEPAD_BUTTON_BACK, SDL_GAMEPAD_BUTTON_START,
            SDL_GAMEPAD_BUTTON_LEFT_STICK, SDL_GAMEPAD_BUTTON_RIGHT_STICK,
        };
        static_assert(std::size(kDefaultPadCodes) == static_cast<size_t>(PadButton::Count));

        // Player bindings and settings (ps2_host_backend.h "Player-facing ..."), host thread only except where atomic.
        std::array<SDL_Scancode, static_cast<size_t>(Key::Count)> g_scancodes = []
        {
            std::array<SDL_Scancode, static_cast<size_t>(Key::Count)> a{};
            std::copy(std::begin(kDefaultScancodes), std::end(kDefaultScancodes), a.begin());
            return a;
        }();
        std::array<int, static_cast<size_t>(PadButton::Count)> g_padCodes = []
        {
            std::array<int, static_cast<size_t>(PadButton::Count)> a{};
            std::copy(std::begin(kDefaultPadCodes), std::end(kDefaultPadCodes), a.begin());
            return a;
        }();
        float g_deadzone = 0.15f;
        bool g_inputBlocked = false;
        bool g_optionsHotkey = false;
        bool g_fastForwardPressed = false;
        bool g_leaveFullscreen = false; // Escape pressed in fullscreen
        bool g_escapeHeld = false;      // ... and still down: kept from the pad
        Scaling g_scaling = Scaling::Aspect43;
        bool g_smooth = true;
#if defined(__EMSCRIPTEN__)
        bool g_webOverlayOnly = false; // presentTexture on the web: the window holds only the debug UI
        bool g_webOverlayDrew = false;
        bool g_webWindowHasPicture = false; // presentFrame drew a picture (CPU frame, e.g. a movie) into the window
#endif
        GLuint g_samplers[2] = {0u, 0u}; // nearest, linear
        bool g_captureArmed = false;
        bool g_captureReady = false;
        sdl3::Capture g_capture{};

        // The keys the host keeps for itself while the game's input is blocked (debug panel toggles).
        constexpr uint32_t kHostKeyBits = (1u << static_cast<uint32_t>(Key::F1)) | (1u << static_cast<uint32_t>(Key::F9));

        bool padCodeDown(SDL_Gamepad *pad, int code)
        {
            constexpr Sint16 kTriggerThreshold = 16384;
            if (code == sdl3::kPadCodeLeftTrigger)
                return SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_LEFT_TRIGGER) > kTriggerThreshold;
            if (code == sdl3::kPadCodeRightTrigger)
                return SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) > kTriggerThreshold;
            return code >= 0 && code < SDL_GAMEPAD_BUTTON_COUNT && SDL_GetGamepadButton(pad, static_cast<SDL_GamepadButton>(code));
        }

        constexpr SDL_GamepadAxis kPadAxes[] = {
            SDL_GAMEPAD_AXIS_LEFTX, SDL_GAMEPAD_AXIS_LEFTY,
            SDL_GAMEPAD_AXIS_RIGHTX, SDL_GAMEPAD_AXIS_RIGHTY,
        };

        void openGamepad(SDL_JoystickID id)
        {
            for (PadSlot &slot : g_pads)
            {
                if (slot.pad && SDL_GetGamepadID(slot.pad) == id)
                {
                    return;
                }
            }
            for (PadSlot &slot : g_pads)
            {
                if (!slot.pad)
                {
                    slot.pad = SDL_OpenGamepad(id);
                    return;
                }
            }
        }

        void closeGamepad(SDL_JoystickID id)
        {
            for (PadSlot &slot : g_pads)
            {
                if (slot.pad && SDL_GetGamepadID(slot.pad) == id)
                {
                    SDL_CloseGamepad(slot.pad);
                    slot.pad = nullptr;
                    slot.present.store(false, std::memory_order_relaxed);
                    slot.buttons.store(0u, std::memory_order_relaxed);
                }
            }
        }

        // Test hook: PS2X_AUTOPRESS="start@95,start@100" holds Start (Enter) for 250 ms at each
        // time, in seconds since the window opened. Lets scripted runs skip the intro movie.
        uint32_t autoPressBits()
        {
            static std::vector<uint64_t> s_startTimesMs = []
            {
                std::vector<uint64_t> times;
                if (const char *env = SDL_getenv("PS2X_AUTOPRESS"))
                {
                    const char *p = env;
                    while (*p)
                    {
                        if (SDL_strncmp(p, "start@", 6) == 0)
                            times.push_back(static_cast<uint64_t>(SDL_atof(p + 6) * 1000.0));
                        const char *comma = SDL_strchr(p, ',');
                        if (!comma)
                            break;
                        p = comma + 1;
                    }
                }
                return times;
            }();
            static const uint64_t s_originMs = SDL_GetTicks();
            if (s_startTimesMs.empty())
                return 0u;
            const uint64_t now = SDL_GetTicks() - s_originMs;
            for (const uint64_t t : s_startTimesMs)
                if (now >= t && now < t + 250u)
                    return 1u << static_cast<uint32_t>(Key::Enter);
            return 0u;
        }

        // Test hook: PS2X_KEYFILE=<file>. Button names written to it ("down cross cross") are pressed one
        // after another, 150 ms down and 250 ms up each; the file is removed once read. "key:<SDL scancode name>"
        // ("key:F10", "key:Down", "key:Return") sends that real key instead, as events, so the options overlay and
        // other host keys see it too.
        // Save states: F5 saves to the current slot, F7 loads it, F6 / Shift+F6 picks the next / previous slot (1-9).
        // The window title shows the slot and the last result.
        int g_stateSlot = 1;
        uint64_t g_stateMessageSerial = 0;
        std::string g_baseTitle;

        void showStateTitle(const std::string &text)
        {
            if (!g_window)
                return;
            if (g_baseTitle.empty())
                g_baseTitle = SDL_GetWindowTitle(g_window);
            const std::string title = g_baseTitle + "  |  State slot " + std::to_string(g_stateSlot) +
                                      (text.empty() ? std::string() : ": " + text);
            SDL_SetWindowTitle(g_window, title.c_str());
        }

        void stateKey(const SDL_KeyboardEvent &key)
        {
            if (key.repeat)
                return;
            switch (key.scancode)
            {
            case SDL_SCANCODE_F5:
                std::fprintf(stderr, "[savestate] F5: save slot %d\n", g_stateSlot);
                ps2x::savestate::requestSave(ps2x::savestate::slotPath(g_stateSlot));
                showStateTitle("saving...");
                break;
            case SDL_SCANCODE_F7:
                std::fprintf(stderr, "[savestate] F7: load slot %d\n", g_stateSlot);
                ps2x::savestate::requestLoad(ps2x::savestate::slotPath(g_stateSlot));
                showStateTitle("loading...");
                break;
            case SDL_SCANCODE_F6:
                g_stateSlot = (key.mod & SDL_KMOD_SHIFT) ? (g_stateSlot + 7) % 9 + 1 : g_stateSlot % 9 + 1;
                std::fprintf(stderr, "[savestate] F6: slot %d\n", g_stateSlot);
                showStateTitle("");
                break;
            default:
                break;
            }
        }

        void pollStateMessage()
        {
            const uint64_t serial = ps2x::savestate::messageSerial();
            if (serial != g_stateMessageSerial)
            {
                g_stateMessageSerial = serial;
                showStateTitle(ps2x::savestate::message());
            }
        }

        uint32_t keyFileBits()
        {
            static const char *s_path = SDL_getenv("PS2X_KEYFILE");
            struct Press { uint32_t bits; uint32_t holdMs; SDL_Scancode scancode; };
            static std::vector<Press> s_queue; // key bit or real key, hold time in ms ("w:2000")
            static uint32_t s_holdMs = 0u;
            static uint64_t s_nextMs = 0u, s_startMs = 0u;
            static uint32_t s_held = 0u;
            static SDL_Scancode s_heldScancode = SDL_SCANCODE_UNKNOWN;
            if (!s_path)
                return 0u;
            auto sendKey = [](SDL_Scancode sc, bool down)
            {
                SDL_Event e{};
                e.type = down ? SDL_EVENT_KEY_DOWN : SDL_EVENT_KEY_UP;
                e.key.scancode = sc;
                e.key.key = SDL_GetKeyFromScancode(sc, SDL_KMOD_NONE, false);
                e.key.down = down;
                e.key.windowID = g_window ? SDL_GetWindowID(g_window) : 0;
                SDL_PushEvent(&e);
            };
            const uint64_t now = SDL_GetTicks();
            if ((s_held || s_heldScancode != SDL_SCANCODE_UNKNOWN) && now < s_startMs + s_holdMs)
                return s_held;
            if (s_heldScancode != SDL_SCANCODE_UNKNOWN)
            {
                sendKey(s_heldScancode, false);
                s_heldScancode = SDL_SCANCODE_UNKNOWN;
            }
            s_held = 0u;
            if (now < s_nextMs)
                return 0u;
            if (s_queue.empty())
            {
                s_nextMs = now + 50u;
                std::FILE *f = std::fopen(s_path, "r");
                if (!f)
                    return 0u;
                struct Name { const char *name; Key key; };
                static constexpr Name kNames[] = {{"up", Key::Up}, {"down", Key::Down}, {"left", Key::Left}, {"right", Key::Right},
                                                  {"cross", Key::X}, {"circle", Key::C}, {"square", Key::Z}, {"triangle", Key::V},
                                                  {"start", Key::Enter}, {"select", Key::Tab}, {"l1", Key::Q}, {"r1", Key::E}, {"l2", Key::LeftShift}, {"r2", Key::RightShift},
                                                  {"w", Key::W}, {"a", Key::A}, {"s", Key::S}, {"d", Key::D}, {"i", Key::I}, {"j", Key::J}, {"k", Key::K}, {"l", Key::L}};
                char word[24];
                while (std::fscanf(f, "%23s", word) == 1)
                {
                    uint32_t hold = 150u;
                    if (char *colon = std::strchr(std::strncmp(word, "key:", 4) == 0 ? word + 4 : word, ':'))
                    {
                        *colon = 0;
                        hold = static_cast<uint32_t>(std::strtoul(colon + 1, nullptr, 10));
                    }
                    if (std::strncmp(word, "key:", 4) == 0)
                    {
                        const SDL_Scancode sc = SDL_GetScancodeFromName(word + 4);
                        if (sc != SDL_SCANCODE_UNKNOWN)
                            s_queue.push_back({0u, hold, sc});
                    }
                    for (const Name &n : kNames)
                        if (std::strcmp(n.name, word) == 0)
                            s_queue.push_back({1u << static_cast<uint32_t>(n.key), hold, SDL_SCANCODE_UNKNOWN});
                }
                std::fclose(f);
                std::remove(s_path);
                if (s_queue.empty())
                    return 0u;
            }
            s_held = s_queue.front().bits;
            s_holdMs = s_queue.front().holdMs;
            s_heldScancode = s_queue.front().scancode;
            if (s_heldScancode != SDL_SCANCODE_UNKNOWN)
                sendKey(s_heldScancode, true);
            s_queue.erase(s_queue.begin());
            s_startMs = now;
            s_nextMs = now + s_holdMs + 250u;
            return s_held;
        }

        void snapshotInput()
        {
            const bool *keys = SDL_GetKeyboardState(nullptr);
            uint32_t bits = autoPressBits() | keyFileBits();
            for (size_t i = 0; i < g_scancodes.size(); ++i)
            {
                if (keys && g_scancodes[i] != SDL_SCANCODE_UNKNOWN && keys[g_scancodes[i]])
                {
                    bits |= 1u << i;
                }
            }
            if (g_escapeHeld)
                bits &= ~(1u << static_cast<uint32_t>(Key::Escape));
            if (g_inputBlocked)
                bits &= kHostKeyBits;
            g_pressedBits = bits & ~g_prevKeyBits;
            g_prevKeyBits = bits;
            g_keyBits.store(bits, std::memory_order_relaxed);

            for (PadSlot &slot : g_pads)
            {
                if (!slot.pad)
                {
                    continue;
                }
                uint32_t buttons = 0u;
                for (size_t i = 0; i < g_padCodes.size(); ++i)
                {
                    if (!g_inputBlocked && padCodeDown(slot.pad, g_padCodes[i]))
                    {
                        buttons |= 1u << i;
                    }
                }
                // Sticks in pairs with a radial dead zone, rescaled so motion starts at 0 past its edge.
                for (size_t i = 0; i + 1 < std::size(kPadAxes); i += 2)
                {
                    float x = static_cast<float>(SDL_GetGamepadAxis(slot.pad, kPadAxes[i])) / 32767.0f;
                    float y = static_cast<float>(SDL_GetGamepadAxis(slot.pad, kPadAxes[i + 1])) / 32767.0f;
                    const float len = std::sqrt(x * x + y * y);
                    if (g_inputBlocked || len <= g_deadzone)
                        x = y = 0.0f;
                    else if (g_deadzone > 0.0f)
                    {
                        const float k = std::min(1.0f, (len - g_deadzone) / (1.0f - g_deadzone)) / len;
                        x *= k;
                        y *= k;
                    }
                    slot.axes[i].store(std::clamp(x, -1.0f, 1.0f), std::memory_order_relaxed);
                    slot.axes[i + 1].store(std::clamp(y, -1.0f, 1.0f), std::memory_order_relaxed);
                }
                slot.buttons.store(buttons, std::memory_order_relaxed);
                slot.present.store(true, std::memory_order_relaxed);
            }

            // Touch controls (host_sdl3_touch.h) play as the first pad, alongside a real one there.
            bool anyPad = false;
            for (const PadSlot &slot : g_pads)
                anyPad = anyPad || slot.pad != nullptr;
            uint32_t touchButtons = 0u;
            float touchAxes[4] = {};
            PadSlot &first = g_pads[0];
            if (sdl3::touch::padState(g_inputBlocked, anyPad, touchButtons, touchAxes))
            {
                first.buttons.store(first.buttons.load(std::memory_order_relaxed) | touchButtons, std::memory_order_relaxed);
                for (size_t i = 0; i < 4; ++i)
                    if (touchAxes[i] != 0.0f || !first.pad)
                        first.axes[i].store(touchAxes[i], std::memory_order_relaxed);
                first.present.store(true, std::memory_order_relaxed);
            }
            else if (!first.pad)
            {
                // No finger on the controls: the keyboard plays (ps2_pad.cpp reads it while no pad is present).
                first.buttons.store(0u, std::memory_order_relaxed);
                for (auto &a : first.axes)
                    a.store(0.0f, std::memory_order_relaxed);
                first.present.store(false, std::memory_order_relaxed);
            }
        }

        GLuint compileShader(GLenum type, const char *source)
        {
            const GLuint shader = glCreateShader(type);
            glShaderSource(shader, 1, &source, nullptr);
            glCompileShader(shader);
            GLint ok = GL_FALSE;
            glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
            if (ok != GL_TRUE)
            {
                char log[1024] = {};
                glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
                std::fprintf(stderr, "[host:sdl3] shader compile failed: %s\n", log);
                glDeleteShader(shader);
                return 0u;
            }
            return shader;
        }

        bool createBlitPipeline()
        {
            // Full-screen-quad blit of the top-left region of a texture. uvRect = (u0, v0, u1, v1)
            // in texture space; v0 > v1 flips vertically.
            static const char *kVs = R"(#version 300 es
uniform vec4 uvRect;
out vec2 vUv;
void main()
{
    vec2 corner = vec2(float(gl_VertexID & 1), float((gl_VertexID >> 1) & 1));
    vUv = mix(uvRect.xy, uvRect.zw, corner);
    gl_Position = vec4(corner.x * 2.0 - 1.0, 1.0 - corner.y * 2.0, 0.0, 1.0);
}
)";
            // highp: phone GPUs really run mediump at 16 bits, which puts the coordinates up to half a texel off
            // and drops thin lines of text.
            static const char *kFs = R"(#version 300 es
precision highp float;
uniform sampler2D frame;
in vec2 vUv;
out vec4 outColor;
void main()
{
    outColor = vec4(texture(frame, vUv).rgb, 1.0); // GS framebuffer alpha is not display alpha
}
)";
            const GLuint vs = compileShader(GL_VERTEX_SHADER, kVs);
            const GLuint fs = compileShader(GL_FRAGMENT_SHADER, kFs);
            if (!vs || !fs)
            {
                return false;
            }
            g_blitProgram = glCreateProgram();
            glAttachShader(g_blitProgram, vs);
            glAttachShader(g_blitProgram, fs);
            glLinkProgram(g_blitProgram);
            glDeleteShader(vs);
            glDeleteShader(fs);
            GLint ok = GL_FALSE;
            glGetProgramiv(g_blitProgram, GL_LINK_STATUS, &ok);
            if (ok != GL_TRUE)
            {
                std::fprintf(stderr, "[host:sdl3] blit program link failed\n");
                return false;
            }
            g_blitUvRect = glGetUniformLocation(g_blitProgram, "uvRect");
            glUseProgram(g_blitProgram);
            glUniform1i(glGetUniformLocation(g_blitProgram, "frame"), 0);
            glGenVertexArrays(1, &g_blitVao);
            return true;
        }

        // The size of the surface GL draws to. SDL's window size in pixels is what the window will be once the
        // compositor has configured it: on Wayland a window that was never shown (PS2X_HIDDEN), and any window
        // before its first configure, still has a surface of its logical size, so drawing for SDL's size puts the
        // picture in one corner at a display scale above 1.
        void drawableSize(int &w, int &h)
        {
            SDL_GetWindowSizeInPixels(g_window, &w, &h);
            if (!g_eglDisplay || !g_eglQuerySurface)
                return;
            void *surface = SDL_EGL_GetWindowSurface(g_window);
            int ew = 0;
            int eh = 0;
            constexpr int kEglHeight = 0x3056;
            constexpr int kEglWidth = 0x3057;
            if (surface && g_eglQuerySurface(g_eglDisplay, surface, kEglWidth, &ew) &&
                g_eglQuerySurface(g_eglDisplay, surface, kEglHeight, &eh) && ew > 0 && eh > 0)
            {
                w = ew;
                h = eh;
            }
        }

        // The picture's size in an outW x outH window for the scaling setting (centred by the caller).
        void fitPicture(float srcW, float srcH, int outW, int outH, int &dstW, int &dstH)
        {
            dstW = outW;
            dstH = outH;
            if (g_scaling != Scaling::Stretch)
            {
                // Widescreen frames (gs_widescreen.h) hold a wider picture squeezed into the 4:3 frame.
                const float wide = ps2x::widescreen::presentWide() ? ps2x::widescreen::widen() : 1.0f;
                const float aspect = (g_scaling == Scaling::Source ? srcW / srcH : 4.0f / 3.0f) * wide;
                float h = std::min(static_cast<float>(outH), static_cast<float>(outW) / aspect);
                if (g_scaling == Scaling::Integer43)
                {
                    // Whole multiples of the game's own line count (448 at 1x; the frame may be rendered larger).
                    const float lines = srcH / static_cast<float>(std::max(1, static_cast<int>(srcH) / 448));
                    const float k = std::floor(h / lines);
                    if (k >= 1.0f)
                        h = k * lines;
                }
                dstH = static_cast<int>(h);
                dstW = static_cast<int>(h * aspect);
            }
        }

        void blitTexture(GLuint texture, uint32_t texWidth, uint32_t texHeight,
                         uint32_t srcX, uint32_t srcY, uint32_t srcWidth, uint32_t srcHeight, bool flipY)
        {
            int outW = 0;
            int outH = 0;
            drawableSize(outW, outH);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glDisable(GL_SCISSOR_TEST);
            glDisable(GL_DEPTH_TEST);
            glDisable(GL_BLEND);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glViewport(0, 0, outW, outH);
            glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
            glClear(GL_COLOR_BUFFER_BIT);
            if (!texture || texWidth == 0u || texHeight == 0u)
            {
                return;
            }
            const float srcW = static_cast<float>(std::clamp<uint32_t>(srcWidth, 1u, texWidth));
            const float srcH = static_cast<float>(std::clamp<uint32_t>(srcHeight, 1u, texHeight));
            int dstW = outW;
            int dstH = outH;
            fitPicture(srcW, srcH, outW, outH, dstW, dstH);
            // Portrait with the touch controls shown: the picture at the top, the controls in the room below it.
            glViewport((outW - dstW) / 2, sdl3::touch::pictureAtTop() ? outH - dstH : (outH - dstH) / 2, dstW, dstH);
            const float u0 = static_cast<float>(srcX) / static_cast<float>(texWidth);
            const float v0 = static_cast<float>(srcY) / static_cast<float>(texHeight);
            const float u1 = u0 + srcW / static_cast<float>(texWidth);
            const float v1 = v0 + srcH / static_cast<float>(texHeight);
            glUseProgram(g_blitProgram);
            // Texture rows are stored top row first; the quad's top maps to v0 unless flipped.
            if (flipY)
                glUniform4f(g_blitUvRect, u0, v1, u1, v0);
            else
                glUniform4f(g_blitUvRect, u0, v0, u1, v1);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, texture);
            if (!g_samplers[0])
            {
                glGenSamplers(2, g_samplers);
                for (int i = 0; i < 2; ++i)
                {
                    const GLint f = i ? GL_LINEAR : GL_NEAREST;
                    glSamplerParameteri(g_samplers[i], GL_TEXTURE_MIN_FILTER, f);
                    glSamplerParameteri(g_samplers[i], GL_TEXTURE_MAG_FILTER, f);
                    glSamplerParameteri(g_samplers[i], GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                    glSamplerParameteri(g_samplers[i], GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                }
            }
            glBindSampler(0, g_samplers[g_smooth ? 1 : 0]);
            glBindVertexArray(g_blitVao);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            glBindVertexArray(0);
            glBindSampler(0, 0u);
            int winW = 0;
            int winH = 0;
            drawableSize(winW, winH);
            glViewport(0, 0, winW, winH);
        }

        void captureWindowIfRequested();

        void finishFrame(OverlayFn overlay, void *user)
        {
            if (overlay)
            {
                overlay(user);
            }
            captureWindowIfRequested();
            SDL_GL_SwapWindow(g_window);
#if defined(__EMSCRIPTEN__)
            // Web build: the WebGL context lives on the browser's main thread and this thread renders through an
            // offscreen back buffer (-sOFFSCREEN_FRAMEBUFFER); this thread never returns to the browser, so the
            // frame is handed over explicitly.
            emscripten_webgl_commit_frame();
#endif

            // Without vsync the window keeps 60 frames/s itself, unless the runtime presents after each guest vertical
            // blank (ps2_runtime.cpp), which paces it already.
            if (!g_vsync && !ps2x::pacing::g_presentsFollowGame.load(std::memory_order_relaxed))
            {
                constexpr uint64_t kFrameNs = 1'000'000'000ull / 60ull;
                g_nextFrameNs += kFrameNs;
                const uint64_t now = SDL_GetTicksNS();
                if (g_nextFrameNs > now)
                {
                    SDL_DelayPrecise(g_nextFrameNs - now);
                }
                else if (now - g_nextFrameNs > 4u * kFrameNs)
                {
                    g_nextFrameNs = now; // fell far behind: resync instead of bursting
                }
            }
        }

        // Opt-in capture of what is actually presented (letterboxing, scaling, debug UI):
        //   PS2X_HOST_CAPTURE_DIR=<dir>  PS2X_HOST_CAPTURE_EVERY=<n presents, default 600>
        void captureWindowIfRequested()
        {
            static const char *dir = SDL_getenv("PS2X_HOST_CAPTURE_DIR");
            if (!dir || dir[0] == '\0')
            {
                return;
            }
            static const uint64_t every = []
            {
                const char *e = SDL_getenv("PS2X_HOST_CAPTURE_EVERY");
                const long v = e ? SDL_strtol(e, nullptr, 10) : 600L;
                return static_cast<uint64_t>(v > 0 ? v : 600L);
            }();
            static uint64_t presents = 0u;
            if ((presents++ % every) != 0u)
            {
                return;
            }
            int w = 0;
            int h = 0;
            drawableSize(w, h);
            if (w <= 0 || h <= 0)
            {
                return;
            }
            std::vector<uint8_t> pixels(static_cast<size_t>(w) * static_cast<size_t>(h) * 4u);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glPixelStorei(GL_PACK_ALIGNMENT, 1);
            glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
            char path[1024];
            SDL_snprintf(path, sizeof(path), "%s/window_%06llu.png", dir,
                         static_cast<unsigned long long>(presents - 1u));
            // GL rows are bottom-up: write with a negative stride from the last row.
            stbi_write_png(path, w, h, 4, pixels.data() + static_cast<size_t>(h - 1) * static_cast<size_t>(w) * 4u, -w * 4);
        }

        bool streamPlaying(SDL_AudioStream *stream)
        {
            return SDL_GetAudioStreamQueued(stream) > 0 || SDL_GetAudioStreamAvailable(stream) > 0;
        }
    }

    namespace sdl3
    {
        SDL_Window *window() { return g_window; }
        SDL_GLContext glContext() { return g_glContext; }
        void setEventHook(EventHook hook) { g_eventHook = hook; }
#if defined(__EMSCRIPTEN__)
        void prepareOverlayOnlyTarget()
        {
            if (!g_webOverlayOnly)
                return; // CPU renderer: the overlay draws over the blitted picture as on native
            g_webOverlayDrew = true;
            int w = 0;
            int h = 0;
            drawableSize(w, h);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
            glDisable(GL_SCISSOR_TEST);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glViewport(0, 0, w, h);
            glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
            glClear(GL_COLOR_BUFFER_BIT);
        }
#endif
        void armCapture()
        {
            g_captureArmed = true;
            g_captureReady = false;
        }
        void cancelCapture() { g_captureArmed = g_captureReady = false; }
        bool takeCapture(Capture &out)
        {
            if (!g_captureReady)
                return false;
            out = g_capture;
            g_captureReady = false;
            return true;
        }
    }

    namespace
    {
        void captureEvent(const SDL_Event &e)
        {
            if (!g_captureArmed)
                return;
            sdl3::Capture c{};
            if (e.type == SDL_EVENT_KEY_DOWN && !e.key.repeat)
                c = {sdl3::Capture::Kind::Key, static_cast<int>(e.key.scancode)};
            else if (e.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN)
                c = {sdl3::Capture::Kind::Pad, static_cast<int>(e.gbutton.button)};
            else if (e.type == SDL_EVENT_GAMEPAD_AXIS_MOTION && e.gaxis.value > 24000 &&
                     (e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER || e.gaxis.axis == SDL_GAMEPAD_AXIS_RIGHT_TRIGGER))
                c = {sdl3::Capture::Kind::Pad, e.gaxis.axis == SDL_GAMEPAD_AXIS_LEFT_TRIGGER ? sdl3::kPadCodeLeftTrigger
                                                                                          : sdl3::kPadCodeRightTrigger};
            else
                return;
            g_capture = c;
            g_captureArmed = false;
            g_captureReady = true;
        }
    }

    bool initWindow(const WindowConfig &config)
    {
        SDL_InitFlags flags = SDL_INIT_VIDEO | SDL_INIT_GAMEPAD;
        if (!SDL_Init(flags))
        {
            std::fprintf(stderr, "[host:sdl3] SDL_Init failed: %s\n", SDL_GetError());
            return false;
        }
        // OpenGL ES 3.0, except on Windows: there drivers give OpenGL ES only through a WGL extension that AMD's and
        // Wine's lack, so it asks for desktop OpenGL 4.5, which compiles the same "#version 300/310 es" shaders
        // (ARB_ES3_1_compatibility is part of 4.5). The compatibility profile keeps every ES behaviour the code relies
        // on. PS2X_GL_DESKTOP=0/1 picks one on any system.
#if defined(PS2X_GL_LOADER)
        bool desktopGl = true;
#else
        bool desktopGl = false;
#endif
        if (const char *v = std::getenv("PS2X_GL_DESKTOP"); v && *v)
            desktopGl = v[0] != '0';
        if (desktopGl)
        {
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_COMPATIBILITY);
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 5);
        }
        else
        {
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_ES);
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
            SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
        }
        SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
        SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 0);
        SDL_WindowFlags windowFlags = SDL_WINDOW_OPENGL | SDL_WINDOW_HIGH_PIXEL_DENSITY;
        if (config.resizable)
        {
            windowFlags |= SDL_WINDOW_RESIZABLE;
        }
        if (config.hidden)
        {
            windowFlags |= SDL_WINDOW_HIDDEN;
        }
        // Open at the saved window size rather than resizing once the settings apply: SDL's offscreen driver (and
        // so window captures without a display) keeps the size a window was created with.
        int width = config.width, height = config.height;
        if (const auto &s = ps2x::settings::global(); s.get("display.mode", "windowed") == "windowed")
        {
            width = std::max(320, s.getInt("display.window_width", 1280));
            height = std::max(240, s.getInt("display.window_height", 960));
        }
        g_window = SDL_CreateWindow(config.title, width, height, windowFlags);
        if (g_window)
        {
            sdl3::touch::init(g_window);
            // Widescreen "fit": the screen's shape, long side over short side (the same in either orientation).
            if (const SDL_DisplayMode *mode = SDL_GetDesktopDisplayMode(SDL_GetDisplayForWindow(g_window)); mode && mode->w > 0 && mode->h > 0)
                ps2x::widescreen::setScreenAspect(static_cast<float>(std::max(mode->w, mode->h)) / static_cast<float>(std::min(mode->w, mode->h)));
            // icon.bmp next to the program, when the game's build put one there.
            if (const char *base = SDL_GetBasePath())
            {
                const std::string path = std::string(base) + "icon.bmp";
                if (SDL_Surface *icon = SDL_LoadBMP(path.c_str()))
                {
                    SDL_SetWindowIcon(g_window, icon);
                    SDL_DestroySurface(icon);
                }
            }
            g_glContext = SDL_GL_CreateContext(g_window);
        }
#if defined(PS2X_GL_LOADER)
        std::string missingGl;
        if (g_window && g_glContext && SDL_GL_MakeCurrent(g_window, g_glContext) && !ps2x::gl::load(&missingGl))
        {
            std::fprintf(stderr, "[host:sdl3] the OpenGL ES driver lacks: %s\n", missingGl.c_str());
            SDL_SetError("the graphics driver has no OpenGL ES 3.1 function %s", missingGl.c_str());
            SDL_GL_DestroyContext(g_glContext);
            g_glContext = nullptr;
        }
#endif
        const char *failedStep = !g_window ? "window" : !g_glContext ? "context"
                                 : !SDL_GL_MakeCurrent(g_window, g_glContext) ? "make current"
                                 : !createBlitPipeline() ? "blit shaders" : nullptr;
        if (failedStep)
        {
            std::fprintf(stderr, "[host:sdl3] GLES 3.0 window/context creation failed (%s): %s\n", failedStep, SDL_GetError());
            if (g_glContext)
                SDL_GL_DestroyContext(g_glContext);
            if (g_window)
                SDL_DestroyWindow(g_window);
            g_glContext = nullptr;
            g_window = nullptr;
            SDL_Quit();
            return false;
        }
        // Shared worker context for a GPU rasterizer on another thread. Creating it makes it
        // current here, so restore the presentation context afterwards.
        SDL_GL_SetAttribute(SDL_GL_SHARE_WITH_CURRENT_CONTEXT, 1);
#if defined(_WIN32)
        g_workerWindow = SDL_CreateWindow("ps2x gs worker", 1, 1, SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
        g_workerContext = g_workerWindow ? SDL_GL_CreateContext(g_workerWindow) : nullptr;
#else
        g_workerContext = SDL_GL_CreateContext(g_window);
#endif
        SDL_GL_SetAttribute(SDL_GL_SHARE_WITH_CURRENT_CONTEXT, 0);
        SDL_GL_MakeCurrent(g_window, g_glContext);
        if (!g_workerContext)
            std::fprintf(stderr, "[host:sdl3] shared worker GL context unavailable: %s\n", SDL_GetError());
        else if ((g_eglDisplay = SDL_EGL_GetCurrentDisplay()) != nullptr)
        {
            // SDL_GLContext is the EGLContext on EGL-backed video drivers.
            using EglQueryStringFn = const char *(*)(void *, int);
            constexpr int kEglExtensions = 0x3055;
            const auto query = reinterpret_cast<EglQueryStringFn>(SDL_EGL_GetProcAddress("eglQueryString"));
            g_eglMakeCurrent = reinterpret_cast<EglMakeCurrentFn>(SDL_EGL_GetProcAddress("eglMakeCurrent"));
            g_eglQuerySurface = reinterpret_cast<EglQuerySurfaceFn>(SDL_EGL_GetProcAddress("eglQuerySurface"));
            const char *ext = query ? query(g_eglDisplay, kEglExtensions) : nullptr;
            g_eglSurfaceless = ext && std::strstr(ext, "EGL_KHR_surfaceless_context") != nullptr;
            std::fprintf(stderr, "[host:sdl3] worker GL context: egl surfaceless=%d\n", g_eglSurfaceless ? 1 : 0);
        }
        // PS2X_VSYNC=0: pace with our own timer. Wayland compositors hold back a covered window's
        // swaps (SDL then waits 50 ms per picture), which would spoil speed measurements.
        const char *vsync = SDL_getenv("PS2X_VSYNC");
        g_vsync = SDL_GL_SetSwapInterval(vsync && vsync[0] == '0' ? 0 : 1) && !(vsync && vsync[0] == '0');
        std::fprintf(stderr, "[host:sdl3] video=%s gl=\"%s\" renderer=\"%s\" vsync=%d\n",
                     SDL_GetCurrentVideoDriver(),
                     reinterpret_cast<const char *>(glGetString(GL_VERSION)),
                     reinterpret_cast<const char *>(glGetString(GL_RENDERER)), g_vsync ? 1 : 0);

        int count = 0;
        if (SDL_JoystickID *ids = SDL_GetGamepads(&count))
        {
            for (int i = 0; i < count; ++i)
            {
                openGamepad(ids[i]);
            }
            SDL_free(ids);
        }

        if (config.audio)
        {
            if (SDL_InitSubSystem(SDL_INIT_AUDIO))
            {
                g_audioDevice = SDL_OpenAudioDevice(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, nullptr);
            }
            if (g_audioDevice == 0u)
            {
                std::fprintf(stderr, "[host:sdl3] audio unavailable: %s\n", SDL_GetError());
            }
            else
            {
                std::fprintf(stderr, "[host:sdl3] audio=%s\n", SDL_GetCurrentAudioDriver());
            }
        }
        g_quitRequested = false;
        g_nextFrameNs = SDL_GetTicksNS();
        return true;
    }

    void closeWindow()
    {
        {
            std::lock_guard lock(g_soundMutex);
            for (auto &[handle, stream] : g_sounds)
            {
                SDL_DestroyAudioStream(stream);
            }
            g_sounds.clear();
        }
        if (g_audioDevice != 0u)
        {
            SDL_CloseAudioDevice(g_audioDevice);
            g_audioDevice = 0u;
        }
        for (PadSlot &slot : g_pads)
        {
            if (slot.pad)
            {
                SDL_CloseGamepad(slot.pad);
                slot.pad = nullptr;
            }
            slot.present.store(false, std::memory_order_relaxed);
            slot.buttons.store(0u, std::memory_order_relaxed);
        }
        g_keyBits.store(0u, std::memory_order_relaxed);
        if (g_glContext)
        {
            if (g_frameTex)
                glDeleteTextures(1, &g_frameTex);
            if (g_blitVao)
                glDeleteVertexArrays(1, &g_blitVao);
            if (g_blitProgram)
                glDeleteProgram(g_blitProgram);
            g_frameTex = g_blitVao = g_blitProgram = 0u;
            g_texWidth = g_texHeight = 0u;
            if (g_workerContext)
                SDL_GL_DestroyContext(g_workerContext);
            g_workerContext = nullptr;
            if (g_workerWindow)
                SDL_DestroyWindow(g_workerWindow);
            g_workerWindow = nullptr;
            SDL_GL_MakeCurrent(g_window, g_glContext);
            SDL_GL_DestroyContext(g_glContext);
            g_glContext = nullptr;
        }
        if (g_window)
        {
            SDL_DestroyWindow(g_window);
            g_window = nullptr;
            SDL_Quit();
        }
    }

    bool windowReady() { return g_window != nullptr; }

    void beginFrame()
    {
        SDL_Event event;
        while (SDL_PollEvent(&event))
        {
            if (g_eventHook)
            {
                g_eventHook(&event);
            }
            sdl3::touch::handleEvent(event);
            switch (event.type)
            {
            case SDL_EVENT_QUIT:
            case SDL_EVENT_WINDOW_CLOSE_REQUESTED:
                g_quitRequested = true;
                break;
            case SDL_EVENT_KEY_DOWN:
                captureEvent(event);
                // F10, or a phone's Back button: the options.
                if ((event.key.scancode == SDL_SCANCODE_F10 || event.key.scancode == SDL_SCANCODE_AC_BACK) && !event.key.repeat)
                    g_optionsHotkey = true;
                if (event.key.scancode == SDL_SCANCODE_GRAVE && !event.key.repeat)
                    g_fastForwardPressed = true;
                if (event.key.scancode == SDL_SCANCODE_ESCAPE && !event.key.repeat && g_window &&
                    (SDL_GetWindowFlags(g_window) & SDL_WINDOW_FULLSCREEN) != 0u)
                    g_leaveFullscreen = g_escapeHeld = true;
                stateKey(event.key);
                break;
            case SDL_EVENT_KEY_UP:
                if (event.key.scancode == SDL_SCANCODE_ESCAPE)
                    g_escapeHeld = false;
                break;
            case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
                captureEvent(event);
                if (event.gbutton.button == SDL_GAMEPAD_BUTTON_GUIDE)
                    g_optionsHotkey = true;
                break;
            case SDL_EVENT_GAMEPAD_AXIS_MOTION:
                captureEvent(event);
                break;
            case SDL_EVENT_GAMEPAD_ADDED:
                openGamepad(event.gdevice.which);
                break;
            case SDL_EVENT_GAMEPAD_REMOVED:
                closeGamepad(event.gdevice.which);
                break;
            default:
                break;
            }
        }
        snapshotInput();
        // The touch controls' extra buttons do what their keys do.
        if (const uint32_t presses = sdl3::touch::takePresses())
        {
            using sdl3::touch::Id;
            const auto pressed = [&](Id id) { return (presses & (1u << static_cast<uint32_t>(id))) != 0u; };
            if (pressed(Id::Menu))
                g_optionsHotkey = true;
            if (pressed(Id::FastForward))
                g_fastForwardPressed = true;
            if (pressed(Id::StateSlot))
                sdl3::setStateSlot(g_stateSlot % 9 + 1);
            if (pressed(Id::SaveState) || pressed(Id::LoadState))
            {
                SDL_KeyboardEvent key{};
                key.scancode = pressed(Id::SaveState) ? SDL_SCANCODE_F5 : SDL_SCANCODE_F7;
                stateKey(key);
            }
        }
        pollStateMessage();
    }

    bool shouldClose() { return g_quitRequested; }

    void presentFrame(const uint8_t *rgba,
                      uint32_t texWidth,
                      uint32_t texHeight,
                      uint32_t srcWidth,
                      uint32_t srcHeight,
                      OverlayFn overlay,
                      void *user)
    {
        if (!g_glContext)
        {
            return;
        }
        if (texWidth != g_texWidth || texHeight != g_texHeight || !g_frameTex)
        {
            if (!g_frameTex)
                glGenTextures(1, &g_frameTex);
            glBindTexture(GL_TEXTURE_2D, g_frameTex);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(texWidth), static_cast<GLsizei>(texHeight),
                         0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
            g_texWidth = texWidth;
            g_texHeight = texHeight;
        }
        if (rgba)
        {
            glBindTexture(GL_TEXTURE_2D, g_frameTex);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, static_cast<GLsizei>(texWidth), static_cast<GLsizei>(texHeight),
                            GL_RGBA, GL_UNSIGNED_BYTE, rgba);
        }
        blitTexture(g_frameTex, texWidth, texHeight, 0u, 0u, srcWidth, srcHeight, false);
#if defined(__EMSCRIPTEN__)
        g_webWindowHasPicture = true; // opaque: covers the GPU renderer's canvas until presentTexture clears it
#endif
        finishFrame(overlay, user);
    }

#if defined(__EMSCRIPTEN__)
    // The web build (docs/web-renderer-plan.md): WebGL has no shared contexts. The GS thread gets its own WebGL2
    // context on an OffscreenCanvas it creates, so its GL calls run on that thread without proxying, and each
    // finished frame reaches the page as an ImageBitmap (gs_gpu_backend.cpp posts it to Module.ps2xFrame).
    // presentTexture() then shows the latest bitmap through the page canvas's (proxied) context.
    bool gpuAvailable()
    {
        return g_glContext != nullptr &&
               EM_ASM_INT({ return typeof OffscreenCanvas != "undefined" &&
                                   typeof OffscreenCanvas.prototype.transferToImageBitmap == "function" ? 1 : 0; }) != 0;
    }

    bool gpuWorkerMakeCurrent()
    {
        static thread_local EMSCRIPTEN_WEBGL_CONTEXT_HANDLE ctx = 0;
        if (!ctx)
        {
            // Direct display (gs_gpu_backend.cpp GsCommandThread): this thread was created owning the page's #screen
            // and draws frames straight into it. Otherwise a canvas of its own, whose frames go out as bitmaps.
            const bool direct = EM_ASM_INT({ return GL.offscreenCanvases["screen"] ? 1 : 0; }) != 0;
            if (!direct)
                EM_ASM({ GL.offscreenCanvases["ps2xgs"] = new OffscreenCanvas(640, 448); });
            EmscriptenWebGLContextAttributes a;
            emscripten_webgl_init_context_attributes(&a);
            a.majorVersion = 2;
            a.minorVersion = 0;
            a.alpha = false;
            a.depth = false;
            a.stencil = false;
            a.antialias = false;
            a.preserveDrawingBuffer = false;
            a.enableExtensionsByDefault = true;
            a.proxyContextToMainThread = EMSCRIPTEN_WEBGL_CONTEXT_PROXY_DISALLOW;
            a.renderViaOffscreenBackBuffer = false;
            ctx = emscripten_webgl_create_context(direct ? "#screen" : "#ps2xgs", &a);
            if (ctx <= 0)
            {
                std::fprintf(stderr, "[host:sdl3] web: no WebGL2 context on an OffscreenCanvas for the GS thread\n");
                ctx = 0;
                return false;
            }
        }
        return emscripten_webgl_make_context_current(ctx) == EMSCRIPTEN_RESULT_SUCCESS;
    }
#else
    bool gpuAvailable() { return g_glContext != nullptr; }

    bool gpuWorkerMakeCurrent()
    {
        if (!g_workerContext)
            return false;
        if (g_eglDisplay && g_eglMakeCurrent)
        {
            if (!g_eglSurfaceless || !g_eglMakeCurrent(g_eglDisplay, nullptr, nullptr, g_workerContext))
            {
                std::fprintf(stderr, "[host:sdl3] worker context eglMakeCurrent failed (surfaceless=%d)\n", g_eglSurfaceless ? 1 : 0);
                return false;
            }
            return true;
        }
        if (!SDL_GL_MakeCurrent(g_workerWindow, g_workerContext)) // g_workerWindow: Windows only
        {
            std::fprintf(stderr, "[host:sdl3] worker context make-current failed: %s\n", SDL_GetError());
            return false;
        }
        return true;
    }
#endif

    void presentTexture(uint32_t glTexture,
                        uint32_t texWidth,
                        uint32_t texHeight,
                        uint32_t srcX,
                        uint32_t srcY,
                        uint32_t srcWidth,
                        uint32_t srcHeight,
                        bool flipY,
                        OverlayFn overlay,
                        void *user)
    {
        if (!g_glContext)
        {
            return;
        }
#if defined(__EMSCRIPTEN__)
        // glTexture names a texture of the GS thread's own context, which this one cannot see. That thread posts each
        // frame to the page, which shows it on its own canvas (#screen, index.html) under this window's canvas as it
        // arrives, without a GL call. Here: tell the page where the picture goes when that changes, and draw the
        // debug UI on a transparent window, only while it shows something.
        (void)glTexture;
        (void)srcX;
        (void)srcY;
        (void)flipY;
        int outW = 0;
        int outH = 0;
        drawableSize(outW, outH);
        if (outW > 0 && outH > 0)
        {
            const float srcW = static_cast<float>(std::clamp<uint32_t>(srcWidth, 1u, std::max(1u, texWidth)));
            const float srcH = static_cast<float>(std::clamp<uint32_t>(srcHeight, 1u, std::max(1u, texHeight)));
            int dstW = outW;
            int dstH = outH;
            fitPicture(srcW, srcH, outW, outH, dstW, dstH);
            static int s_placed[6] = {-1, -1, -1, -1, -1, -1};
            const int place[6] = {(outW - dstW) / 2, (outH - dstH) / 2, dstW, dstH, outW * 4 + outH * 8192, g_smooth ? 1 : 0};
            if (std::memcmp(place, s_placed, sizeof(place)) != 0)
            {
                std::memcpy(s_placed, place, sizeof(place));
                MAIN_THREAD_ASYNC_EM_ASM({ if (Module.ps2xPlaceScreen) Module.ps2xPlaceScreen($0, $1, $2, $3, $4); },
                                         static_cast<double>(place[0]) / outW, static_cast<double>(place[1]) / outH,
                                         static_cast<double>(dstW) / outW, static_cast<double>(dstH) / outH, place[5]);
            }
        }
        static bool s_overlayShown = true; // clear once at the start
        g_webOverlayOnly = true;
        g_webOverlayDrew = false;
        if (overlay)
            overlay(user);
        const bool drew = g_webOverlayDrew;
        if (drew || s_overlayShown || g_webWindowHasPicture)
        {
            if (!drew)
                sdl3::prepareOverlayOnlyTarget(); // the overlay went away: leave the window transparent
            SDL_GL_SwapWindow(g_window);
            emscripten_webgl_commit_frame();
        }
        g_webOverlayOnly = false;
        g_webWindowHasPicture = false;
        s_overlayShown = drew;
#else
        blitTexture(glTexture, texWidth, texHeight, srcX, srcY, srcWidth, srcHeight, flipY);
        finishFrame(overlay, user);
#endif
    }

    bool writePng(const char *path, const uint8_t *rgba, int width, int height)
    {
        return stbi_write_png(path, width, height, 4, rgba, width * 4) != 0;
    }

    bool keyDown(Key key)
    {
        const auto bit = static_cast<uint32_t>(key);
        return bit < 32u && (g_keyBits.load(std::memory_order_relaxed) & (1u << bit)) != 0u;
    }

    bool keyPressed(Key key)
    {
        const auto bit = static_cast<uint32_t>(key);
        return bit < 32u && (g_pressedBits & (1u << bit)) != 0u;
    }

    bool gamepadAvailable(int index)
    {
        return index >= 0 && index < kMaxGamepads && g_pads[index].present.load(std::memory_order_relaxed);
    }

    bool gamepadButtonDown(int index, PadButton button)
    {
        return gamepadAvailable(index) &&
               (g_pads[index].buttons.load(std::memory_order_relaxed) & (1u << static_cast<uint32_t>(button))) != 0u;
    }

    float gamepadAxis(int index, PadAxis axis)
    {
        if (!gamepadAvailable(index) || axis >= PadAxis::Count)
        {
            return 0.0f;
        }
        return g_pads[index].axes[static_cast<size_t>(axis)].load(std::memory_order_relaxed);
    }

    bool audioReady() { return g_audioDevice != 0u; }

    SoundHandle playPcm16(const int16_t *samples, size_t frames, int sampleRate, int channels, float pitch, float volume)
    {
        if (g_audioDevice == 0u || !samples || frames == 0u || channels < 1 || channels > 2 || sampleRate <= 0)
        {
            return 0u;
        }
        const SDL_AudioSpec spec{SDL_AUDIO_S16, channels, sampleRate};
        SDL_AudioStream *stream = SDL_CreateAudioStream(&spec, nullptr);
        if (!stream)
        {
            return 0u;
        }
        SDL_SetAudioStreamFrequencyRatio(stream, std::clamp(pitch, 0.01f, 100.0f));
        SDL_SetAudioStreamGain(stream, std::max(volume, 0.0f));
        const int bytes = static_cast<int>(frames * static_cast<size_t>(channels) * sizeof(int16_t));
        if (!SDL_PutAudioStreamData(stream, samples, bytes) || !SDL_FlushAudioStream(stream) ||
            !SDL_BindAudioStream(g_audioDevice, stream))
        {
            SDL_DestroyAudioStream(stream);
            return 0u;
        }

        std::lock_guard lock(g_soundMutex);
        for (auto it = g_sounds.begin(); it != g_sounds.end();)
        {
            if (!streamPlaying(it->second))
            {
                SDL_DestroyAudioStream(it->second);
                it = g_sounds.erase(it);
            }
            else
            {
                ++it;
            }
        }
        SoundHandle handle = g_nextSound++;
        if (handle == 0u) // skip 0 (failure value) on wrap-around
        {
            handle = g_nextSound++;
        }
        g_sounds.emplace(handle, stream);
        return handle;
    }

    bool soundPlaying(SoundHandle handle)
    {
        std::lock_guard lock(g_soundMutex);
        const auto it = g_sounds.find(handle);
        return it != g_sounds.end() && streamPlaying(it->second);
    }

    void streamPcm16(const int16_t *stereo, size_t frames)
    {
        // PS2X_SPU_WAV=path also writes the stream to a WAV file (header sizes patched as it grows).
        static FILE *wav = [] {
            const char *path = std::getenv("PS2X_SPU_WAV");
            FILE *f = path && *path ? std::fopen(path, "wb") : nullptr;
            if (f)
            {
                const uint8_t header[44] = {'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' ', 16, 0, 0, 0, 1, 0, 2, 0,
                                            0x80, 0xBB, 0, 0, 0x00, 0xEE, 0x02, 0, 4, 0, 16, 0, 'd', 'a', 't', 'a', 0, 0, 0, 0};
                std::fwrite(header, 1, sizeof(header), f);
            }
            return f;
        }();
        static uint32_t wavBytes = 0;
        if (wav && frames)
        {
            std::fwrite(stereo, 4, frames, wav);
            wavBytes += static_cast<uint32_t>(frames * 4u);
            const uint32_t riff = wavBytes + 36u;
            const long end = std::ftell(wav);
            std::fseek(wav, 4, SEEK_SET);
            std::fwrite(&riff, 4, 1, wav);
            std::fseek(wav, 40, SEEK_SET);
            std::fwrite(&wavBytes, 4, 1, wav);
            std::fseek(wav, end, SEEK_SET);
            std::fflush(wav);
        }
        if (g_audioDevice == 0u || !stereo || frames == 0u)
            return;
        static SDL_AudioStream *stream = [] {
            const SDL_AudioSpec spec{SDL_AUDIO_S16, 2, 48000};
            SDL_AudioStream *s = SDL_CreateAudioStream(&spec, nullptr);
            if (s && !SDL_BindAudioStream(g_audioDevice, s))
            {
                SDL_DestroyAudioStream(s);
                s = nullptr;
            }
            return s;
        }();
        if (!stream)
            return;
        // The IOP clock is not wall time: keep at most ~150 ms queued so latency cannot build up.
        const int queued = SDL_GetAudioStreamQueued(stream);
        if (queued > 48000 * 4 * 15 / 100)
            return;
        // Ran dry (start-up, a slow stretch): 40 ms of silence first, so data arriving in vblank-sized steps (16.7 ms)
        // does not underrun again between two of them.
        if (queued == 0)
        {
            static const std::vector<int16_t> s_silence(48000 * 2 * 40 / 1000, 0);
            SDL_PutAudioStreamData(stream, s_silence.data(), static_cast<int>(s_silence.size() * sizeof(int16_t)));
        }
        SDL_PutAudioStreamData(stream, stereo, static_cast<int>(frames * 4u));
    }

    void stopSound(SoundHandle handle)
    {
        std::lock_guard lock(g_soundMutex);
        const auto it = g_sounds.find(handle);
        if (it == g_sounds.end())
        {
            return;
        }
        SDL_DestroyAudioStream(it->second);
        g_sounds.erase(it);
    }

    void applyDisplay(const DisplaySettings &s)
    {
        g_scaling = s.scaling;
        g_smooth = s.smooth;
        if (!g_window)
            return;
        if (g_vsync != s.vsync)
        {
            g_vsync = SDL_GL_SetSwapInterval(s.vsync ? 1 : 0) && s.vsync;
            g_nextFrameNs = SDL_GetTicksNS();
        }
        if (s.mode == WindowMode::Windowed)
        {
            SDL_SetWindowFullscreen(g_window, false);
            int w = 0, h = 0;
            SDL_GetWindowSize(g_window, &w, &h);
            if (s.windowWidth > 0 && s.windowHeight > 0 && (w != s.windowWidth || h != s.windowHeight))
            {
                SDL_SetWindowSize(g_window, s.windowWidth, s.windowHeight);
                SDL_SetWindowPosition(g_window, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
            }
        }
        else
        {
            SDL_DisplayMode mode{};
            bool exclusive = false;
            if (s.mode == WindowMode::Fullscreen)
            {
                const SDL_DisplayID display = SDL_GetDisplayForWindow(g_window);
                const SDL_DisplayMode *desktop = SDL_GetDesktopDisplayMode(display);
                const int w = s.fullscreenWidth > 0 ? s.fullscreenWidth : (desktop ? desktop->w : 0);
                const int h = s.fullscreenHeight > 0 ? s.fullscreenHeight : (desktop ? desktop->h : 0);
                exclusive = w > 0 && h > 0 &&
                            SDL_GetClosestFullscreenDisplayMode(display, w, h, static_cast<float>(s.fullscreenRefresh), true, &mode);
            }
            SDL_SetWindowFullscreenMode(g_window, exclusive ? &mode : nullptr);
            SDL_SetWindowFullscreen(g_window, true);
        }
        SDL_SyncWindow(g_window);
    }

    void setMasterVolume(float volume)
    {
        if (g_audioDevice != 0u)
            SDL_SetAudioDeviceGain(g_audioDevice, std::clamp(volume, 0.0f, 1.0f));
    }

    void setKeyBinding(Key key, int scancode)
    {
        const auto i = static_cast<size_t>(key);
        if (i < g_scancodes.size())
            g_scancodes[i] = scancode < 0 || scancode >= SDL_SCANCODE_COUNT ? kDefaultScancodes[i] : static_cast<SDL_Scancode>(scancode);
    }

    int keyBinding(Key key)
    {
        const auto i = static_cast<size_t>(key);
        return i < g_scancodes.size() ? static_cast<int>(g_scancodes[i]) : -1;
    }

    void setPadBinding(PadButton button, int code)
    {
        const auto i = static_cast<size_t>(button);
        if (i < g_padCodes.size())
            g_padCodes[i] = code < 0 ? kDefaultPadCodes[i] : code;
    }

    int padBinding(PadButton button)
    {
        const auto i = static_cast<size_t>(button);
        return i < g_padCodes.size() ? g_padCodes[i] : -1;
    }

    void setStickDeadzone(float deadzone) { g_deadzone = std::clamp(deadzone, 0.0f, 0.9f); }
    void setGameInputBlocked(bool blocked) { g_inputBlocked = blocked; }

    bool optionsHotkeyPressed()
    {
        const bool pressed = g_optionsHotkey;
        g_optionsHotkey = false;
        return pressed;
    }

    bool fastForwardKeyDown()
    {
        const bool *keys = SDL_GetKeyboardState(nullptr);
        return (keys && keys[SDL_SCANCODE_GRAVE]) || sdl3::touch::fastForwardHeld();
    }

    namespace sdl3
    {
        int stateSlot() { return g_stateSlot; }
        void setStateSlot(int slot)
        {
            g_stateSlot = std::clamp(slot, 1, 9);
            showStateTitle("");
        }
    }

    void noteVideoFrame() { sdl3::touch::noteVideoFrame(); }
    void setStoryScene(bool on) { sdl3::touch::setStoryScene(on); }

    bool fastForwardKeyPressed()
    {
        const bool pressed = g_fastForwardPressed;
        g_fastForwardPressed = false;
        return pressed;
    }

    bool leaveFullscreenPressed()
    {
        const bool pressed = g_leaveFullscreen;
        g_leaveFullscreen = false;
        return pressed;
    }

    void showErrorDialog(const char *title, const char *message)
    {
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, title, message, g_window);
    }
}
