// In-game options overlay for the SDL3 host (runtime/ps2_options_ui.h).
//
// Every change applies at once where the host can (window mode, vsync, scaling, volume, bindings) and is written to
// the settings file when the overlay closes. Renderer, internal resolution and language are read at start-up, so the
// overlay says when a restart is needed.
#include "runtime/ps2_options_ui.h"
#include "runtime/ps2_pacing.h"
#include "runtime/ps2_settings.h"
#include "runtime/ps2_savestate.h"
#include "ps2_host_backend.h"
#include "host_sdl3_internal.h"
#include "host_sdl3_touch.h"

#include "imgui.h"

#include <SDL3/SDL.h>
#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#endif

#include <algorithm>
#include <filesystem>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <atomic>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <tlhelp32.h>
#elif defined(__linux__)
#include <dirent.h>
#include <unistd.h>
#endif

namespace ps2x::vblatch
{
    extern std::atomic<uint64_t> g_skipped; // ps2_runtime.cpp: vertical blanks whose picture was skipped
}

namespace ps2x::perf
{
    extern std::atomic<uint64_t> latchWaitNs, latchWaitMaxNs, presentWaitNs, hostLockWaitMaxNs, hostLockHoldMaxNs; // gs_gpu_backend.cpp
    extern std::atomic<uint64_t> ringFullNs, gsIdleNs, webFramesShown; // gs_gpu_backend.cpp
    extern std::atomic<uint64_t> eeIdleNs;             // EeScheduler.cpp
    extern std::atomic<uint64_t> loopWaitMaxNs, loopBeginMaxNs, loopReadMaxNs, loopPresentMaxNs; // ps2_runtime.cpp
}

namespace ps2x::options
{
    namespace
    {
        using host::Key;
        using host::PadButton;
        using settings::Settings;

        struct KeySlot
        {
            const char *id;    // settings key "keys.<id>"
            const char *label; // shown
            Key key;
        };
        // The keyboard slots the pad reads (ps2_pad.cpp). Space / Escape / keypad 0 and 1 stay as fixed extras.
        constexpr KeySlot kKeySlots[] = {
            {"cross", "Cross", Key::X},          {"circle", "Circle", Key::C},
            {"square", "Square", Key::Z},        {"triangle", "Triangle", Key::V},
            {"l1", "L1", Key::Q},                {"r1", "R1", Key::E},
            {"l2", "L2", Key::LeftShift},        {"r2", "R2", Key::RightShift},
            {"start", "Start", Key::Enter},      {"select", "Select", Key::Tab},
            {"up", "D-pad up", Key::Up},         {"down", "D-pad down", Key::Down},
            {"left", "D-pad left", Key::Left},   {"right", "D-pad right", Key::Right},
            {"lstick_up", "Left stick up", Key::W},     {"lstick_down", "Left stick down", Key::S},
            {"lstick_left", "Left stick left", Key::A}, {"lstick_right", "Left stick right", Key::D},
            {"rstick_up", "Right stick up", Key::I},     {"rstick_down", "Right stick down", Key::K},
            {"rstick_left", "Right stick left", Key::J}, {"rstick_right", "Right stick right", Key::L},
        };

        struct PadSlot
        {
            const char *id;
            const char *label;
            PadButton button;
        };
        constexpr PadSlot kPadSlots[] = {
            {"cross", "Cross", PadButton::South},     {"circle", "Circle", PadButton::East},
            {"square", "Square", PadButton::West},    {"triangle", "Triangle", PadButton::North},
            {"l1", "L1", PadButton::L1},              {"r1", "R1", PadButton::R1},
            {"l2", "L2", PadButton::L2},              {"r2", "R2", PadButton::R2},
            {"l3", "L3", PadButton::L3},              {"r3", "R3", PadButton::R3},
            {"start", "Start", PadButton::Start},     {"select", "Select", PadButton::Select},
            {"up", "D-pad up", PadButton::DpadUp},    {"down", "D-pad down", PadButton::DpadDown},
            {"left", "D-pad left", PadButton::DpadLeft}, {"right", "D-pad right", PadButton::DpadRight},
        };

        constexpr const char *kModeIds[] = {"windowed", "borderless", "fullscreen"};
        constexpr const char *kModeLabels[] = {"Windowed", "Borderless fullscreen", "Exclusive fullscreen"};
        constexpr const char *kScalingIds[] = {"4:3", "source", "integer", "stretch"};
        constexpr const char *kScalingLabels[] = {"4:3 (as on a TV)", "Source pixels (640x448)", "4:3, whole multiples only", "Stretch to window"};
        constexpr const char *kRendererIds[] = {"gpu", "cpu"};
        constexpr const char *kRendererLabels[] = {"GPU (OpenGL ES 3)", "CPU (software, slow)"};
        constexpr const char *kFogIds[] = {"auto", "high", "low"};
        constexpr const char *kFogLabels[] = {"Auto (high)", "High (as on the PS2)", "Low (fog at native resolution)"};

        bool g_visible = false;
        bool g_dirty = false;
        bool g_wasVisible = false;
        int g_capturing = -1; // index into kKeySlots, or 100 + index into kPadSlots
        int g_captureEndFrame = -1; // the frame a capture ended in (its Escape must not also close the overlay)
        // Values the running game started with, to tell when a restart is needed.
        std::string g_startRenderer, g_startLanguage;
        int g_startScale = 1;
        std::string g_startFog = "auto";
        std::string g_startWide = "0"; // PS2X_WIDESCREEN at start: 0, 1 (16:9) or fit

        template <size_t N>
        int indexOf(const char *const (&ids)[N], const std::string &v, int fallback)
        {
            for (size_t i = 0; i < N; ++i)
                if (v == ids[i])
                    return static_cast<int>(i);
            return fallback;
        }

        std::string padCodeName(int code)
        {
            if (code == host::sdl3::kPadCodeLeftTrigger)
                return "lefttrigger";
            if (code == host::sdl3::kPadCodeRightTrigger)
                return "righttrigger";
            const char *n = code >= 0 ? SDL_GetGamepadStringForButton(static_cast<SDL_GamepadButton>(code)) : nullptr;
            return n ? n : "";
        }

        int padCodeFromName(const std::string &name)
        {
            if (name == "lefttrigger")
                return host::sdl3::kPadCodeLeftTrigger;
            if (name == "righttrigger")
                return host::sdl3::kPadCodeRightTrigger;
            const SDL_GamepadButton b = SDL_GetGamepadButtonFromString(name.c_str());
            return b == SDL_GAMEPAD_BUTTON_INVALID ? -1 : static_cast<int>(b);
        }

        std::string padCodeLabel(int code)
        {
            switch (code)
            {
            case host::sdl3::kPadCodeLeftTrigger: return "Left trigger";
            case host::sdl3::kPadCodeRightTrigger: return "Right trigger";
            case SDL_GAMEPAD_BUTTON_SOUTH: return "South (A / Cross)";
            case SDL_GAMEPAD_BUTTON_EAST: return "East (B / Circle)";
            case SDL_GAMEPAD_BUTTON_WEST: return "West (X / Square)";
            case SDL_GAMEPAD_BUTTON_NORTH: return "North (Y / Triangle)";
            case SDL_GAMEPAD_BUTTON_LEFT_SHOULDER: return "Left shoulder";
            case SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER: return "Right shoulder";
            case SDL_GAMEPAD_BUTTON_LEFT_STICK: return "Left stick press";
            case SDL_GAMEPAD_BUTTON_RIGHT_STICK: return "Right stick press";
            case SDL_GAMEPAD_BUTTON_BACK: return "Back / Select";
            case SDL_GAMEPAD_BUTTON_START: return "Start";
            case SDL_GAMEPAD_BUTTON_DPAD_UP: return "D-pad up";
            case SDL_GAMEPAD_BUTTON_DPAD_DOWN: return "D-pad down";
            case SDL_GAMEPAD_BUTTON_DPAD_LEFT: return "D-pad left";
            case SDL_GAMEPAD_BUTTON_DPAD_RIGHT: return "D-pad right";
            default: break;
            }
            const std::string n = padCodeName(code);
            return n.empty() ? "(none)" : n;
        }

        host::DisplaySettings displayFrom(const Settings &s)
        {
            host::DisplaySettings d;
            d.mode = static_cast<host::WindowMode>(indexOf(kModeIds, s.get("display.mode"), 0));
            d.windowWidth = std::max(320, s.getInt("display.window_width", 1280));
            d.windowHeight = std::max(240, s.getInt("display.window_height", 960));
            d.fullscreenWidth = s.getInt("display.fullscreen_width", 0);
            d.fullscreenHeight = s.getInt("display.fullscreen_height", 0);
            d.fullscreenRefresh = s.getInt("display.fullscreen_refresh", 0);
            d.vsync = s.getBool("display.vsync", true);
            d.scaling = static_cast<host::Scaling>(indexOf(kScalingIds, s.get("display.scaling"), 0));
            d.smooth = s.getBool("display.smooth", true);
            return d;
        }

        void applyAudio(const Settings &s)
        {
            const float v = std::clamp(s.getInt("audio.volume", 100), 0, 100) / 100.0f;
            host::setMasterVolume(s.getBool("audio.mute", false) ? 0.0f : v);
        }

        void applyInput(const Settings &s)
        {
            for (const KeySlot &k : kKeySlots)
            {
                const std::string name = s.get(std::string("keys.") + k.id);
                const SDL_Scancode sc = name.empty() ? SDL_SCANCODE_UNKNOWN : SDL_GetScancodeFromName(name.c_str());
                host::setKeyBinding(k.key, sc == SDL_SCANCODE_UNKNOWN ? -1 : static_cast<int>(sc));
            }
            for (const PadSlot &p : kPadSlots)
                host::setPadBinding(p.button, padCodeFromName(s.get(std::string("pad.") + p.id)));
            host::setStickDeadzone(std::clamp(s.getInt("input.deadzone", 15), 0, 90) / 100.0f);
        }

        void applyAll(const Settings &s)
        {
            host::applyDisplay(displayFrom(s));
            applyAudio(s);
            applyInput(s);
        }

        std::string currentLanguage()
        {
            const char *env = std::getenv("PS2X_LANG");
            return env && *env ? env : "ja";
        }

        // Where the game looks for translations: PS2X_LANG_DIR, else "lang" next to the disc folder (sfc_fs_bind.cpp).
        std::filesystem::path languageDir()
        {
            if (const char *d = std::getenv("PS2X_LANG_DIR"); d && *d)
                return d;
            const std::string disc = settings::global().get("game.disc_dir");
            return disc.empty() ? std::filesystem::path() : settings::pathFromUtf8(disc).parent_path() / "lang";
        }

        bool g_fastForwardOn = false; // fast-forward switched on (toggle mode, the Game tab or PS2X_FAST_FORWARD)
        int g_fastForwardEnvSpeed = 0; // PS2X_FAST_FORWARD

        bool combo(const char *label, int &index, const char *const *items, int count)
        {
            return ImGui::Combo(label, &index, items, count);
        }

        void drawDisplay(Settings &s)
        {
            int mode = indexOf(kModeIds, s.get("display.mode"), 0);
            if (combo("Window mode", mode, kModeLabels, 3))
            {
                s.set("display.mode", kModeIds[mode]);
                g_dirty = true;
            }

            if (mode == 0)
            {
                static const int kSizes[][2] = {{640, 480}, {960, 720}, {1280, 960}, {1440, 1080}, {1600, 1200}, {1280, 720}, {1920, 1080}, {2560, 1440}};
                const int w = s.getInt("display.window_width", 1280), h = s.getInt("display.window_height", 960);
                char current[32];
                std::snprintf(current, sizeof(current), "%d x %d", w, h);
                if (ImGui::BeginCombo("Window size", current))
                {
                    for (const auto &sz : kSizes)
                    {
                        char label[32];
                        std::snprintf(label, sizeof(label), "%d x %d", sz[0], sz[1]);
                        if (ImGui::Selectable(label, sz[0] == w && sz[1] == h))
                        {
                            s.setInt("display.window_width", sz[0]);
                            s.setInt("display.window_height", sz[1]);
                            g_dirty = true;
                        }
                    }
                    ImGui::EndCombo();
                }
            }
            else if (mode == 2)
            {
                SDL_Window *win = host::sdl3::window();
                const SDL_DisplayID display = win ? SDL_GetDisplayForWindow(win) : 0;
                int count = 0;
                SDL_DisplayMode **modes = display ? SDL_GetFullscreenDisplayModes(display, &count) : nullptr;
                const int w = s.getInt("display.fullscreen_width", 0), h = s.getInt("display.fullscreen_height", 0);
                const int hz = s.getInt("display.fullscreen_refresh", 0);
                char current[48];
                if (w > 0 && h > 0)
                    std::snprintf(current, sizeof(current), "%d x %d @ %d Hz", w, h, hz);
                else
                    std::snprintf(current, sizeof(current), "Desktop resolution");
                if (ImGui::BeginCombo("Resolution", current))
                {
                    if (ImGui::Selectable("Desktop resolution", w <= 0))
                    {
                        s.setInt("display.fullscreen_width", 0);
                        s.setInt("display.fullscreen_height", 0);
                        s.setInt("display.fullscreen_refresh", 0);
                        g_dirty = true;
                    }
                    for (int i = 0; i < count; ++i)
                    {
                        const SDL_DisplayMode *m = modes[i];
                        const int r = static_cast<int>(m->refresh_rate + 0.5f);
                        char label[48];
                        std::snprintf(label, sizeof(label), "%d x %d @ %d Hz##%d", m->w, m->h, r, i);
                        if (ImGui::Selectable(label, m->w == w && m->h == h && r == hz))
                        {
                            s.setInt("display.fullscreen_width", m->w);
                            s.setInt("display.fullscreen_height", m->h);
                            s.setInt("display.fullscreen_refresh", r);
                            g_dirty = true;
                        }
                    }
                    ImGui::EndCombo();
                }
                SDL_free(modes);
            }

            int scaling = indexOf(kScalingIds, s.get("display.scaling"), 0);
            if (combo("Picture shape", scaling, kScalingLabels, 4))
            {
                s.set("display.scaling", kScalingIds[scaling]);
                g_dirty = true;
            }
            bool smooth = s.getBool("display.smooth", true);
            if (ImGui::Checkbox("Smooth scaling (bilinear)", &smooth))
            {
                s.setBool("display.smooth", smooth);
                g_dirty = true;
            }
            bool vsync = s.getBool("display.vsync", true);
            if (ImGui::Checkbox("Vertical sync", &vsync))
            {
                s.setBool("display.vsync", vsync);
                g_dirty = true;
            }
            bool showFps = s.getBool("display.show_fps", false);
            if (ImGui::Checkbox("Show frame rate", &showFps))
            {
                s.setBool("display.show_fps", showFps);
                g_dirty = true;
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Top left: pictures the game draws per second, and its speed (100%% = full speed)");

            ImGui::SeparatorText("Rendering (applies after a restart)");
#if defined(__EMSCRIPTEN__)
            // The web page picks the renderer (?gs=cpu for the CPU one), not this setting.
            const char *gsEnv = std::getenv("PS2X_GS");
            int renderer = gsEnv && std::strcmp(gsEnv, "cpu") == 0 ? 1 : 0;
            ImGui::TextDisabled(renderer == 0 ? "Renderer: GPU (WebGL 2); add ?gs=cpu to the page address for the CPU one"
                                              : "Renderer: CPU (?gs=cpu in the page address)");
#else
            int renderer = indexOf(kRendererIds, s.get("display.renderer", "gpu"), 0);
            if (combo("Renderer", renderer, kRendererLabels, 2))
            {
                s.set("display.renderer", kRendererIds[renderer]);
                g_dirty = true;
            }
#endif
            int scale = std::clamp(s.getInt("display.render_scale", 1), 1, 4);
            if (renderer == 0 && ImGui::SliderInt("Internal resolution", &scale, 1, 4, "%dx native"))
            {
                s.setInt("display.render_scale", scale);
                g_dirty = true;
            }
            int fog = indexOf(kFogIds, s.get("display.fog_quality", "auto"), 0);
            if (renderer == 0 && combo("Fog and glow quality", fog, kFogLabels, 3))
            {
                s.set("display.fog_quality", kFogIds[fog]);
                g_dirty = true;
            }
            if (renderer == 0 && ImGui::IsItemHovered())
                ImGui::SetTooltip("High dithers fog and glow layers like the PS2.\n"
                                  "Low draws heavy fog layers at native resolution (softer fog, much faster above 1x\n"
                                  "on integrated GPUs) and drops their dither; the rest keeps the internal resolution.");
            static const char *const kWideLabels[] = {"Off (4:3)", "16:9", "Fit screen"};
            static const char *const kWideIds[] = {"off", "16:9", "fit"};
            int wide = !s.getBool("display.widescreen", false) ? 0 : s.get("display.widescreen_shape", "16:9") == "fit" ? 2 : 1;
            if (combo("Widescreen", wide, kWideLabels, 3))
            {
                s.setBool("display.widescreen", wide != 0);
                if (wide != 0)
                    s.set("display.widescreen_shape", kWideIds[wide]);
                g_dirty = true;
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Wider 3D view, not stretched; menus and text keep their 4:3 shape in the middle. Movies and 2D\n"
                                  "screens stay 4:3. Fit screen matches the screen's shape (phones: up to 21:9).\n"
                                  "Best with an internal resolution of 2x or more.");
        }

        // The runtime switches (settings::switches()): one checkbox each, by group. All of them apply after a restart.
        bool switchesChanged(const Settings &s)
        {
            for (const settings::Switch &w : settings::switches())
                if (!settings::switchFromOutside(w) && settings::switchValue(s, w) != settings::switchRunning(w))
                    return true;
            return false;
        }

        void drawPerformance(Settings &s)
        {
            ImGui::TextDisabled("These apply after a restart%s.",
#if defined(__EMSCRIPTEN__)
                                " (the page reloads)"
#else
                                ""
#endif
            );
            const char *group = nullptr;
            for (const settings::Switch &w : settings::switches())
            {
                if (!group || std::strcmp(group, w.group) != 0)
                {
                    group = w.group;
                    ImGui::SeparatorText(group);
                }
                const bool outside = settings::switchFromOutside(w);
                const settings::Switch *needs = nullptr;
                if (w.needs)
                    for (const settings::Switch &o : settings::switches())
                        if (std::strcmp(o.env, w.needs) == 0)
                            needs = &o;
                const bool blocked = needs && !settings::switchValue(s, *needs);
                bool on = outside ? settings::switchRunning(w) : settings::switchValue(s, w);
                ImGui::BeginDisabled(outside || blocked);
                if (ImGui::Checkbox(w.label, &on))
                {
                    if (on == settings::switchDefault(w))
                        s.erase(std::string("switches.") + w.env); // back to the default: follow it if it changes
                    else
                        s.setBool(std::string("switches.") + w.env, on);
                    g_dirty = true;
                }
                ImGui::EndDisabled();
                if (!outside && on != settings::switchRunning(w))
                {
                    ImGui::SameLine();
                    ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.3f, 1.0f), "(after restart)");
                }
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                {
                    std::string tip = w.tip;
                    tip += std::string("\n\n") + w.env + ", default " + (settings::switchDefault(w) ? "on" : "off") + ".";
                    if (outside)
#if defined(__EMSCRIPTEN__)
                        tip += "\nSet in the page address: remove it there to choose here.";
#else
                        tip += "\nSet on the command line or in the environment: that wins over this menu.";
#endif
                    if (blocked)
                        tip += std::string("\nNeeds \"") + needs->label + "\".";
                    ImGui::SetTooltip("%s", tip.c_str());
                }
            }
        }

        void drawAudio(Settings &s)
        {
            int volume = std::clamp(s.getInt("audio.volume", 100), 0, 100);
            if (ImGui::SliderInt("Volume", &volume, 0, 100, "%d%%"))
            {
                s.setInt("audio.volume", volume);
                g_dirty = true;
            }
            bool mute = s.getBool("audio.mute", false);
            if (ImGui::Checkbox("Mute", &mute))
            {
                s.setBool("audio.mute", mute);
                g_dirty = true;
            }
        }

        void bindingRow(const char *label, const std::string &shown, int captureId, const std::string &settingKey, Settings &s)
        {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::TextUnformatted(label);
            ImGui::TableNextColumn();
            ImGui::PushID(captureId);
            const bool waiting = g_capturing == captureId;
            const std::string text = waiting ? std::string("Press a key or button...") : shown;
            if (ImGui::Button(text.c_str(), ImVec2(-FLT_MIN, 0.0f)))
            {
                g_capturing = captureId;
                host::sdl3::armCapture();
            }
            ImGui::TableNextColumn();
            if (ImGui::SmallButton("Default"))
            {
                s.erase(settingKey);
                g_dirty = true;
                applyInput(s);
            }
            ImGui::PopID();
        }

        void syncVisibility(); // below: input blocking and saving when the overlay opens or closes

        void drawControls(Settings &s)
        {
            host::sdl3::Capture c;
            if (g_capturing >= 0 && host::sdl3::takeCapture(c))
            {
                if (g_capturing < 100 && c.kind == host::sdl3::Capture::Kind::Key && c.code != SDL_SCANCODE_ESCAPE &&
                    c.code != SDL_SCANCODE_F10)
                {
                    s.set(std::string("keys.") + kKeySlots[g_capturing].id, SDL_GetScancodeName(static_cast<SDL_Scancode>(c.code)));
                    g_dirty = true;
                }
                else if (g_capturing >= 100 && c.kind == host::sdl3::Capture::Kind::Pad && c.code != SDL_GAMEPAD_BUTTON_GUIDE)
                {
                    s.set(std::string("pad.") + kPadSlots[g_capturing - 100].id, padCodeName(c.code));
                    g_dirty = true;
                }
                // Anything else (Escape, the other device) cancels.
                g_capturing = -1;
                g_captureEndFrame = ImGui::GetFrameCount();
                applyInput(s);
            }

            int deadzone = std::clamp(s.getInt("input.deadzone", 15), 0, 90);
            if (ImGui::SliderInt("Stick dead zone", &deadzone, 0, 90, "%d%%"))
            {
                s.setInt("input.deadzone", deadzone);
                g_dirty = true;
                applyInput(s);
            }
            ImGui::TextDisabled("Click a binding, then press the new key or button. Escape cancels.");

            if (ImGui::BeginTabBar("controls"))
            {
                if (ImGui::BeginTabItem("Keyboard"))
                {
                    if (ImGui::BeginTable("keys", 3, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg))
                    {
                        for (size_t i = 0; i < std::size(kKeySlots); ++i)
                        {
                            const KeySlot &k = kKeySlots[i];
                            const char *name = SDL_GetScancodeName(static_cast<SDL_Scancode>(host::keyBinding(k.key)));
                            bindingRow(k.label, name && *name ? name : "(none)", static_cast<int>(i),
                                       std::string("keys.") + k.id, s);
                        }
                        ImGui::EndTable();
                    }
                    ImGui::TextDisabled("Also fixed: Space = Cross, Escape = Circle, keypad 0 = Square, keypad 1 = Triangle.");
                    ImGui::EndTabItem();
                }
                if (ImGui::BeginTabItem("Touch"))
                {
                    if (host::sdl3::touchui::drawSettings(s))
                        g_dirty = true;
                    if (host::sdl3::touch::editing())
                    {
                        g_visible = false; // the editor takes the screen; Done returns to the game
                        syncVisibility();
                    }
                    ImGui::EndTabItem();
                }
                if (ImGui::BeginTabItem("Controller"))
                {
                    if (!host::gamepadAvailable(0))
                        ImGui::TextDisabled("No controller connected.");
                    if (ImGui::BeginTable("pad", 3, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_RowBg))
                    {
                        for (size_t i = 0; i < std::size(kPadSlots); ++i)
                        {
                            const PadSlot &p = kPadSlots[i];
                            bindingRow(p.label, padCodeLabel(host::padBinding(p.button)), 100 + static_cast<int>(i),
                                       std::string("pad.") + p.id, s);
                        }
                        ImGui::EndTable();
                    }
                    ImGui::EndTabItem();
                }
                ImGui::EndTabBar();
            }
            if (ImGui::Button("Restore default controls"))
            {
                s.eraseSection("keys");
                s.eraseSection("pad");
                s.erase("input.deadzone");
                g_dirty = true;
                applyInput(s);
            }
        }

        void drawSpeed(Settings &s); // below, with the rest of fast-forward

        void drawGame(Settings &s)
        {
            drawSpeed(s);
            ImGui::SeparatorText("Language");
            const auto langs = settings::availableLanguages(languageDir());
            const std::string chosen = s.get("game.language", currentLanguage());
            std::string currentName = chosen;
            for (const auto &l : langs)
                if (l.code == chosen)
                    currentName = l.name;
            if (ImGui::BeginCombo("Language", currentName.c_str()))
            {
                for (const auto &l : langs)
                {
                    const std::string label = l.name + " (" + l.code + ")";
                    if (ImGui::Selectable(label.c_str(), l.code == chosen))
                    {
                        s.set("game.language", l.code);
                        g_dirty = true;
                    }
                }
                ImGui::EndCombo();
            }
            ImGui::TextDisabled("The game reads its text at start-up: a new language shows after a restart.");
            if (langs.size() == 1)
                ImGui::TextDisabled("No translations are installed; see lang/README.md to add one.");

            ImGui::SeparatorText("Files");
            ImGui::TextWrapped("Settings: %s", settings::settingsPath().string().c_str());
            const std::string disc = s.get("game.disc_dir");
            ImGui::TextWrapped("Game files: %s", disc.empty() ? "(given on the command line)" : disc.c_str());
        }

        // Save states for players without F5-F7 (phones): the slot, and Save / Load.
        void drawStates()
        {
            ImGui::SeparatorText("Save states");
            int slot = host::sdl3::stateSlot();
            ImGui::SetNextItemWidth(ImGui::GetFontSize() * 8.0f);
            if (ImGui::SliderInt("Slot", &slot, 1, 9))
                host::sdl3::setStateSlot(slot);
            ImGui::SameLine();
            const bool exists = std::filesystem::exists(ps2x::savestate::slotPath(slot));
            if (ImGui::Button("Save"))
            {
                ps2x::savestate::requestSave(ps2x::savestate::slotPath(slot));
                g_visible = false; // back to the game: the state is taken there
                syncVisibility();
            }
            ImGui::SameLine();
            ImGui::BeginDisabled(!exists);
            if (ImGui::Button("Load"))
            {
                ps2x::savestate::requestLoad(ps2x::savestate::slotPath(slot));
                g_visible = false;
                syncVisibility();
            }
            ImGui::EndDisabled();
            ImGui::TextDisabled(exists ? "Slot %d holds a state." : "Slot %d is empty.", slot);
            ImGui::TextDisabled("Keys: F5 saves, F7 loads, F6 picks the slot. Touch: show the save, load and slot\n"
                                "buttons in Controls > Touch > Edit layout.");
        }

        // The last save or load result, shown for a few seconds (phones have no window title to show it in).
        uint64_t g_stateSerial = 0u, g_stateShownUntilNs = 0u;
        std::string g_stateText;

        bool stateMessageActive()
        {
            const uint64_t serial = ps2x::savestate::messageSerial();
            const uint64_t now = SDL_GetTicksNS();
            if (serial != g_stateSerial)
            {
                const bool first = g_stateSerial == 0u && g_stateText.empty() && serial != 0u && now < 5'000'000'000ull;
                g_stateSerial = serial;
                g_stateText = ps2x::savestate::message();
                if (!first && !g_stateText.empty())
                    g_stateShownUntilNs = now + 3'000'000'000ull;
            }
            return now < g_stateShownUntilNs;
        }

        void drawStateMessage()
        {
            const ImGuiViewport *vp = ImGui::GetMainViewport();
            const float scale = std::clamp(std::min(vp->Size.x, vp->Size.y) / 720.0f, 1.0f, 3.0f);
            ImGui::PushFont(nullptr, 18.0f * scale);
            ImGui::SetNextWindowPos(ImVec2(vp->Pos.x + vp->Size.x * 0.5f, vp->Pos.y + 12.0f * scale), ImGuiCond_Always, ImVec2(0.5f, 0.0f));
            ImGui::SetNextWindowBgAlpha(0.7f);
            const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
                                           ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                                           ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoMove;
            if (ImGui::Begin("##statemessage", nullptr, flags))
                ImGui::Text("Slot %d: %s", host::sdl3::stateSlot(), g_stateText.c_str());
            ImGui::End();
            ImGui::PopFont();
        }

        void save()
        {
            if (!g_dirty)
                return;
            if (settings::saveGlobal())
                std::fprintf(stderr, "[options] saved %s\n", settings::settingsPath().string().c_str());
            else
                std::fprintf(stderr, "[options] could not write %s\n", settings::settingsPath().string().c_str());
            g_dirty = false;
        }
    }

    void applySaved()
    {
        const Settings &s = settings::global();
        // PS2X_FAST_FORWARD=2..4: start with fast-forward on at that speed (for tests; the setting is not changed).
        if (const char *ff = std::getenv("PS2X_FAST_FORWARD"); ff && std::atoi(ff) >= 2)
        {
            g_fastForwardOn = true;
            g_fastForwardEnvSpeed = std::clamp(std::atoi(ff), 2, 4);
        }
        g_startRenderer = std::getenv("PS2X_GS") ? std::getenv("PS2X_GS") : "cpu";
        g_startFog = std::getenv("PS2X_GS_LAYER_DITHER") ? std::string(std::getenv("PS2X_GS_LAYER_DITHER")) : std::string("auto");
        g_startFog = g_startFog == "1" ? "high" : g_startFog == "0" ? "low" : "auto";
        g_startScale = std::getenv("PS2X_GS_SCALE") ? std::clamp(std::atoi(std::getenv("PS2X_GS_SCALE")), 1, 4) : 1;
        g_startWide = std::getenv("PS2X_WIDESCREEN") ? std::getenv("PS2X_WIDESCREEN") : "0";
        if (g_startWide.empty())
            g_startWide = "0";
        g_startLanguage = currentLanguage();
        applyAll(s);
    }

    namespace
    {
        void syncVisibility()
        {
        if (g_visible != g_wasVisible)
        {
            g_wasVisible = g_visible;
            host::setGameInputBlocked(g_visible);
            ImGuiIO &io = ImGui::GetIO();
            if (g_visible)
                io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;
            else
            {
                io.ConfigFlags &= ~ImGuiConfigFlags_NavEnableGamepad;
                g_capturing = -1;
                host::sdl3::cancelCapture();
                save();
            }
        }
        }
    }

    namespace
    {
        // Frame rate: game pictures (display buffer changes) and vsyncs counted over half a second.
        struct FrameRate
        {
            uint64_t lastBuffer = ~0ull, lastVsync = 0u, startVsync = 0u, flips = 0u, startNs = 0u;
            float fps = 0.0f, speed = 0.0f;
            bool valid = false;
        } g_rate;

        bool showFps() { return settings::global().getBool("display.show_fps", false); }

        // Fast-forward: the ` key (left of 1) or the Game tab. "hold" runs fast while the key is down, "toggle"
        // switches it with each press. The on state of toggle mode is not saved: every start is at full speed.
        bool g_fastForwardActive = false;

        int fastForwardSpeed(const Settings &s)
        {
            return g_fastForwardEnvSpeed ? g_fastForwardEnvSpeed : std::clamp(s.getInt("game.fast_forward_speed", 3), 2, 4);
        }
        bool fastForwardHold(const Settings &s) { return s.get("game.fast_forward_key", "hold") != "toggle"; }

        void updateFastForward()
        {
            const Settings &s = settings::global();
            const bool pressed = host::fastForwardKeyPressed();
            if (fastForwardHold(s))
                g_fastForwardActive = g_fastForwardOn || host::fastForwardKeyDown();
            else
            {
                if (pressed)
                    g_fastForwardOn = !g_fastForwardOn;
                g_fastForwardActive = g_fastForwardOn;
            }
            ps2x::pacing::setNormalSpeedOnInput(s.getBool("game.fast_forward_normal_on_input", true));
            ps2x::pacing::setFastForward(g_fastForwardActive ? static_cast<uint32_t>(fastForwardSpeed(s)) : 1u);
        }

        void drawFastForward()
        {
            const ImGuiViewport *vp = ImGui::GetMainViewport();
            const float scale = std::clamp(vp->Size.y / 720.0f, 1.0f, 3.0f);
            ImGui::PushFont(nullptr, 16.0f * scale);
            ImGui::SetNextWindowPos(ImVec2(vp->Pos.x + vp->Size.x - 8.0f * scale, vp->Pos.y + 8.0f * scale), ImGuiCond_Always, ImVec2(1.0f, 0.0f));
            ImGui::SetNextWindowBgAlpha(0.55f);
            const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
                                           ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                                           ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoMove;
            if (ImGui::Begin("##fastforward", nullptr, flags))
            {
                const uint32_t now = ps2x::pacing::gameSpeed();
                if (now > 1u)
                    ImGui::Text(">> %ux", static_cast<unsigned>(now));
                else
                    ImGui::TextDisabled(">> %dx (1x while a button is held)", fastForwardSpeed(settings::global()));
            }
            ImGui::End();
            ImGui::PopFont();
        }

        void drawSpeed(Settings &s)
        {
            ImGui::SeparatorText("Speed");
            if (ImGui::Checkbox("Fast-forward", &g_fastForwardOn))
                updateFastForward();
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Or use the ` key (left of 1). Not saved: the game always starts at full speed.");
            static const char *const kSpeedLabels[] = {"2x", "3x", "4x"};
            int speed = fastForwardSpeed(s) - 2;
            if (combo("Fast-forward speed", speed, kSpeedLabels, 3))
            {
                s.setInt("game.fast_forward_speed", speed + 2);
                g_dirty = true;
            }
            static const char *const kKeyIds[] = {"hold", "toggle"};
            static const char *const kKeyLabels[] = {"Hold to fast-forward", "Press to switch on and off"};
            int key = fastForwardHold(s) ? 0 : 1;
            if (combo("` key", key, kKeyLabels, 2))
            {
                s.set("game.fast_forward_key", kKeyIds[key]);
                g_fastForwardOn = false;
                g_dirty = true;
            }
            bool normalOnInput = s.getBool("game.fast_forward_normal_on_input", true);
            if (ImGui::Checkbox("Full speed while a button is held", &normalOnInput))
            {
                s.setBool("game.fast_forward_normal_on_input", normalOnInput);
                g_dirty = true;
            }
            if (ImGui::IsItemHovered())
                ImGui::SetTooltip("Menus and the cursor move one step per press as usual; fast-forward resumes when you let go.");
            ImGui::TextDisabled("Speeds up the game's clock: movement, battles, text and music cues alike.");
        }

        [[maybe_unused]] void drawFrameRate()
        {
            const ImGuiViewport *vp = ImGui::GetMainViewport();
            const float scale = std::clamp(vp->Size.y / 720.0f, 1.0f, 3.0f);
            ImGui::PushFont(nullptr, 16.0f * scale);
            ImGui::SetNextWindowPos(ImVec2(vp->Pos.x + 8.0f * scale, vp->Pos.y + 8.0f * scale), ImGuiCond_Always);
            ImGui::SetNextWindowBgAlpha(0.55f);
            const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
                                           ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings |
                                           ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoMove;
            if (ImGui::Begin("##fps", nullptr, flags))
            {
                if (g_rate.valid)
                    ImGui::Text("%.0f FPS  %.0f%%", g_rate.fps, g_rate.speed);
                else
                    ImGui::TextUnformatted("-- FPS");
            }
            ImGui::End();
            ImGui::PopFont();
        }
    }

    namespace
    {
        // PS2X_PERF_LOG=1: once a second, the frame rate and the CPU time of the busiest threads ("GameThread" runs
        // the game, "GSThread" records and submits GL work, the main thread presents). A thread near 100% is the
        // limit even when the whole CPU looks idle.
        struct ThreadSample
        {
            std::string name;
            double seconds;
        };
        std::vector<std::pair<uint64_t, ThreadSample>> sampleThreads()
        {
            std::vector<std::pair<uint64_t, ThreadSample>> out;
#if defined(_WIN32)
            using GetThreadDescriptionFn = HRESULT(WINAPI *)(HANDLE, PWSTR *);
            static const auto getDescription = reinterpret_cast<GetThreadDescriptionFn>(
                reinterpret_cast<void *>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetThreadDescription")));
            const HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if (snap == INVALID_HANDLE_VALUE)
                return out;
            THREADENTRY32 te{};
            te.dwSize = sizeof(te);
            const DWORD pid = GetCurrentProcessId();
            for (BOOL ok = Thread32First(snap, &te); ok; ok = Thread32Next(snap, &te))
            {
                if (te.th32OwnerProcessID != pid)
                    continue;
                const HANDLE h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, te.th32ThreadID);
                if (!h)
                    continue;
                FILETIME c, e, k, u;
                if (GetThreadTimes(h, &c, &e, &k, &u))
                {
                    const uint64_t t = ((static_cast<uint64_t>(k.dwHighDateTime) << 32) | k.dwLowDateTime) +
                                       ((static_cast<uint64_t>(u.dwHighDateTime) << 32) | u.dwLowDateTime);
                    std::string name;
                    PWSTR desc = nullptr;
                    if (getDescription && SUCCEEDED(getDescription(h, &desc)) && desc)
                    {
                        for (const wchar_t *w = desc; *w; ++w)
                            name.push_back(*w < 128 ? static_cast<char>(*w) : '?');
                        LocalFree(desc);
                    }
                    out.push_back({te.th32ThreadID, {name, static_cast<double>(t) / 1.0e7}});
                }
                CloseHandle(h);
            }
            CloseHandle(snap);
#elif defined(__linux__)
            static const double tick = static_cast<double>(sysconf(_SC_CLK_TCK));
            if (DIR *d = opendir("/proc/self/task"))
            {
                while (const dirent *e = readdir(d))
                {
                    if (e->d_name[0] == '.')
                        continue;
                    const std::string base = std::string("/proc/self/task/") + e->d_name;
                    char buf[1024] = {};
                    FILE *f = std::fopen((base + "/stat").c_str(), "r");
                    if (!f)
                        continue;
                    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
                    std::fclose(f);
                    buf[n] = 0;
                    const char *close = std::strrchr(buf, ')');
                    if (!close)
                        continue;
                    unsigned long long ut = 0, st = 0;
                    // Fields after the name: state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime stime
                    if (std::sscanf(close + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %llu %llu", &ut, &st) != 2)
                        continue;
                    const char *open = std::strchr(buf, '(');
                    std::string name(open + 1, close);
                    out.push_back({std::strtoull(e->d_name, nullptr, 10), {name, static_cast<double>(ut + st) / tick}});
                }
                closedir(d);
            }
#endif
            return out;
        }

        struct PerfLog
        {
            uint64_t startNs = 0u, lastNs = 0u, lastVsync = 0u, lastBuffer = ~0ull, flips = 0u;
            // Window presents: count, longest gap between two, and presents that came two or more vblanks after the
            // one before (a game picture the window may never have shown).
            uint64_t presents = 0u, prevNs = 0u, maxGapNs = 0u, prevVsync = 0u, lateVsyncs = 0u;
            std::unordered_map<uint64_t, double> lastCpu;
        } g_perf;

        struct Busy
        {
            double pct;
            uint64_t id;
            std::string name;
        };

        void perfFrame(uint64_t displayBuffer, uint64_t vsyncTick, uint64_t now)
        {
            PerfLog &p = g_perf;
            ++p.presents;
            if (p.prevNs != 0u)
            {
                p.maxGapNs = std::max(p.maxGapNs, now - p.prevNs);
                if (vsyncTick >= p.prevVsync + 2u)
                    p.lateVsyncs += vsyncTick - p.prevVsync - 1u;
            }
            p.prevNs = now;
            p.prevVsync = vsyncTick;
            if (displayBuffer != p.lastBuffer)
            {
                ++p.flips;
                p.lastBuffer = displayBuffer;
            }
            if (p.lastNs == 0u)
            {
                p.startNs = p.lastNs = now;
                p.lastVsync = vsyncTick;
                p.flips = p.presents = p.maxGapNs = p.lateVsyncs = 0u;
                return;
            }
            if (now - p.lastNs < 1'000'000'000ull)
                return;
            const double seconds = static_cast<double>(now - p.lastNs) / 1.0e9;
            char head[560];
            std::snprintf(head, sizeof(head), "[perf] t=%.1f fps=%.1f speed=%.0f%% shown=%.1f gap=%.1fms missed=%llu skipped=%llu drawn=%llu gsWait=%.0fms(max %.1f) gsFull=%.0fms gsIdle=%.0f%% eeIdle=%.0f%% snapWait=%.0fms loopMax(wait/begin/read/present)=%.1f/%.1f/%.1f/%.1fms lockMax(wait/hold)=%.1f/%.1fms",
                          static_cast<double>(now - p.startNs) / 1.0e9, p.flips / seconds,
                          (vsyncTick - p.lastVsync) / seconds / 59.94 * 100.0, p.presents / seconds, p.maxGapNs / 1.0e6,
                          static_cast<unsigned long long>(p.lateVsyncs),
                          static_cast<unsigned long long>(ps2x::vblatch::g_skipped.exchange(0u)),
                          static_cast<unsigned long long>(ps2x::perf::webFramesShown.exchange(0u)), ps2x::perf::latchWaitNs.exchange(0u) / 1.0e6,
                          ps2x::perf::latchWaitMaxNs.exchange(0u) / 1.0e6, ps2x::perf::ringFullNs.exchange(0u) / 1.0e6,
                          ps2x::perf::gsIdleNs.exchange(0u) / 1.0e7 / seconds, ps2x::perf::eeIdleNs.exchange(0u) / 1.0e7 / seconds,
                          ps2x::perf::presentWaitNs.exchange(0u) / 1.0e6,
                          ps2x::perf::loopWaitMaxNs.exchange(0u) / 1.0e6, ps2x::perf::loopBeginMaxNs.exchange(0u) / 1.0e6,
                          ps2x::perf::loopReadMaxNs.exchange(0u) / 1.0e6, ps2x::perf::loopPresentMaxNs.exchange(0u) / 1.0e6,
                          ps2x::perf::hostLockWaitMaxNs.exchange(0u) / 1.0e6, ps2x::perf::hostLockHoldMaxNs.exchange(0u) / 1.0e6);
            // Thread CPU times on a thread of their own: listing threads costs Windows milliseconds, which on this (the
            // window's) thread would delay a picture every second.
            static std::atomic<bool> s_sampling{false};
            if (!s_sampling.exchange(true))
            {
                std::thread([line = std::string(head), seconds]
                {
                    std::vector<Busy> busy;
                    double total = 0.0;
                    std::unordered_map<uint64_t, double> cpu;
                    for (const auto &t : sampleThreads())
                    {
                        cpu[t.first] = t.second.seconds;
                        const auto it = g_perf.lastCpu.find(t.first);
                        const double used = t.second.seconds - (it != g_perf.lastCpu.end() ? it->second : 0.0);
                        total += used;
                        busy.push_back({100.0 * used / seconds, t.first, t.second.name});
                    }
                    const bool first = g_perf.lastCpu.empty();
                    g_perf.lastCpu.swap(cpu);
                    std::sort(busy.begin(), busy.end(), [](const Busy &a, const Busy &b) { return a.pct > b.pct; });
                    std::string threads;
                    char item[160];
                    for (size_t i = 0; !first && i < busy.size() && i < 6u && busy[i].pct >= 1.0; ++i)
                    {
                        std::snprintf(item, sizeof(item), " %s:%.0f%%",
                                      busy[i].name.empty() ? std::to_string(busy[i].id).c_str() : busy[i].name.c_str(), busy[i].pct);
                        threads += item;
                    }
                    std::fprintf(stderr, "%s cpu=%.0f%% threads:%s\n", line.c_str(), first ? 0.0 : 100.0 * total / seconds, threads.c_str());
                    s_sampling.store(false);
                }).detach();
            }
            p.lastNs = now;
            p.lastVsync = vsyncTick;
            p.flips = p.presents = p.maxGapNs = p.lateVsyncs = 0u;
        }
    }

    void noteFrame(uint64_t displayBuffer, uint64_t vsyncTick)
    {
        // Read on the first frame, after the settings file's [env] section has been applied.
        static const bool perfEnabled = std::getenv("PS2X_PERF_LOG") != nullptr;
        if (perfEnabled)
            perfFrame(displayBuffer, vsyncTick, SDL_GetTicksNS());
        const uint64_t now = SDL_GetTicksNS();
        if (g_rate.startNs == 0u || vsyncTick < g_rate.lastVsync)
        {
            g_rate = FrameRate{};
            g_rate.startNs = now;
            g_rate.startVsync = vsyncTick;
        }
        if (displayBuffer != g_rate.lastBuffer)
        {
            if (g_rate.lastBuffer != ~0ull)
                ++g_rate.flips;
            g_rate.lastBuffer = displayBuffer;
        }
        g_rate.lastVsync = vsyncTick;
        const uint64_t elapsed = now - g_rate.startNs;
        if (elapsed >= 500'000'000ull)
        {
            const double seconds = static_cast<double>(elapsed) / 1.0e9;
            g_rate.fps = static_cast<float>(g_rate.flips / seconds);
            g_rate.speed = static_cast<float>((vsyncTick - g_rate.startVsync) / seconds / 59.94 * 100.0);
            g_rate.valid = true;
            g_rate.flips = 0u;
            g_rate.startNs = now;
            g_rate.startVsync = vsyncTick;
        }
    }

    bool update()
    {
        if (host::optionsHotkeyPressed())
            g_visible = !g_visible;
        // Escape leaves fullscreen (with the overlay open it only closes the overlay).
        if (host::leaveFullscreenPressed() && !g_visible)
        {
            Settings &s = settings::global();
            s.set("display.mode", kModeIds[0]);
            host::applyDisplay(displayFrom(s));
            g_dirty = true;
            save();
        }
        syncVisibility();
        // The touch layout editor keeps the game's input off while controls are being moved.
        if (host::sdl3::touch::editing())
            host::setGameInputBlocked(true);
        updateFastForward();
#if defined(__EMSCRIPTEN__)
        // Web: the frame rate is page text (index.html, #fps). Drawing it with ImGui costs about twenty synchronous
        // GL calls to the browser's main thread every frame (the backend saves and restores GL state), which delayed
        // the game's pictures there.
        {
            static int s_posted = -1; // -1 nothing yet, 0 hidden, else the rate's serial
            static int s_serial = 0;
            static float s_fps = -1.0f, s_speed = -1.0f;
            const bool show = showFps();
            if (show && g_rate.valid && (g_rate.fps != s_fps || g_rate.speed != s_speed))
            {
                s_fps = g_rate.fps;
                s_speed = g_rate.speed;
                ++s_serial;
            }
            const int want = show ? std::max(s_serial, 1) : 0;
            if (want != s_posted)
            {
                s_posted = want;
                MAIN_THREAD_ASYNC_EM_ASM({ if (Module.ps2xFps) Module.ps2xFps($0, $1, $2); }, show ? 1 : 0,
                                         g_rate.valid ? g_rate.fps : -1.0f, g_rate.speed);
            }
        }
        return g_visible || g_fastForwardActive || host::sdl3::touch::visible() || stateMessageActive();
#else
        return g_visible || showFps() || g_fastForwardActive || host::sdl3::touch::visible() || stateMessageActive();
#endif
    }

    void draw()
    {
        // Touch controls: under the game's own overlays, hidden while the options are open.
        if (host::sdl3::touch::editing())
        {
            host::sdl3::touchui::draw();
            if (host::sdl3::touchui::drawEditor())
            {
                host::sdl3::touch::setEditing(false);
                host::setGameInputBlocked(g_visible);
                g_dirty = true;
                save();
            }
        }
        else if (!g_visible)
            host::sdl3::touchui::draw();
#if !defined(__EMSCRIPTEN__)
        if (showFps())
            drawFrameRate();
#endif
        if (g_fastForwardActive)
            drawFastForward();
        if (stateMessageActive())
            drawStateMessage();
        if (!g_visible)
            return;
        Settings &s = settings::global();
        const ImGuiViewport *vp = ImGui::GetMainViewport();
        const float scale = std::clamp(vp->Size.y / 720.0f, 1.0f, 3.0f);
        ImGui::PushFont(nullptr, 18.0f * scale);
        ImGui::SetNextWindowPos(ImVec2(vp->Pos.x + vp->Size.x * 0.5f, vp->Pos.y + vp->Size.y * 0.5f), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
        ImGui::SetNextWindowSize(ImVec2(std::min(vp->Size.x * 0.9f, 620.0f * scale), std::min(vp->Size.y * 0.9f, 560.0f * scale)), ImGuiCond_Always);
        bool open = true;
        if (ImGui::Begin("Options", &open, ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove))
        {
            const auto before = s.values();
            if (ImGui::BeginTabBar("options-tabs"))
            {
                if (ImGui::BeginTabItem("Display"))
                {
                    drawDisplay(s);
                    ImGui::EndTabItem();
                }
                if (ImGui::BeginTabItem("Audio"))
                {
                    drawAudio(s);
                    ImGui::EndTabItem();
                }
                if (ImGui::BeginTabItem("Controls"))
                {
                    drawControls(s);
                    ImGui::EndTabItem();
                }
                if (ImGui::BeginTabItem("Game"))
                {
                    drawGame(s);
                    drawStates();
                    ImGui::EndTabItem();
                }
                if (ImGui::BeginTabItem("Performance"))
                {
                    drawPerformance(s);
                    ImGui::EndTabItem();
                }
                ImGui::EndTabBar();
            }
            if (s.values() != before)
            {
                host::applyDisplay(displayFrom(s));
                applyAudio(s);
            }

            const bool restart = s.get("display.renderer", "gpu") != g_startRenderer ||
                                 (g_startRenderer == "gpu" && std::clamp(s.getInt("display.render_scale", 1), 1, 4) != g_startScale) ||
                                 (!s.getBool("display.widescreen", false) ? std::string("0")
                                  : s.get("display.widescreen_shape", "16:9") == "fit" ? std::string("fit") : std::string("1")) != g_startWide ||
                                 (g_startRenderer == "gpu" && s.get("display.fog_quality", "auto") != g_startFog) ||
                                 s.get("game.language", g_startLanguage) != g_startLanguage || switchesChanged(s);
            ImGui::Separator();
            if (restart)
            {
                ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.3f, 1.0f), "Restart the game to apply the renderer, resolution, fog quality, language or performance switches.");
                if (settings::canRestart())
                {
                    if (ImGui::Button("Restart now"))
                        settings::restartProcess();
                    if (ImGui::IsItemHovered())
                        ImGui::SetTooltip("Saves the settings and starts the game again from the beginning.\n"
                                          "Progress since your last save (or save state) is lost.");
                    ImGui::SameLine();
                }
            }
            if (ImGui::Button("Close (F10)"))
                open = false;
            if (g_capturing < 0 && g_captureEndFrame != ImGui::GetFrameCount() && ImGui::IsKeyPressed(ImGuiKey_Escape, false))
                open = false;
        }
        ImGui::End();
        ImGui::PopFont();
        if (!open)
        {
            g_visible = false;
            syncVisibility();
        }
    }
}
