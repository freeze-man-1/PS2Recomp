// On-screen touch controls: layout, fingers and pad state (host_sdl3_touch.h).
#include "host_sdl3_touch.h"
#include "ps2_host_backend.h"
#include "runtime/ps2_settings.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace ps2x::host::sdl3::touch
{
    namespace
    {
        constexpr Info kInfo[kCount] = {
            {"dpad", "D-pad", Shape::DPad},
            {"face", "Triangle / Circle / Cross / Square", Shape::Face},
            {"lstick", "Left stick", Shape::Stick},
            {"rstick", "Right stick", Shape::Stick},
            {"l1", "L1", Shape::Shoulder},
            {"l2", "L2", Shape::Shoulder},
            {"r1", "R1", Shape::Shoulder},
            {"r2", "R2", Shape::Shoulder},
            {"select", "Select", Shape::Pill},
            {"start", "Start", Shape::Pill},
            {"l3", "L3 (left stick press)", Shape::Round},
            {"r3", "R3 (right stick press)", Shape::Round},
            {"menu", "Options menu", Shape::Round},
            {"savestate", "Save state", Shape::Round},
            {"loadstate", "Load state", Shape::Round},
            {"fastforward", "Fast-forward", Shape::Round},
            {"stateslot", "State slot", Shape::Round},
        };

        // Defaults: {x, y, size, shown}. Landscape lays the pad over the picture, like holding a DualShock 2 with
        // the screen between the hands; portrait puts it in the space under the picture.
        constexpr Element kLandscape[kCount] = {
            {0.105f, 0.50f, 0.30f, true},  // dpad
            {0.895f, 0.50f, 0.34f, true},  // face
            {0.215f, 0.80f, 0.30f, true},  // lstick
            {0.785f, 0.80f, 0.26f, true},  // rstick
            {0.150f, 0.08f, 0.17f, true},  // l1
            {0.050f, 0.08f, 0.17f, true},  // l2
            {0.850f, 0.08f, 0.17f, true},  // r1
            {0.950f, 0.08f, 0.17f, true},  // r2
            {0.430f, 0.94f, 0.13f, true},  // select
            {0.570f, 0.94f, 0.13f, true},  // start
            {0.330f, 0.94f, 0.10f, false}, // l3
            {0.670f, 0.94f, 0.10f, false}, // r3
            {0.500f, 0.07f, 0.10f, true},  // menu
            {0.380f, 0.07f, 0.10f, false}, // save state
            {0.620f, 0.07f, 0.10f, false}, // load state
            {0.700f, 0.07f, 0.10f, false}, // fast-forward
            {0.300f, 0.07f, 0.10f, false}, // state slot
        };
        constexpr Element kPortrait[kCount] = {
            {0.22f, 0.640f, 0.36f, true},  // dpad
            {0.78f, 0.640f, 0.40f, true},  // face
            {0.30f, 0.840f, 0.30f, true},  // lstick
            {0.70f, 0.840f, 0.26f, true},  // rstick
            {0.31f, 0.450f, 0.18f, true},  // l1
            {0.11f, 0.450f, 0.18f, true},  // l2
            {0.69f, 0.450f, 0.18f, true},  // r1
            {0.89f, 0.450f, 0.18f, true},  // r2
            {0.40f, 0.955f, 0.16f, true},  // select
            {0.60f, 0.955f, 0.16f, true},  // start
            {0.12f, 0.955f, 0.12f, false}, // l3
            {0.88f, 0.955f, 0.12f, false}, // r3
            {0.50f, 0.450f, 0.11f, true},  // menu
            {0.39f, 0.530f, 0.10f, false}, // save state
            {0.50f, 0.530f, 0.10f, false}, // load state
            {0.61f, 0.530f, 0.10f, false}, // fast-forward
            {0.28f, 0.530f, 0.10f, false}, // state slot
        };

        constexpr SDL_FingerID kMouseFinger = ~SDL_FingerID(0);

        struct Finger
        {
            float x = 0.0f, y = 0.0f; // window units
            int claim = -1;           // Id, or -1: touches nothing
        };

        SDL_Window *g_window = nullptr;
        std::unordered_map<SDL_FingerID, Finger> g_fingers;
        Layout g_layouts[2];  // landscape, portrait
        int g_mode = 1;       // 0 off, 1 auto, 2 on
        bool g_touched = false;
        bool g_gamepad = false;
        bool g_editing = false;
        float g_opacity = 0.6f, g_scale = 1.0f;
        bool g_haptics = true;
        uint32_t g_presses = 0u;
        View g_view;
        uint8_t g_lastDpad = 0u, g_lastFace = 0u;
        bool g_hideInScenes = true;
        std::atomic<uint64_t> g_videoFrameNs{0u}; // last movie picture
        std::atomic<bool> g_storyScene{false};
        uint64_t g_lastTouchNs = 0u;              // a finger down, moving or lifted
        constexpr uint64_t kVideoGapNs = 600'000'000ull;   // a movie counts as playing this long after a picture
        constexpr uint64_t kShowAfterTouchNs = 4'000'000'000ull; // a touch shows hidden controls this long
        SDL_Haptic *g_haptic = nullptr;
        bool g_hapticTried = false;

        const char *section(bool portrait) { return portrait ? "touch_portrait." : "touch_landscape."; }

        void loadLayouts()
        {
            const settings::Settings &s = settings::global();
            for (int p = 0; p < 2; ++p)
            {
                g_layouts[p] = defaults(p == 1);
                for (int i = 0; i < kCount; ++i)
                {
                    const std::string v = s.get(std::string(section(p == 1)) + kInfo[i].id, "");
                    Element e = g_layouts[p].e[i];
                    int shown = 1;
                    if (!v.empty() && std::sscanf(v.c_str(), "%f %f %f %d", &e.x, &e.y, &e.size, &shown) == 4)
                    {
                        e.x = std::clamp(e.x, 0.0f, 1.0f);
                        e.y = std::clamp(e.y, 0.0f, 1.0f);
                        e.size = std::clamp(e.size, 0.04f, 0.8f);
                        e.shown = shown != 0;
                        g_layouts[p].e[i] = e;
                    }
                }
            }
        }

        void buzz()
        {
#if defined(__ANDROID__)
            // Phones: the vibrator. Elsewhere SDL's haptic devices are controllers, which must not rumble for a tap.
            if (!g_haptics)
                return;
            if (!g_hapticTried)
            {
                g_hapticTried = true;
                if (SDL_InitSubSystem(SDL_INIT_HAPTIC))
                {
                    int count = 0;
                    SDL_HapticID *ids = SDL_GetHaptics(&count);
                    if (ids && count > 0)
                    {
                        g_haptic = SDL_OpenHaptic(ids[0]);
                        if (g_haptic && !SDL_InitHapticRumble(g_haptic))
                        {
                            SDL_CloseHaptic(g_haptic);
                            g_haptic = nullptr;
                        }
                    }
                    SDL_free(ids);
                }
            }
            if (g_haptic)
                SDL_PlayHapticRumble(g_haptic, 0.35f, 12u);
#endif
        }

        Rect windowRect()
        {
            int w = 0, h = 0;
            if (g_window)
                SDL_GetWindowSize(g_window, &w, &h);
            return Rect{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h)};
        }

        bool inside(Id id, const Layout &l, float x, float y)
        {
            const Rect b = bounds(id, l);
            const float cx = b.x + b.w * 0.5f, cy = b.y + b.h * 0.5f;
            const Shape shape = kInfo[static_cast<int>(id)].shape;
            if (shape == Shape::Shoulder || shape == Shape::Pill)
            {
                const float padX = b.w * 0.12f, padY = b.h * 0.25f;
                return x >= b.x - padX && x <= b.x + b.w + padX && y >= b.y - padY && y <= b.y + b.h + padY;
            }
            // Round controls: a little past the drawing, more for the sticks, whose thumb wanders off.
            const float r = b.w * 0.5f * (shape == Shape::Stick ? 1.35f : 1.12f);
            return (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r;
        }

        int claimAt(float x, float y)
        {
            const Layout &l = layout();
            // Small buttons first: they may sit on the edge of the big controls.
            for (int pass = 0; pass < 2; ++pass)
                for (int i = 0; i < kCount; ++i)
                {
                    const Shape shape = kInfo[i].shape;
                    const bool big = shape == Shape::DPad || shape == Shape::Face || shape == Shape::Stick;
                    if (l.e[i].shown && big == (pass == 1) && inside(static_cast<Id>(i), l, x, y))
                        return i;
                }
            return -1;
        }

        void press(int id)
        {
            switch (static_cast<Id>(id))
            {
            case Id::Menu:
            case Id::SaveState:
            case Id::LoadState:
            case Id::FastForward:
            case Id::StateSlot:
                g_presses |= 1u << id;
                break;
            default:
                break;
            }
            buzz();
        }

        void fingerDown(SDL_FingerID f, float x, float y)
        {
            if (g_mode == 1 && !g_touched && f != kMouseFinger)
                g_touched = true;
            // A touch that brings hidden controls back (movie, scene) presses nothing.
            const bool shown = visible();
            g_lastTouchNs = SDL_GetTicksNS();
            Finger finger{x, y, -1};
            if (shown && !g_editing)
            {
                finger.claim = claimAt(x, y);
                if (finger.claim >= 0)
                    press(finger.claim);
            }
            g_fingers[f] = finger;
        }
    }

    namespace
    {
        // Test hook: PS2X_TOUCH_SCRIPT="x,y@t0-t1;..." holds a finger at (x, y), fractions of the window, from t0 to
        // t1 seconds after the window opened. Entries may overlap (several fingers). "m:x,y>x2,y2@t0-t1" is a mouse
        // drag instead, sent as SDL events so the options overlay and the layout editor see it too.
        // PS2X_TOUCH_EDIT=1 starts in the layout editor.
        void pushMouse(Uint32 type, float x, float y)
        {
            SDL_Event e{};
            e.type = type;
            if (type == SDL_EVENT_MOUSE_MOTION)
            {
                e.motion.windowID = SDL_GetWindowID(g_window);
                e.motion.x = x;
                e.motion.y = y;
                e.motion.state = SDL_BUTTON_LMASK;
            }
            else
            {
                e.button.windowID = SDL_GetWindowID(g_window);
                e.button.button = SDL_BUTTON_LEFT;
                e.button.down = type == SDL_EVENT_MOUSE_BUTTON_DOWN;
                e.button.clicks = 1;
                e.button.x = x;
                e.button.y = y;
            }
            SDL_PushEvent(&e);
        }

        void runScript()
        {
            struct Touch { float x, y, x2, y2; uint64_t t0, t1; bool down, mouse; };
            static std::vector<Touch> s_touches = []
            {
                std::vector<Touch> v;
                if (const char *env = SDL_getenv("PS2X_TOUCH_SCRIPT"))
                    for (const char *p = env; *p;)
                    {
                        Touch t{};
                        float a = 0.0f, b = 0.0f;
                        if (SDL_strncmp(p, "m:", 2) == 0 &&
                            std::sscanf(p + 2, "%f,%f>%f,%f@%f-%f", &t.x, &t.y, &t.x2, &t.y2, &a, &b) == 6)
                        {
                            t.mouse = true;
                            t.t0 = static_cast<uint64_t>(a * 1000.0f);
                            t.t1 = static_cast<uint64_t>(b * 1000.0f);
                            v.push_back(t);
                        }
                        else if (std::sscanf(p, "%f,%f@%f-%f", &t.x, &t.y, &a, &b) == 4)
                        {
                            t.t0 = static_cast<uint64_t>(a * 1000.0f);
                            t.t1 = static_cast<uint64_t>(b * 1000.0f);
                            v.push_back(t);
                        }
                        const char *semi = SDL_strchr(p, ';');
                        if (!semi)
                            break;
                        p = semi + 1;
                    }
                return v;
            }();
            static const uint64_t s_origin = SDL_GetTicks();
            const uint64_t now = SDL_GetTicks() - s_origin;
            const Rect w = windowRect();
            for (size_t i = 0; i < s_touches.size(); ++i)
            {
                Touch &t = s_touches[i];
                const SDL_FingerID id = 0x7000 + i;
                const bool want = now >= t.t0 && now < t.t1;
                if (t.mouse)
                {
                    const float k = t.t1 > t.t0 ? std::clamp(float(now - t.t0) / float(t.t1 - t.t0), 0.0f, 1.0f) : 1.0f;
                    const float x = (t.x + (t.x2 - t.x) * k) * w.w, y = (t.y + (t.y2 - t.y) * k) * w.h;
                    if (want && !t.down)
                    {
                        pushMouse(SDL_EVENT_MOUSE_MOTION, x, y);
                        pushMouse(SDL_EVENT_MOUSE_BUTTON_DOWN, x, y);
                    }
                    else if (want)
                        pushMouse(SDL_EVENT_MOUSE_MOTION, x, y);
                    else if (t.down)
                        pushMouse(SDL_EVENT_MOUSE_BUTTON_UP, t.x2 * w.w, t.y2 * w.h);
                    t.down = want;
                    continue;
                }
                if (want && !t.down)
                    fingerDown(id, t.x * w.w, t.y * w.h);
                else if (!want && t.down)
                    g_fingers.erase(id);
                t.down = want;
            }
        }
    }

    const Info &info(Id id) { return kInfo[static_cast<int>(id)]; }

    Layout defaults(bool portraitLayout)
    {
        Layout l;
        for (int i = 0; i < kCount; ++i)
            l.e[i] = portraitLayout ? kPortrait[i] : kLandscape[i];
        return l;
    }

    void reloadSettings()
    {
        const settings::Settings &s = settings::global();
        const std::string mode = s.get("input.touch_overlay", "auto");
        g_mode = mode == "off" ? 0 : mode == "on" ? 2 : 1;
        g_opacity = std::clamp(s.getInt("input.touch_opacity", 60), 10, 100) / 100.0f;
        g_scale = std::clamp(s.getInt("input.touch_scale", 100), 50, 150) / 100.0f;
        g_haptics = s.getBool("input.touch_haptics", true);
        g_hideInScenes = s.getBool("input.touch_hide_in_scenes", true);
        loadLayouts();
    }

    void init(SDL_Window *window)
    {
        g_window = window;
        reloadSettings();
        if (const char *edit = SDL_getenv("PS2X_TOUCH_EDIT"); edit && edit[0] == '1')
            g_editing = true;
#if defined(__ANDROID__) || defined(__IPHONEOS__)
        // A phone starts with the controls unless a controller is there (padState hides them again then).
        int count = 0;
        SDL_TouchID *ids = SDL_GetTouchDevices(&count);
        g_touched = ids && count > 0;
        SDL_free(ids);
#endif
    }

    void handleEvent(const SDL_Event &e)
    {
        const Rect w = windowRect();
        switch (e.type)
        {
        case SDL_EVENT_FINGER_DOWN:
            fingerDown(e.tfinger.fingerID, e.tfinger.x * w.w, e.tfinger.y * w.h);
            break;
        case SDL_EVENT_FINGER_MOTION:
            g_lastTouchNs = SDL_GetTicksNS();
            if (auto it = g_fingers.find(e.tfinger.fingerID); it != g_fingers.end())
            {
                it->second.x = e.tfinger.x * w.w;
                it->second.y = e.tfinger.y * w.h;
            }
            break;
        case SDL_EVENT_FINGER_UP:
        case SDL_EVENT_FINGER_CANCELED:
            g_lastTouchNs = SDL_GetTicksNS();
            g_fingers.erase(e.tfinger.fingerID);
            break;
        // The real mouse works as one finger while the controls are shown (desktop tests; touch-made mouse events
        // are left out, the fingers already count).
        case SDL_EVENT_MOUSE_BUTTON_DOWN:
            if (e.button.which != SDL_TOUCH_MOUSEID && e.button.button == SDL_BUTTON_LEFT && visible())
                fingerDown(kMouseFinger, e.button.x, e.button.y);
            break;
        case SDL_EVENT_MOUSE_MOTION:
            if (e.motion.which != SDL_TOUCH_MOUSEID)
                if (auto it = g_fingers.find(kMouseFinger); it != g_fingers.end())
                {
                    it->second.x = e.motion.x;
                    it->second.y = e.motion.y;
                }
            break;
        case SDL_EVENT_MOUSE_BUTTON_UP:
            if (e.button.which != SDL_TOUCH_MOUSEID && e.button.button == SDL_BUTTON_LEFT)
                g_fingers.erase(kMouseFinger);
            break;
        case SDL_EVENT_WINDOW_FOCUS_LOST:
            g_fingers.clear();
            break;
        default:
            break;
        }
    }

    bool padState(bool blocked, bool gamepadConnected, uint32_t &buttons, float axes[4])
    {
        g_gamepad = gamepadConnected;
        runScript();
        buttons = 0u;
        for (int i = 0; i < 4; ++i)
            axes[i] = 0.0f;
        View v;
        if (blocked || g_editing || !visible())
        {
            for (auto &[id, f] : g_fingers)
                f.claim = -1; // let go: a held finger presses nothing until it is lifted
            g_view = v;
            g_lastDpad = g_lastFace = 0u;
            return false;
        }
        const Layout &l = layout();
        bool any = false;
        for (const auto &[id, f] : g_fingers)
        {
            if (f.claim < 0)
                continue;
            any = true;
            const Id claim = static_cast<Id>(f.claim);
            const Rect b = bounds(claim, l);
            const float half = b.w * 0.5f;
            const float dx = (f.x - (b.x + half)) / half, dy = (f.y - (b.y + b.h * 0.5f)) / half;
            v.pressed[f.claim] = true;
            switch (claim)
            {
            case Id::DPad:
            {
                // Eight ways: within 22.5 degrees of an axis is that direction alone, else the diagonal.
                if (dx * dx + dy * dy < 0.15f * 0.15f)
                    break;
                const float ax = std::fabs(dx), ay = std::fabs(dy);
                if (ax > ay * 0.4142f)
                    v.dpad |= dx < 0.0f ? 4u : 8u;
                if (ay > ax * 0.4142f)
                    v.dpad |= dy < 0.0f ? 1u : 2u;
                break;
            }
            case Id::Face:
            {
                // Triangle, circle, cross, square at the top, right, bottom and left; between two presses both.
                constexpr float kPos[4][2] = {{0.0f, -0.6f}, {0.6f, 0.0f}, {0.0f, 0.6f}, {-0.6f, 0.0f}};
                int nearest = 0;
                float best = 1e9f;
                uint8_t bits = 0u;
                for (int k = 0; k < 4; ++k)
                {
                    const float d = std::hypot(dx - kPos[k][0], dy - kPos[k][1]);
                    if (d < 0.45f)
                        bits |= 1u << k;
                    if (d < best)
                        best = d, nearest = k;
                }
                v.face |= bits ? bits : static_cast<uint8_t>(1u << nearest);
                break;
            }
            case Id::LStick:
            case Id::RStick:
            {
                float x = dx / 0.75f, y = dy / 0.75f;
                const float len = std::sqrt(x * x + y * y);
                if (len > 1.0f)
                    x /= len, y /= len;
                const int s = claim == Id::LStick ? 0 : 1;
                v.stick[s][0] = x;
                v.stick[s][1] = y;
                break;
            }
            default:
                break;
            }
        }
        if ((v.dpad & ~g_lastDpad) || (v.face & ~g_lastFace))
            buzz();
        g_lastDpad = v.dpad;
        g_lastFace = v.face;
        g_view = v;

        auto bit = [&](PadButton b) { buttons |= 1u << static_cast<uint32_t>(b); };
        if (v.dpad & 1u) bit(PadButton::DpadUp);
        if (v.dpad & 2u) bit(PadButton::DpadDown);
        if (v.dpad & 4u) bit(PadButton::DpadLeft);
        if (v.dpad & 8u) bit(PadButton::DpadRight);
        if (v.face & 1u) bit(PadButton::North);
        if (v.face & 2u) bit(PadButton::East);
        if (v.face & 4u) bit(PadButton::South);
        if (v.face & 8u) bit(PadButton::West);
        const auto held = [&](Id id) { return v.pressed[static_cast<int>(id)]; };
        if (held(Id::L1)) bit(PadButton::L1);
        if (held(Id::L2)) bit(PadButton::L2);
        if (held(Id::R1)) bit(PadButton::R1);
        if (held(Id::R2)) bit(PadButton::R2);
        if (held(Id::Select)) bit(PadButton::Select);
        if (held(Id::Start)) bit(PadButton::Start);
        if (held(Id::L3)) bit(PadButton::L3);
        if (held(Id::R3)) bit(PadButton::R3);
        axes[0] = v.stick[0][0];
        axes[1] = v.stick[0][1];
        axes[2] = v.stick[1][0];
        axes[3] = v.stick[1][1];
        return any;
    }

    uint32_t takePresses()
    {
        const uint32_t p = g_presses;
        g_presses = 0u;
        return p;
    }

    bool fastForwardHeld() { return g_view.pressed[static_cast<int>(Id::FastForward)]; }

    void noteVideoFrame() { g_videoFrameNs.store(SDL_GetTicksNS(), std::memory_order_relaxed); }
    void setStoryScene(bool on) { g_storyScene.store(on, std::memory_order_relaxed); }

    bool sceneHidden()
    {
        if (!g_hideInScenes)
            return false;
        const uint64_t now = SDL_GetTicksNS();
        const uint64_t video = g_videoFrameNs.load(std::memory_order_relaxed);
        const bool scene = g_storyScene.load(std::memory_order_relaxed) || (video && now - video < kVideoGapNs);
        if (!scene)
            return false;
        // A finger on the screen, or a touch a moment ago, brings them back.
        return g_fingers.empty() && now - g_lastTouchNs >= kShowAfterTouchNs;
    }

    bool visible()
    {
        if (g_editing)
            return true;
        if (g_mode == 0)
            return false;
        if (g_mode == 1 && (!g_touched || g_gamepad))
            return false;
        return !sceneHidden();
    }

    bool portrait()
    {
        const Rect w = windowRect();
        return w.h > w.w;
    }

    // Also while a movie or scene hides the controls, so the picture does not jump.
    bool pictureAtTop()
    {
        return portrait() && (g_editing || (g_mode == 2 || (g_mode == 1 && g_touched && !g_gamepad)));
    }

    Layout &layout() { return g_layouts[portrait() ? 1 : 0]; }

    void saveLayout()
    {
        settings::Settings &s = settings::global();
        for (int p = 0; p < 2; ++p)
        {
            const Layout d = defaults(p == 1);
            for (int i = 0; i < kCount; ++i)
            {
                const Element &e = g_layouts[p].e[i];
                const std::string key = std::string(section(p == 1)) + kInfo[i].id;
                const Element &o = d.e[i];
                if (e.x == o.x && e.y == o.y && e.size == o.size && e.shown == o.shown)
                {
                    s.erase(key);
                    continue;
                }
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.4f %.4f %.4f %d", e.x, e.y, e.size, e.shown ? 1 : 0);
                s.set(key, buf);
            }
        }
    }

    Rect safeArea()
    {
        Rect r = windowRect();
        SDL_Rect safe{};
        if (g_window && SDL_GetWindowSafeArea(g_window, &safe) && safe.w > 0 && safe.h > 0)
            r = Rect{static_cast<float>(safe.x), static_cast<float>(safe.y), static_cast<float>(safe.w),
                     static_cast<float>(safe.h)};
        return r;
    }

    Rect bounds(Id id, const Layout &l)
    {
        const Rect s = safeArea();
        const Element &e = l.e[static_cast<int>(id)];
        const float unit = std::min(s.w, s.h) * g_scale;
        float w = e.size * unit, h = w;
        const Shape shape = kInfo[static_cast<int>(id)].shape;
        if (shape == Shape::Shoulder)
            h = w * 0.55f;
        else if (shape == Shape::Pill)
            h = w * 0.42f;
        const float cx = s.x + e.x * s.w, cy = s.y + e.y * s.h;
        return Rect{cx - w * 0.5f, cy - h * 0.5f, w, h};
    }

    float opacity() { return g_opacity; }

    View view() { return g_view; }

    void setEditing(bool on)
    {
        g_editing = on;
        for (auto &[id, f] : g_fingers)
            f.claim = -1;
    }

    bool editing() { return g_editing; }
}
