#pragma once

// On-screen touch controls for the SDL3 host: a PS2 pad drawn over the game (landscape) or under it (portrait) for
// phones, tablets and touchscreens without a controller. This part (host_sdl3_touch.cpp, in the host library) keeps
// the layout, follows the fingers and turns them into pad state; host_sdl3_touch_ui.cpp (with the options overlay)
// draws it and holds the layout editor.
//
// Settings (runtime/ps2_settings.h):
//   input.touch_overlay   auto | on | off. auto shows the controls once the screen is touched (at start where the
//                         device has a touchscreen and no controller: phones) and hides them while a controller is
//                         connected.
//   input.touch_opacity   10..100 (%), default 60
//   input.touch_scale     50..150 (%), default 100: every control's size
//   input.touch_haptics   1 / 0: a short vibration on each press, where the device has one (default 1)
//   input.touch_hide_in_scenes  1 / 0: hide the controls during movies and story scenes until the screen is touched
//                         (default 1)
//   touch_landscape.<id>, touch_portrait.<id>   "x y size shown": one control's place (centre, as a fraction of
//                         the screen's safe area), size (fraction of the shorter side) and whether it is shown.
//                         Landscape and portrait keep their own layouts.
#include <SDL3/SDL.h>

#include <cstdint>

namespace ps2x::host::sdl3::touch
{
    enum class Id : uint8_t
    {
        DPad,
        Face,
        LStick,
        RStick,
        L1,
        L2,
        R1,
        R2,
        Select,
        Start,
        L3,
        R3,
        Menu,
        SaveState,
        LoadState,
        FastForward,
        StateSlot, // the save-state slot: shows it, a tap picks the next one
        Count
    };
    constexpr int kCount = static_cast<int>(Id::Count);

    enum class Shape : uint8_t
    {
        DPad,
        Face,
        Stick,
        Shoulder, // a wide rounded button: L1, L2, R1, R2
        Pill,     // Select, Start
        Round     // L3, R3 and the extra buttons
    };

    struct Info
    {
        const char *id;    // settings key part
        const char *label; // shown in the editor
        Shape shape;
    };
    const Info &info(Id id);

    struct Element
    {
        float x = 0.5f, y = 0.5f; // centre, fraction of the safe area
        float size = 0.2f;        // fraction of the shorter side
        bool shown = true;
    };

    struct Layout
    {
        Element e[kCount];
    };

    // What is held now, for drawing.
    struct View
    {
        bool pressed[kCount] = {};
        uint8_t dpad = 0u; // bits: 1 up, 2 down, 4 left, 8 right
        uint8_t face = 0u; // bits: 1 triangle, 2 circle, 4 cross, 8 square
        float stick[2][2] = {}; // left, right: x, y in -1..1
    };

    // Screen geometry, in window (logical) units.
    struct Rect
    {
        float x = 0.0f, y = 0.0f, w = 0.0f, h = 0.0f;
    };

    void init(SDL_Window *window);        // after the window exists: reads the settings and the layouts
    void reloadSettings();                // after the options overlay changed input.touch_*
    void handleEvent(const SDL_Event &e); // every polled event (fingers and the real mouse)

    // Host thread, once per frame from snapshotInput: the pad state the controls give. blocked: the game's input is
    // blocked (options open); held fingers are let go. gamepadConnected: a real controller is plugged in.
    // Returns true while a finger is on a pad control (buttons and axes are then meaningful).
    bool padState(bool blocked, bool gamepadConnected, uint32_t &buttons, float axes[4]);

    // One-shot presses of the extra buttons since the last call: bit (1 << Id) for Menu, SaveState, LoadState and
    // FastForward.
    uint32_t takePresses();
    bool fastForwardHeld();

    // Movies and story scenes: with input.touch_hide_in_scenes (default 1) the controls hide while one runs and come
    // back for a few seconds when the screen is touched (that touch presses nothing). Any thread.
    void noteVideoFrame();
    void setStoryScene(bool on);
    bool sceneHidden(); // hidden now for a movie or scene

    bool visible();      // the controls are drawn
    bool portrait();     // the window is taller than wide
    bool pictureAtTop(); // portrait with the controls shown: the game picture goes to the top, the controls below

    // The layout in use (landscape or portrait, by the window's shape), and where things are.
    Layout &layout();
    Layout defaults(bool portrait);
    void saveLayout(); // to the settings (the caller saves the file)
    Rect safeArea();
    Rect bounds(Id id, const Layout &l); // the control's box on screen
    float opacity();
    View view();

    // Layout editor (host_sdl3_touch_ui.cpp): while on, fingers move controls instead of pressing them, and the
    // controls are drawn even where the mode would hide them.
    void setEditing(bool on);
    bool editing();
}

namespace ps2x::settings
{
    class Settings;
}

// Drawing and editing (host_sdl3_touch_ui.cpp, with the options overlay; ImGui frame open).
namespace ps2x::host::sdl3::touchui
{
    void draw();       // the controls, when shown
    bool drawEditor(); // while touch::editing(): the toolbar and dragging; true when the player is done (saved)
    bool drawSettings(settings::Settings &s); // the Touch rows of the Controls tab; true when something changed
}
