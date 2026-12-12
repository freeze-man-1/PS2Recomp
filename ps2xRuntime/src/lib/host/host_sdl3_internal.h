#pragma once

// Private glue between host_sdl3.cpp and host_sdl3_imgui.cpp.
#include <SDL3/SDL.h>

namespace ps2x::host::sdl3
{
    SDL_Window *window();
    SDL_GLContext glContext();

    // Called for every polled event before the host layer handles it (debug UI input).
    using EventHook = bool (*)(const SDL_Event *event);
    void setEventHook(EventHook hook);

    // Pad slot codes for the analog triggers (setPadBinding); other codes are SDL_GamepadButton values.
    constexpr int kPadCodeLeftTrigger = 1000;
    constexpr int kPadCodeRightTrigger = 1001;

    // Binding capture for the options overlay: after armCapture() the next key press, gamepad button or trigger pull
    // is kept (and still handled as usual); takeCapture() hands it over once.
    struct Capture
    {
        enum class Kind
        {
            None,
            Key,
            Pad
        } kind = Kind::None;
        int code = -1; // SDL_Scancode, or a pad slot code
    };
#if defined(__EMSCRIPTEN__)
    // Web build with the GPU renderer: the page shows the game picture on its own canvas under this window's, and this
    // context draws only the debug UI. debugUiEnd() calls this before drawing: it clears the window to transparent
    // and notes that the overlay drew this frame.
    void prepareOverlayOnlyTarget();
#endif
    // The save-state slot F5/F7 use (1-9), shared with the options and the touch controls.
    int stateSlot();
    void setStateSlot(int slot);
    void armCapture();
    void cancelCapture();
    bool takeCapture(Capture &out);
}
