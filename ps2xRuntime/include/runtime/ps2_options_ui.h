#pragma once

#include <cstdint>

// In-game options overlay (F10 or the gamepad's Guide button): display, audio, controls and language, saved to the
// settings file (runtime/ps2_settings.h). Implemented for the SDL3 host (src/lib/host/host_sdl3_options.cpp); other
// hosts get no-ops.

namespace ps2x::options
{
    // Pushes the saved display, audio and input settings to the host. Call once after the window exists.
    void applySaved();

    // Host thread, once per presented frame: handles the hotkey and returns true while the overlay is open or the
    // frame rate is shown.
    bool update();

    // Draws the overlay and the frame rate; call between ps2x::host::debugUiBegin() and debugUiEnd() when update()
    // returned true.
    void draw();

    // Host thread, once per presented frame: the game's display buffer and vsync count, for the frame rate shown
    // with display.show_fps. A change of display buffer is a new picture from the game.
    void noteFrame(uint64_t displayBuffer, uint64_t vsyncTick);
}
