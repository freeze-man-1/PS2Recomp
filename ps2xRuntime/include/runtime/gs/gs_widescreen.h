#pragma once
// Widescreen presentation, PS2X_WIDESCREEN=1 (16:9) or fit (the screen's shape; settings: display.widescreen and
// display.widescreen_shape). Default off. Below, 4/3 and 3/4 stand for widen() and squeeze().
//
// The game widens its own 3D camera (Hor+, a game override scales the camera's horizontal view window by 4/3), so
// its 3D picture arrives squeezed into the 640-pixel frame. The window then shows frames that contain 3D at 16:9,
// which un-squeezes the 3D. 2D drawn into the same frame (menus, bars, dialogue, portraits) would be stretched by the
// same 4/3, so the GS frontend squeezes it by 3/4 around the frame's centre first; it then appears at its 4:3 size,
// in the middle of the picture. A primitive is 3D when a 3D VU1 program kicked it (not the im2d* programs, not PATH2
// or PATH3). 2D that covers the whole frame width or the whole picture height (clears, fades, backgrounds, and
// full-screen passes drawn as 32-pixel columns, such as the battle map's unit pass) is left alone. Frames without any 3D (FMVs, title, full-screen menus) stay 4:3 and are pillarboxed.
//
// Debug: PS2X_WIDESCREEN_LOG=1 (camera, program tags, counts), PS2X_WIDESCREEN_TRACE=1 (squeezed draws reaching the
// right eighth of the frame), PS2X_WIDESCREEN_SQUEEZE=0 (no 2D squeeze).
//
// This header is private to the runtime library (the recompiled runner never includes it).
#include <cstdint>

namespace ps2x::widescreen
{
    // PS2X_WIDESCREEN set to anything but "0" or empty.
    bool enabled();

    // Set by submitPath1 while a 3D VU1 program's PATH1 packet is processed (thread-local: the thread running VU1).
    void setKick3D(bool is3D);
    bool kick3D();

    // Whether 2D drawn now is squeezed (the current frame is a widescreen frame).
    bool squeezing();

    // Whether the frame most recently latched for the window should be shown at 16:9.
    bool presentWide();

    // Called once per latched frame by the GS frontend with the buffers it showed: updates the two flags above.
    void endFrame(uint32_t displayFbp, uint32_t sourceFbp);

    // How much wider than 4:3 the 3D view is made: 4/3 for 16:9 (PS2X_WIDESCREEN=1 or 16:9), the screen's own shape
    // for PS2X_WIDESCREEN=fit, or a ratio such as 21:9; between 4:3 and 21:9. 2D is squeezed by its inverse.
    float widen();
    inline float squeeze() { return 1.0f / widen(); }

    // The screen's shape (long side / short side), set by the host when it opens its window; used by "fit".
    void setScreenAspect(float aspect);
}
