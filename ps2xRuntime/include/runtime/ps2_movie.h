#pragma once
// Deterministic runs and input movies (for tool-assisted play and automated search).
//
// PS2X_DETERMINISTIC=1 makes a run depend only on its inputs: guest events fire by the EE cycle count alone (the host
// clock only paces them), host-driven sound state advances per vertical blank, and the date and time come from the
// vblank count. PS2X_MOVIE_PLAY / PS2X_MOVIE_RECORD imply it.
//
// Movie file (text): a "PS2XMOV 1" line, then "<vsync> <buttons> [lx ly rx ry]" lines in vsync order. <vsync> is the
// vertical blank count since boot; <buttons> is the pad word in hex, active-high (1 = held), PS2 bit order (bit 0
// Select, 3 Start, 4 Up, 5 Right, 6 Down, 7 Left, 8 L2, 9 R2, 10 L1, 11 R1, 12 Triangle, 13 Circle, 14 Cross,
// 15 Square). A line holds until the next one; '#' starts a comment. Recording writes a line only when input changes.
#include <cstdint>
#include <functional>

class PS2Runtime;

namespace ps2x::movie
{
    bool deterministic();
    // In a deterministic run: whether vblanks still wait for the host clock (PS2X_DET_PACE=0 runs flat out).
    bool paced();
    // Called by the scheduler on every vertical blank, before the game sees it.
    void onVBlank(PS2Runtime &runtime, uint64_t vsyncTick, uint64_t eeCycle);
    // The pad input latched for this frame: active-low buttons and the sticks as rx, ry, lx, ly.
    void latchedPad(uint16_t &buttons, uint8_t axes[4]);
    // Code that must advance with guest time (the native sound engine) registers here; called from onVBlank.
    void addVBlankHook(std::function<void(uint64_t vsyncTick)> hook);
    // Seconds since the Unix epoch for the guest's clock: fixed start (PS2X_DET_TIME, default 2005-06-01 12:00 UTC)
    // plus elapsed vblanks. Only meaningful when deterministic().
    int64_t guestUnixTime();
}
