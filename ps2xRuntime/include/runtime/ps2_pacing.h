#pragma once

#include <cstdint>

// Fast-forward: the host clock that paces the guest runs 2 to 4 times as fast. Guest timing (cycle counts) does not
// change, so the game behaves as at full speed, only sooner. Implemented in ps2_runtime.cpp; the scheduler asks
// gameSpeed() for every host deadline it sets.
namespace ps2x::pacing
{
    // 1 turns fast-forward off; 2 to 4 is the speed while it is on.
    void setFastForward(uint32_t speed);
    uint32_t fastForward();

    // While on, any game button or stick held (and for a moment after) drops the game back to full speed, so menus
    // move one step per press as usual.
    void setNormalSpeedOnInput(bool on);

    // Pad reads (ps2_pad.cpp): a game button or stick is held right now.
    void noteGameInput();

    // The multiplier in effect now: 1 unless fast-forward is on and the player is not pressing anything.
    uint32_t gameSpeed();
}
