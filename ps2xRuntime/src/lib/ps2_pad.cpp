#include "runtime/ps2_pad.h"
#include "ps2_host_backend.h"
#include "runtime/ps2_movie.h"
#include "runtime/ps2_pacing.h"
#include <cstring>
#include <cstdlib>

namespace
{
    constexpr uint8_t kPadAnalogMarker = 0x73;
    constexpr uint8_t kPadStickCenter = 0x80;

    constexpr uint16_t PAD_LEFT = 0x0080u;
    constexpr uint16_t PAD_DOWN = 0x0040u;
    constexpr uint16_t PAD_RIGHT = 0x0020u;
    constexpr uint16_t PAD_UP = 0x0010u;
    constexpr uint16_t PAD_START = 0x0008u;
    constexpr uint16_t PAD_R3 = 0x0004u;
    constexpr uint16_t PAD_L3 = 0x0002u;
    constexpr uint16_t PAD_SELECT = 0x0001u;
    constexpr uint16_t PAD_SQUARE = 0x8000u;
    constexpr uint16_t PAD_CROSS = 0x4000u;
    constexpr uint16_t PAD_CIRCLE = 0x2000u;
    constexpr uint16_t PAD_TRIANGLE = 0x1000u;
    constexpr uint16_t PAD_R1 = 0x0800u;
    constexpr uint16_t PAD_L1 = 0x0400u;
    constexpr uint16_t PAD_R2 = 0x0200u;
    constexpr uint16_t PAD_L2 = 0x0100u;
}

bool PSPadBackend::readState(int port, int slot, uint8_t *data, size_t size)
{
    // Deterministic runs: every read in a frame sees the input latched at its vertical blank (ps2_movie.h), and only
    // port 1 has a pad.
    if (ps2x::movie::deterministic())
    {
        if (!data || size < 32)
            return false;
        std::memset(data, 0, 32);
        data[0] = 0x01;
        data[1] = kPadAnalogMarker;
        uint16_t buttons = 0xFFFFu;
        uint8_t axes[4] = {kPadStickCenter, kPadStickCenter, kPadStickCenter, kPadStickCenter}; // rx ry lx ly
        if (port == 0 && slot == 0)
            ps2x::movie::latchedPad(buttons, axes);
        data[2] = static_cast<uint8_t>(buttons & 0xFFu);
        data[3] = static_cast<uint8_t>(buttons >> 8);
        std::memcpy(data + 4, axes, 4);
        return true;
    }
    return readLiveState(port, slot, data, size);
}

bool PSPadBackend::readLiveState(int /*port*/, int /*slot*/, uint8_t *data, size_t size)
{
    if (!data || size < 32)
        return false;

    std::memset(data, 0, 32);
    data[0] = 0x01;
    data[1] = kPadAnalogMarker;
    data[2] = 0xFF;
    data[3] = 0xFF;
    data[4] = data[5] = data[6] = data[7] = kPadStickCenter;

    uint16_t btns = 0xFFFFu;
    constexpr int kGamepad = 0;
    const bool useGamepad = ps2x::host::gamepadAvailable(kGamepad);
    auto clearBit = [&btns](uint16_t mask)
    { btns &= ~mask; };

    if (useGamepad)
    {
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::DpadUp))
            clearBit(PAD_UP);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::DpadDown))
            clearBit(PAD_DOWN);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::DpadLeft))
            clearBit(PAD_LEFT);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::DpadRight))
            clearBit(PAD_RIGHT);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::South))
            clearBit(PAD_CROSS);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::East))
            clearBit(PAD_CIRCLE);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::West))
            clearBit(PAD_SQUARE);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::North))
            clearBit(PAD_TRIANGLE);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::L1))
            clearBit(PAD_L1);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::R1))
            clearBit(PAD_R1);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::L2))
            clearBit(PAD_L2);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::R2))
            clearBit(PAD_R2);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::Start))
            clearBit(PAD_START);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::Select))
            clearBit(PAD_SELECT);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::L3))
            clearBit(PAD_L3);
        if (ps2x::host::gamepadButtonDown(kGamepad, ps2x::host::PadButton::R3))
            clearBit(PAD_R3);

        float lx = ps2x::host::gamepadAxis(kGamepad, ps2x::host::PadAxis::LeftX);
        float ly = ps2x::host::gamepadAxis(kGamepad, ps2x::host::PadAxis::LeftY);
        float rx = ps2x::host::gamepadAxis(kGamepad, ps2x::host::PadAxis::RightX);
        float ry = ps2x::host::gamepadAxis(kGamepad, ps2x::host::PadAxis::RightY);
        data[6] = static_cast<uint8_t>(128 + lx * 127);
        data[7] = static_cast<uint8_t>(128 + ly * 127);
        data[4] = static_cast<uint8_t>(128 + rx * 127);
        data[5] = static_cast<uint8_t>(128 + ry * 127);
    }
    else
    {
        if (ps2x::host::keyDown(ps2x::host::Key::Up))
            clearBit(PAD_UP);
        if (ps2x::host::keyDown(ps2x::host::Key::Down))
            clearBit(PAD_DOWN);
        if (ps2x::host::keyDown(ps2x::host::Key::Left))
            clearBit(PAD_LEFT);
        if (ps2x::host::keyDown(ps2x::host::Key::Right))
            clearBit(PAD_RIGHT);
        if (ps2x::host::keyDown(ps2x::host::Key::X) || ps2x::host::keyDown(ps2x::host::Key::Space))
            clearBit(PAD_CROSS);
        if (ps2x::host::keyDown(ps2x::host::Key::C) || ps2x::host::keyDown(ps2x::host::Key::Escape))
            clearBit(PAD_CIRCLE);
        if (ps2x::host::keyDown(ps2x::host::Key::Z) || ps2x::host::keyDown(ps2x::host::Key::Kp0))
            clearBit(PAD_SQUARE);
        if (ps2x::host::keyDown(ps2x::host::Key::V) || ps2x::host::keyDown(ps2x::host::Key::Kp1))
            clearBit(PAD_TRIANGLE);
        if (ps2x::host::keyDown(ps2x::host::Key::Q))
            clearBit(PAD_L1);
        if (ps2x::host::keyDown(ps2x::host::Key::E))
            clearBit(PAD_R1);
        if (ps2x::host::keyDown(ps2x::host::Key::LeftShift))
            clearBit(PAD_L2);
        if (ps2x::host::keyDown(ps2x::host::Key::RightShift))
            clearBit(PAD_R2);
        if (ps2x::host::keyDown(ps2x::host::Key::Enter))
            clearBit(PAD_START);
        if (ps2x::host::keyDown(ps2x::host::Key::Tab))
            clearBit(PAD_SELECT);

        // Sticks: WASD left, IJKL right.
        auto axis = [](ps2x::host::Key negative, ps2x::host::Key positive)
        {
            const int v = (ps2x::host::keyDown(positive) ? 1 : 0) - (ps2x::host::keyDown(negative) ? 1 : 0);
            return static_cast<uint8_t>(128 + v * 127);
        };
        data[4] = axis(ps2x::host::Key::J, ps2x::host::Key::L);
        data[5] = axis(ps2x::host::Key::I, ps2x::host::Key::K);
        data[6] = axis(ps2x::host::Key::A, ps2x::host::Key::D);
        data[7] = axis(ps2x::host::Key::W, ps2x::host::Key::S);
    }

    data[2] = static_cast<uint8_t>(btns & 0xFF);
    data[3] = static_cast<uint8_t>(btns >> 8);
    bool held = btns != 0xFFFFu;
    for (int i = 4; i < 8; ++i)
        held = held || std::abs(static_cast<int>(data[i]) - 128) > 48;
    if (held)
        ps2x::pacing::noteGameInput();
    return true;
}
