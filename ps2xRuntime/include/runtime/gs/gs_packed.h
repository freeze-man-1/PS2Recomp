#pragma once

#include "runtime/gs/gs_types.h"

#include <cstdint>
#include <cstring>

// PACKED GIF loops of triangles, strips and fans whose registers are only RGBAQ / ST / UV / XYZF2 / XYZ2 / FOG / NOP:
// what GS::writeRegisterPacked() and GS::vertexKick() do for them, as one loop. The front end runs it on the VU1
// thread, and the GPU backend's command thread runs it on packets the front end hands over whole.
struct GSPackedState
{
    GSVertex queue[3];
    uint32_t count = 0u; // vertices in the queue
    uint32_t type = 0u;  // GS_PRIM_TRIANGLE, GS_PRIM_TRISTRIP or GS_PRIM_TRIFAN
    float s = 0.0f, t = 0.0f, q = 1.0f;
    uint16_t u = 0u, v = 0u;
    uint8_t r = 0u, g = 0u, b = 0u, a = 0u, fog = 0u;
    bool keepZ = false;
};

// Registers per loop that write a vertex (XYZF2/XYZ2); ~0u when a register is not one of the above.
inline uint32_t gsPackedVertexRegs(const uint8_t *regs, uint32_t nreg)
{
    uint32_t xyz = 0u;
    for (uint32_t r = 0; r < nreg; ++r)
    {
        if (regs[r] == 0x04u || regs[r] == 0x05u)
            ++xyz;
        else if (!((regs[r] >= 0x01u && regs[r] <= 0x03u) || regs[r] == 0x0Au || regs[r] == 0x0Fu))
            return ~0u;
    }
    return xyz;
}

// Runs `nloop` loops of `nreg` registers from `data`; `tri(const GSVertex *three)` gets every triangle that is drawn
// (ADC clear), in order.
template <typename Tri>
inline void gsDecodePacked(GSPackedState &st, const uint8_t *data, const uint8_t *regs, uint32_t nreg, uint32_t nloop, Tri &&tri)
{
    const uint32_t type = st.type;
    for (uint32_t loop = 0; loop < nloop; ++loop)
        for (uint32_t r = 0; r < nreg; ++r, data += 16)
        {
            uint64_t lo, hi;
            std::memcpy(&lo, data, 8u);
            std::memcpy(&hi, data + 8, 8u);
            switch (regs[r])
            {
            case 0x01:
                st.r = static_cast<uint8_t>(lo & 0xFF);
                st.g = static_cast<uint8_t>((lo >> 32) & 0xFF);
                st.b = static_cast<uint8_t>(hi & 0xFF);
                st.a = static_cast<uint8_t>((hi >> 32) & 0xFF);
                break;
            case 0x02:
            {
                const uint32_t sBits = static_cast<uint32_t>(lo), tBits = static_cast<uint32_t>(lo >> 32);
                const uint32_t qBits = static_cast<uint32_t>(hi);
                std::memcpy(&st.s, &sBits, 4);
                std::memcpy(&st.t, &tBits, 4);
                std::memcpy(&st.q, &qBits, 4);
                if (st.q == 0.0f)
                    st.q = 1.0f;
                break;
            }
            case 0x03:
                st.u = static_cast<uint16_t>(lo & 0x3FFFu);
                st.v = static_cast<uint16_t>((lo >> 32) & 0x3FFFu);
                break;
            case 0x04:
            case 0x05:
            {
                const bool xyzf = regs[r] == 0x04u;
                GSVertex &vtx = st.queue[st.count];
                vtx.x = static_cast<float>(static_cast<uint16_t>(lo & 0xFFFF)) / 16.0f;
                vtx.y = static_cast<float>(static_cast<uint16_t>((lo >> 32) & 0xFFFF)) / 16.0f;
                if (xyzf)
                    vtx.z = st.keepZ ? static_cast<double>(hi & 0x0FFFFFFFu) / 16.0
                                     : static_cast<double>(static_cast<uint32_t>((hi >> 4) & 0xFFFFFF));
                else
                    vtx.z = static_cast<float>(static_cast<uint32_t>(hi & 0xFFFFFFFF));
                vtx.r = st.r;
                vtx.g = st.g;
                vtx.b = st.b;
                vtx.a = st.a;
                vtx.q = st.q;
                vtx.s = st.s;
                vtx.t = st.t;
                vtx.u = st.u;
                vtx.v = st.v;
                vtx.fog = xyzf ? static_cast<uint8_t>((hi >> 36) & 0xFF) : st.fog;
                if (++st.count < 3u)
                    break;
                if (((hi >> 47) & 1) == 0)
                    tri(static_cast<const GSVertex *>(st.queue));
                if (type == GS_PRIM_TRIANGLE)
                    st.count = 0u;
                else
                {
                    if (type == GS_PRIM_TRISTRIP)
                        st.queue[0] = st.queue[1];
                    st.queue[1] = st.queue[2];
                    st.count = 2u;
                }
                break;
            }
            case 0x0A:
                st.fog = static_cast<uint8_t>((hi >> 36) & 0xFF);
                break;
            default: // 0x0F: NOP
                break;
            }
        }
}
