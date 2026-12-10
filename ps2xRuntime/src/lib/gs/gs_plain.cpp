// gs_plain.h's arithmetic, in its own translation unit for the same reasons as gs_skin.cpp: no multiply-add
// contraction (the VU rounds every product and sum), and the same code on the VU1 and GS threads.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#include "gs_plain.h"

#include <algorithm>
#include <cstring>

namespace ps2x::plain
{
    using skin::ftoi0;
    using skin::ftoi4;
    using skin::ld;
    using skin::ldi;
    using skin::lo16;

    namespace
    {
        inline V4 q(const uint8_t *v, uint32_t qword)
        {
            V4 r;
            std::memcpy(&r, v + qword * 16u, 16u);
            return r;
        }
        inline int32_t qi(const uint8_t *v, uint32_t qword, int l)
        {
            int32_t w;
            std::memcpy(&w, v + qword * 16u + l * 4, 4u);
            return w;
        }

        // Steps 1 and 2: the colour the projection converts with ftoi0.
        V4 litColour(const uint8_t *v, const Call &c, uint32_t i)
        {
            const uint32_t in = 4u * i;
            V4 C{float(qi(v, in + 2u, 0)), float(qi(v, in + 2u, 1)), float(qi(v, in + 2u, 2)), float(qi(v, in + 2u, 3))};
            const V4 &sc = c.c1019;
            if (c.lightCount == 0u)
                return {C.x * sc.x, C.y * sc.y, C.z * sc.z, C.w * sc.w};
            V4 N{float(qi(v, in + 3u, 0)), float(qi(v, in + 3u, 1)), float(qi(v, in + 3u, 2)), 0.0f};
            N = {N.x * 0.0078125f, N.y * 0.0078125f, N.z * 0.0078125f, 0.0f};
            for (uint32_t l = 0; l < c.lightCount; ++l)
            {
                const Call::Light &L = c.lights[l];
                if (L.type == 2u)
                {
                    C.x += L.colour.x, C.y += L.colour.y, C.z += L.colour.z;
                    continue;
                }
                const float x = N.x * L.dir.x, y = N.y * L.dir.y, z = N.z * L.dir.z;
                float d; // the unrolled loop sums the lanes in a different order for each of 4 vertices
                switch (i & 3u)
                {
                case 0: d = (x + z) + y; break;
                case 1: d = (y + x) + z; break;
                case 2: d = (z + y) + x; break;
                default: d = x + (y + z); break;
                }
                d = std::max(d, 0.0f);
                C.x = (C.x + 0.0f) + L.colour.x * d;
                C.y = (C.y + 0.0f) + L.colour.y * d;
                C.z = (C.z + 0.0f) + L.colour.z * d;
            }
            return {std::min(C.x, 255.0f) * sc.x, std::min(C.y, 255.0f) * sc.y, std::min(C.z, 255.0f) * sc.z,
                    std::min(C.w, 255.0f) * sc.w};
        }

        void projectVertex(const uint8_t *v, const Call &c, uint32_t i, uint8_t *out)
        {
            const Setup &s = c.s;
            const V4 P = q(v, 4u * i), UV = q(v, 4u * i + 1u);
            float qq;
            int32_t xyzf[4];
            if (s.vi12 == 458u)
            {
                const float k = c.c1014.z;
                const float cx = ((s.r31.x + s.r28.x * P.x) + s.r29.x * P.y) + s.r30.x * P.z;
                const float cy = ((s.r31.y + s.r28.y * P.x) + s.r29.y * P.y) + s.r30.y * P.z;
                const float cz = s.r31.z + s.r30.z * P.z;
                const float cw = (((s.r31.w * k) + (s.r28.w * k) * P.x) + (s.r29.w * k) * P.y) + (s.r30.w * k) * P.z;
                qq = k / cw;
                const float offW = c.c1014.w * k, wMax = 255.0f + c.c1014.w * k;
                const float fw = std::min(std::max(cw, offW), wMax);
                xyzf[0] = ftoi4(cx * qq - (0.0f - s.r2.x));
                xyzf[1] = ftoi4(cy * qq - (0.0f - s.r2.y));
                xyzf[2] = ftoi4(cz * qq - (0.0f - s.r2.z));
                xyzf[3] = ftoi4(fw - offW);
            }
            else // 608, inside the guard band
            {
                const V4 cc = clipCoords(s, v, i);
                const float k = c.c1014.z;
                qq = 1.0f / cc.w;
                const float f = std::max(std::min((0.0f - c.c1014.w * k) + cc.w * k, 255.0f), s.r2.w);
                xyzf[0] = ftoi4(s.r2.x + cc.x * qq);
                xyzf[1] = ftoi4(s.r2.y + cc.y * qq);
                xyzf[2] = ftoi4(s.r2.z + s.r31.z * qq);
                xyzf[3] = ftoi4(f);
            }
            const V4 C = litColour(v, c, i);
            const float stq[4] = {UV.x * qq, UV.y * qq, 1.0f * qq, 0.0f};
            const int32_t rgba[4] = {ftoi0(C.x), ftoi0(C.y), ftoi0(C.z), ftoi0(C.w)};
            std::memcpy(out, stq, 16u);
            std::memcpy(out + 16, rgba, 16u);
            std::memcpy(out + 32, xyzf, 16u);
        }
    }

    Setup setupFromMemory(uint8_t *m)
    {
        Setup s{};
        const uint16_t flags = lo16(m, 1023, 0);
        V4 r[4] = {ld(m, 1008), ld(m, 1009), ld(m, 1010), ld(m, 1011)};
        const V4 sc = ld(m, 1015);
        for (int k = 0; k < 4; ++k)
        {
            r[k].z = k == 3 ? 1.0f : 0.0f;
            const float h = r[k].w * 0.5f;
            r[k].x = (r[k].x - h) * sc.x;
            r[k].y = (r[k].y - h) * sc.y;
        }
        r[3].z = r[3].z * sc.z;
        s.r28 = r[0], s.r29 = r[1], s.r30 = r[2], s.r31 = r[3];
        const V4 o = ld(m, 1016), o2 = ld(m, 1017);
        s.r2 = {o.x + o2.x, o.y + o2.y, o.z, 0.0f};
        if (flags & 2u)
            s.vi12 = (flags & 8u) ? ((flags & 4u) ? 987u : 608u) : ((flags & 1u) ? 547u : 506u);
        else
            s.vi12 = (flags & 1u) ? 458u : 422u;
        int32_t w;
        std::memcpy(&w, m + 1023 * 16 + 4, 4u);
        w = (w & ~0xFFFF) | static_cast<int32_t>(s.vi12);
        std::memcpy(m + 1023 * 16 + 4, &w, 4u);
        return s;
    }

    bool prepare(const uint8_t *m, const Setup &s, uint32_t n, Call &c)
    {
        c.s = s;
        c.c1014 = ld(m, 1014), c.c1018 = ld(m, 1018), c.c1019 = ld(m, 1019), c.c1020 = ld(m, 1020);
        c.c1021 = ld(m, 1021), c.c1022 = ld(m, 1022);
        c.n = n;
        c.lightCount = 0u;
        if (c.c1020.w != 0.0f)
            return false; // morphing
        if (s.vi12 != 458u && s.vi12 != 608u)
            return false;
        const V4 L0 = ld(m, 976), L1 = ld(m, 977), L2 = ld(m, 978), L3 = ld(m, 979);
        const float negW = 0.0f - L3.w;
        for (uint32_t rec = 980u;;)
        {
            const uint16_t type = lo16(m, rec, 3);
            if (type == 0u)
                break;
            if ((type != 1u && type != 2u) || c.lightCount == 8u)
                return false;
            const V4 q0 = ld(m, rec), q1 = ld(m, rec + 1u);
            Call::Light &l = c.lights[c.lightCount++];
            l.type = type;
            if (type == 2u)
            {
                l.colour = {q0.x * c.c1020.x, q0.y * c.c1020.x, q0.z * c.c1020.x, 0.0f};
                l.dir = {};
                rec += 1u;
            }
            else
            {
                const V4 d{(L0.x * q1.x + L1.x * q1.y) + L2.x * q1.z, (L0.y * q1.x + L1.y * q1.y) + L2.y * q1.z,
                           (L0.z * q1.x + L1.z * q1.y) + L2.z * q1.z, 0.0f};
                l.dir = {d.x * negW, d.y * negW, d.z * negW, 0.0f};
                l.colour = {q0.x * c.c1020.z, q0.y * c.c1020.z, q0.z * c.c1020.z, 0.0f};
                rec += 2u;
            }
        }
        return true;
    }

    V4 clipCoords(const Setup &s, const uint8_t *v, uint32_t i)
    {
        const V4 P = q(v, 4u * i);
        return {((s.r31.x + s.r28.x * P.x) + s.r29.x * P.y) + s.r30.x * P.z, ((s.r31.y + s.r28.y * P.x) + s.r29.y * P.y) + s.r30.y * P.z,
                0.0f, ((s.r31.w + s.r28.w * P.x) + s.r29.w * P.y) + s.r30.w * P.z};
    }

    bool insideGuardBand(const Call &c, const V4 &cc)
    {
        // CLIP of (x * 1021.y, y * 1022.y, 1021.z + 1022.z * w) against |w|; on the boundary counts as outside here.
        const float tx = cc.x * c.c1021.y, ty = cc.y * c.c1022.y, tz = (0.0f + c.c1021.z) + c.c1022.z * cc.w;
        const float aw = cc.w < 0.0f ? -cc.w : cc.w;
        return tx < aw && tx > -aw && ty < aw && ty > -aw && tz < aw && tz > -aw;
    }

    bool allInside(const Call &c, const uint8_t *v)
    {
        if (c.s.vi12 != 608u)
            return true;
        for (uint32_t i = 0; i < c.n; ++i)
        {
            const V4 cc = clipCoords(c.s, v, i);
            if (!(cc.w > 0.0f) || !insideGuardBand(c, cc))
                return false;
        }
        return true;
    }

    void vertexRange(const uint8_t *v, const Call &c, uint32_t first, uint32_t count, uint8_t *out)
    {
        for (uint32_t i = 0; i < count; ++i)
            projectVertex(v, c, first + i, out + i * 48u);
    }

    void packetTag(const Call &c, uint8_t *out)
    {
        V4 tag = c.c1018;
        const uint32_t x = 0x8000u | c.n;
        std::memcpy(&tag.x, &x, 4u);
        std::memcpy(out, &tag, 16u);
    }

    void writeRecord(const uint8_t *m, uint32_t top, const Call &c, uint8_t *out)
    {
        std::memcpy(out, &c, sizeof(Call));
        std::memcpy(out + sizeof(Call), m + top * 16u, 64u * c.n);
    }

    void buildRecord(const uint8_t *m, uint32_t top, const Call &c, std::vector<uint8_t> &out)
    {
        out.resize(recordSize(c));
        writeRecord(m, top, c, out.data());
    }

    bool decodeRecord(const uint8_t *rec, size_t bytes, std::vector<uint8_t> &packet)
    {
        if (bytes < sizeof(Call))
            return false;
        Call c;
        std::memcpy(static_cast<void *>(&c), rec, sizeof(Call));
        if (bytes != sizeof(Call) + 64u * size_t(c.n))
            return false;
        packet.resize(48u * size_t(c.n));
        vertexRange(rec + sizeof(Call), c, 0u, c.n, packet.data());
        return true;
    }
}
