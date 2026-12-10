// gs_skin.h's arithmetic, in its own translation unit: no multiply-add contraction (the VU rounds every product and
// sum), and the same code for the VU1 and GS threads whatever the including file's flags.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
#include "gs_skin.h"

#include <cmath>

namespace ps2x::skin
{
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
            s.vi12 = (flags & 8u) ? ((flags & 4u) ? 1077u : 698u) : ((flags & 1u) ? 637u : 596u);
        else
            s.vi12 = (flags & 1u) ? 548u : 512u;
        int32_t w;
        std::memcpy(&w, m + 1023 * 16 + 4, 4u);
        w = (w & ~0xFFFF) | static_cast<int32_t>(s.vi12);
        std::memcpy(m + 1023 * 16 + 4, &w, 4u);
        return s;
    }

    Setup setupFromRegisters(const float (&vf)[32][4], const uint8_t *m)
    {
        auto r = [&](int k) { return V4{vf[k][0], vf[k][1], vf[k][2], vf[k][3]}; };
        return {r(28), r(29), r(30), r(31), r(2), lo16(m, 1023, 1)};
    }

    bool prepare(const uint8_t *m, const Setup &s, uint32_t top, uint32_t n, Call &c)
    {
        c.s = s;
        c.c1014 = ld(m, 1014), c.c1018 = ld(m, 1018), c.c1019 = ld(m, 1019), c.c1020 = ld(m, 1020);
        c.c1021 = ld(m, 1021), c.c1022 = ld(m, 1022);
        c.n = n;
        c.top = top;
        if (lo16(m, 980, 3) == 0u || c.c1020.w != 0.0f)
            return false; // lighting off, or morphing
        if (s.vi12 != 548u && s.vi12 != 512u && s.vi12 != 698u)
            return false;
        const V4 L0 = ld(m, 976), L1 = ld(m, 977), L2 = ld(m, 978), L3 = ld(m, 979);
        const float negW = 0.0f - L3.w;
        c.lightCount = 0u;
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

    Skinned skinVertex(const uint8_t *m, const Call &c, uint32_t i)
    {
        const uint32_t in = c.top + 5u * i;
        const V4 P = ld(m, in), UV = ld(m, in + 1u);
        V4 C{float(ldi(m, in + 2u, 0)), float(ldi(m, in + 2u, 1)), float(ldi(m, in + 2u, 2)), float(ldi(m, in + 2u, 3))};
        V4 N{float(ldi(m, in + 3u, 0)), float(ldi(m, in + 3u, 1)), float(ldi(m, in + 3u, 2)), float(ldi(m, in + 3u, 3))};
        N = {N.x * 0.0078125f, N.y * 0.0078125f, N.z * 0.0078125f, N.w * 0.0078125f};
        const V4 W0 = ld(m, in + 4u);
        const V4 W{daz(W0.x), daz(W0.y), daz(W0.z), daz(W0.w)};
        const uint16_t b[4] = {lo16(m, in + 4u, 0), lo16(m, in + 4u, 1), lo16(m, in + 4u, 2), lo16(m, in + 4u, 3)};
        V4 M[4];
        for (uint32_t r = 0; r < 4u; ++r)
        {
            const V4 a = ld(m, 696u + r + b[0]), bb = ld(m, 696u + r + b[1]), cc = ld(m, 696u + r + b[2]), d = ld(m, 696u + r + b[3]);
            for (int k = 0; k < 4; ++k)
                (&M[r].x)[k] = ((lane(a, k) * W.x + lane(bb, k) * W.y) + lane(cc, k) * W.z) + lane(d, k) * W.w;
        }
        Skinned o;
        for (int k = 0; k < 4; ++k)
        {
            (&o.p.x)[k] = ((lane(M[3], k) + lane(M[0], k) * P.x) + lane(M[1], k) * P.y) + lane(M[2], k) * P.z;
            (&o.n.x)[k] = (lane(M[0], k) * N.x + lane(M[1], k) * N.y) + lane(M[2], k) * N.z;
        }
        o.uv = {UV.x + 0.0f, UV.y + 0.0f, UV.z + 0.0f, UV.w + 0.0f}; // the program copies with an add: -0 becomes +0
        for (uint32_t l = 0; l < c.lightCount; ++l)
        {
            const Call::Light &L = c.lights[l];
            if (L.type == 2u)
            {
                C.x += L.colour.x, C.y += L.colour.y, C.z += L.colour.z;
                continue;
            }
            const float x = o.n.x * L.dir.x, y = o.n.y * L.dir.y, z = o.n.z * L.dir.z;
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
        const V4 &sc = c.c1019;
        o.colour = {std::min(C.x, 255.0f) * sc.x, std::min(C.y, 255.0f) * sc.y, std::min(C.z, 255.0f) * sc.z, std::min(C.w, 255.0f) * sc.w};
        return o;
    }

    V4 clipCoords(const Setup &s, const V4 &P)
    {
        return {((s.r31.x + s.r28.x * P.x) + s.r29.x * P.y) + s.r30.x * P.z, ((s.r31.y + s.r28.y * P.x) + s.r29.y * P.y) + s.r30.y * P.z,
                0.0f, ((s.r31.w + s.r28.w * P.x) + s.r29.w * P.y) + s.r30.w * P.z};
    }

    bool insideGuardBand(const Call &c, const V4 &cc)
    {
        const float tx = cc.x * c.c1021.y, ty = cc.y * c.c1022.y, tz = (0.0f + c.c1021.z) + c.c1022.z * cc.w;
        const float aw = cc.w < 0.0f ? -cc.w : cc.w;
        return tx < aw && tx > -aw && ty < aw && ty > -aw && tz < aw && tz > -aw;
    }

    void projectVertex(const Call &c, const Skinned &v, uint8_t *out)
    {
        const Setup &s = c.s;
        float q;
        int32_t xyzf[4];
        if (s.vi12 == 548u)
        {
            const float k = c.c1014.z;
            const V4 P = v.p;
            const float cx = ((s.r31.x + s.r28.x * P.x) + s.r29.x * P.y) + s.r30.x * P.z;
            const float cy = ((s.r31.y + s.r28.y * P.x) + s.r29.y * P.y) + s.r30.y * P.z;
            const float cz = s.r31.z + s.r30.z * P.z;
            const float cw = (((s.r31.w * k) + (s.r28.w * k) * P.x) + (s.r29.w * k) * P.y) + (s.r30.w * k) * P.z;
            q = k / cw;
            const float offW = c.c1014.w * k, wMax = 255.0f + c.c1014.w * k;
            const float fw = std::min(std::max(cw, offW), wMax);
            xyzf[0] = ftoi4(cx * q - (0.0f - s.r2.x));
            xyzf[1] = ftoi4(cy * q - (0.0f - s.r2.y));
            xyzf[2] = ftoi4(cz * q - (0.0f - s.r2.z));
            xyzf[3] = ftoi4(fw - offW);
        }
        else if (s.vi12 == 512u)
        {
            const V4 P = v.p;
            const float cx = ((s.r31.x + s.r28.x * P.x) + s.r29.x * P.y) + s.r30.x * P.z;
            const float cy = ((s.r31.y + s.r28.y * P.x) + s.r29.y * P.y) + s.r30.y * P.z;
            const float cz = s.r31.z + s.r30.z * P.z;
            const float cw = ((s.r31.w + s.r28.w * P.x) + s.r29.w * P.y) + s.r30.w * P.z;
            q = 1.0f / cw;
            xyzf[0] = ftoi4(s.r2.x + cx * q);
            xyzf[1] = ftoi4(s.r2.y + cy * q);
            xyzf[2] = ftoi4(s.r2.z + cz * q);
            xyzf[3] = 0;
        }
        else // 698, no vertex outside the guard band
        {
            const V4 cc = clipCoords(s, v.p);
            const float k = c.c1014.z;
            q = 1.0f / cc.w;
            const float f = std::max(std::min((0.0f - c.c1014.w * k) + cc.w * k, 255.0f), s.r2.w);
            xyzf[0] = ftoi4(s.r2.x + cc.x * q);
            xyzf[1] = ftoi4(s.r2.y + cc.y * q);
            xyzf[2] = ftoi4(s.r2.z + s.r31.z * q);
            xyzf[3] = ftoi4(f);
        }
        const float stq[4] = {v.uv.x * q, v.uv.y * q, 1.0f * q, 0.0f};
        const int32_t rgba[4] = {ftoi0(v.colour.x), ftoi0(v.colour.y), ftoi0(v.colour.z), ftoi0(v.colour.w)};
        std::memcpy(out, stq, 16u);
        std::memcpy(out + 16, rgba, 16u);
        std::memcpy(out + 32, xyzf, 16u);
    }

    void vertexPacket(const uint8_t *m, const Call &c, uint32_t i, uint8_t *out)
    { projectVertex(c, skinVertex(m, c, i), out); }

    void unwrappedXYW(const Call &c, const Skinned &v, float out[3])
    {
        const V4 cc = clipCoords(c.s, v.p);
        const float q = 1.0f / cc.w;
        out[0] = c.s.r2.x + cc.x * q;
        out[1] = c.s.r2.y + cc.y * q;
        out[2] = cc.w;
    }

    void vertexRange(const uint8_t *m, const Call &c, uint32_t first, uint32_t count, uint8_t *out)
    {
        if (c.s.vi12 != 698u)
        {
            for (uint32_t i = 0; i < count; ++i)
                vertexPacket(m, c, first + i, out + i * 48u);
            return;
        }
        // Whether vertices first - 2 .. first + count - 1 are outside: a triangle ends at its last vertex.
        const uint32_t from = first >= 2u ? first - 2u : 0u;
        bool outside[1024 + 2];
        for (uint32_t i = from; i < first + count; ++i)
        {
            const Skinned v = skinVertex(m, c, i);
            const V4 cc = clipCoords(c.s, v.p);
            outside[i - from] = !(cc.w > 0.0f) || !insideGuardBand(c, cc);
            if (i >= first)
                projectVertex(c, v, out + (i - first) * 48u);
        }
        for (uint32_t i = std::max(first, 2u); i < first + count; ++i)
            if (outside[i - from] || outside[i - 1u - from] || outside[i - 2u - from])
            {
                uint8_t *w3 = out + (i - first) * 48u + 44u; // XYZF's last word: ADC is bit 15
                uint32_t v;
                std::memcpy(&v, w3, 4u);
                v |= 0x8000u;
                std::memcpy(w3, &v, 4u);
            }
    }

    void packetTag(const Call &c, uint8_t *out)
    {
        V4 tag = c.c1018;
        const uint32_t x = 0x8000u | c.n;
        std::memcpy(&tag.x, &x, 4u);
        std::memcpy(out, &tag, 16u);
    }

    size_t recordSize(const uint8_t *m, const Call &c, uint32_t &boneLo, uint32_t &boneHi)
    {
        // Only the low 10 bits of an index matter (VU addresses wrap at 1024 qwords); the bits above are the
        // weight's mantissa.
        uint32_t lo = 0xFFFFu, hi = 0u;
        for (uint32_t i = 0; i < c.n; ++i)
            for (int l = 0; l < 4; ++l)
            {
                const uint32_t b = (696u + lo16(m, c.top + 5u * i + 4u, l)) & 0x3FFu;
                lo = std::min(lo, b);
                hi = std::max(hi, b + 4u);
            }
        if (hi > 1024u || lo < 5u * c.n)
            return 0u;
        boneLo = lo, boneHi = hi;
        return sizeof(RecordHeader) + static_cast<size_t>(hi - lo) * 16u + static_cast<size_t>(c.n) * 80u;
    }

    void writeRecord(const uint8_t *m, const Call &c, uint32_t lo, uint32_t hi, uint8_t *out)
    {
        RecordHeader h{c, lo, hi};
        h.call.top = 0u;
        std::memcpy(out, &h, sizeof(h));
        uint8_t *p = out + sizeof(h);
        std::memcpy(p, m + lo * 16u, (hi - lo) * 16u); // hi <= 1024: no wrap
        p += (hi - lo) * 16u;
        const uint32_t first = std::min<uint32_t>(5u * c.n, 1024u - (c.top & 0x3FFu));
        std::memcpy(p, m + (c.top & 0x3FFu) * 16u, first * 16u);
        std::memcpy(p + first * 16u, m, (5u * c.n - first) * 16u);
    }

    bool buildRecord(const uint8_t *m, const Call &c, std::vector<uint8_t> &out)
    {
        uint32_t lo, hi;
        const size_t bytes = recordSize(m, c, lo, hi);
        if (bytes == 0u)
            return false;
        out.resize(bytes);
        writeRecord(m, c, lo, hi, out.data());
        return true;
    }

    namespace
    {
        // A record's parts; false when its sizes do not add up.
        bool parse(const uint8_t *rec, size_t bytes, RecordHeader &h, const uint8_t *&bones, const uint8_t *&verts)
        {
            if (bytes < sizeof(h))
                return false;
            std::memcpy(&h, rec, sizeof(h));
            const Call &c = h.call;
            if (h.boneHi > 1024u || h.boneLo > h.boneHi || h.boneLo < 5u * c.n)
                return false;
            const size_t nb = static_cast<size_t>(h.boneHi - h.boneLo) * 16u, nv = static_cast<size_t>(c.n) * 80u;
            if (bytes != sizeof(h) + nb + nv && bytes != sizeof(h) + nb + nv + static_cast<size_t>(c.n) * 48u)
                return false;
            bones = rec + sizeof(h);
            verts = bones + nb;
            return true;
        }
    }

    bool decodeVertices(const uint8_t *rec, size_t bytes, uint8_t *scratch, uint32_t count, uint8_t *out, float *xyw)
    {
        RecordHeader h;
        const uint8_t *bones, *verts;
        if (!parse(rec, bytes, h, bones, verts) || count > h.call.n)
            return false;
        std::memcpy(scratch + h.boneLo * 16u, bones, static_cast<size_t>(h.boneHi - h.boneLo) * 16u);
        std::memcpy(scratch, verts, static_cast<size_t>(count) * 80u);
        const bool unwrapped = xyw && h.call.s.vi12 == 698u;
        for (uint32_t i = 0; i < count; ++i)
        {
            const Skinned v = skinVertex(scratch, h.call, i);
            projectVertex(h.call, v, out + i * 48u);
            if (unwrapped)
                unwrappedXYW(h.call, v, xyw + 3u * i);
        }
        return unwrapped;
    }

    uint32_t appendGpu(const uint8_t *rec, size_t bytes, uint32_t ofx, uint32_t ofy, Words &data, Words &slots)
    {
        RecordHeader h;
        const uint8_t *bones, *verts;
        if (!parse(rec, bytes, h, bones, verts) || h.call.n < 3u || h.call.lightCount > 8u)
            return 0u;
        const Call &c = h.call;
        const uint32_t hdr = static_cast<uint32_t>(data.size() / 4u);
        const uint32_t palette = hdr + kGpuHeaderTexels;
        const uint32_t vtx = palette + (h.boneHi - h.boneLo);
        data.resize(static_cast<size_t>(vtx + 5u * c.n) * 4u);
        uint32_t *d = data.data() + static_cast<size_t>(hdr) * 4u;
        std::memset(d, 0, kGpuHeaderTexels * 16u);
        auto put = [d](uint32_t texel, const V4 &v) { std::memcpy(d + texel * 4u, &v, 16u); };
        put(0u, c.s.r28), put(1u, c.s.r29), put(2u, c.s.r30), put(3u, c.s.r31), put(4u, c.s.r2);
        put(5u, c.c1014), put(6u, c.c1019);
        d[28] = c.s.vi12;
        d[29] = c.lightCount;
        d[30] = palette - h.boneLo; // the shader adds a row's VU address
        d[31] = (ofx & 0xFFFFu) | (ofy << 16);
        for (uint32_t l = 0; l < c.lightCount; ++l)
        {
            V4 colour = c.lights[l].colour;
            std::memcpy(&colour.w, &c.lights[l].type, 4u);
            put(8u + 2u * l, colour);
            put(9u + 2u * l, c.lights[l].dir);
        }
        std::memcpy(d + kGpuHeaderTexels * 4u, bones, static_cast<size_t>(h.boneHi - h.boneLo) * 16u);
        std::memcpy(data.data() + static_cast<size_t>(vtx) * 4u, verts, static_cast<size_t>(c.n) * 80u);
        const uint32_t tris = c.n - 2u;
        const size_t at = slots.size();
        slots.resize(at + static_cast<size_t>(tris) * 6u);
        uint32_t *s = slots.data() + at;
        for (uint32_t t = 0; t < tris; ++t)
            for (uint32_t k = 0; k < 3u; ++k, s += 2)
                s[0] = vtx + 5u * (t + k), s[1] = hdr;
        return 3u * tris;
    }

    Bounds screenBounds(const uint8_t *rec, size_t bytes, float out[4])
    {
        RecordHeader h;
        const uint8_t *bones, *verts;
        if (!parse(rec, bytes, h, bones, verts))
            return kUnbounded;
        const Call &c = h.call;
        const Setup &s = c.s;
        if (s.vi12 != 548u && s.vi12 != 512u && s.vi12 != 698u)
            return kUnbounded;
        struct Box
        {
            uint32_t row;
            float lo[3], hi[3];
        };
        constexpr uint32_t kMaxBones = 48u;
        Box boxes[kMaxBones];
        uint32_t nb = 0u;
        // Bone ids by palette row, cleared only over the palette the record carries.
        const uint32_t span = h.boneHi - h.boneLo;
        if (span > 1024u)
            return kUnbounded;
        int8_t id[1024];
        std::memset(id, -1, span);
        float sumLo = 1.0f, sumHi = 1.0f;
        // Neighbouring strip vertices mostly carry the same bone word: its boxes (and checks) are then the last one's.
        uint8_t prevWord[16];
        int8_t prevIds[4] = {-1, -1, -1, -1};
        uint32_t prevCount = 0u;
        for (uint32_t i = 0; i < c.n; ++i)
        {
            const uint8_t *v = verts + i * 80u;
            float P[4];
            std::memcpy(P, v, 16u);
            if (i == 0u || std::memcmp(prevWord, v + 64, 16u) != 0)
            {
                float W[4];
                uint32_t B[4];
                std::memcpy(W, v + 64, 16u);
                std::memcpy(B, v + 64, 16u);
                std::memcpy(prevWord, v + 64, 16u);
                float sum = 0.0f;
                prevCount = 0u;
                for (int k = 0; k < 4; ++k)
                {
                    const float w = daz(W[k]);
                    if (!(w >= 0.0f))
                        return kUnbounded;
                    sum += w;
                    if (w == 0.0f)
                        continue;
                    const uint32_t row = (696u + (B[k] & 0xFFFFu)) & 0x3FFu;
                    if (row < h.boneLo || row + 4u > h.boneHi)
                        return kUnbounded;
                    int8_t &slot = id[row - h.boneLo];
                    if (slot < 0)
                    {
                        if (nb == kMaxBones)
                            return kUnbounded;
                        slot = static_cast<int8_t>(nb);
                        boxes[nb] = {row, {P[0], P[1], P[2]}, {P[0], P[1], P[2]}};
                        ++nb;
                    }
                    prevIds[prevCount++] = slot;
                }
                sumLo = std::min(sumLo, sum);
                sumHi = std::max(sumHi, sum);
            }
            for (uint32_t k = 0; k < prevCount; ++k)
            {
                Box &b = boxes[prevIds[k]];
                for (int a = 0; a < 3; ++a)
                    b.lo[a] = std::min(b.lo[a], P[a]), b.hi[a] = std::max(b.hi[a], P[a]);
            }
        }
        if (nb == 0u)
            return kUnbounded;
        // World-space box: each bone's box through that bone (centre and extent, Arvo).
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        for (uint32_t j = 0; j < nb; ++j)
        {
            const Box &b = boxes[j];
            V4 R[4];
            for (uint32_t r = 0; r < 4u; ++r)
                std::memcpy(&R[r], bones + (b.row + r - h.boneLo) * 16u, 16u);
            const float cx = (b.lo[0] + b.hi[0]) * 0.5f, cy = (b.lo[1] + b.hi[1]) * 0.5f, cz = (b.lo[2] + b.hi[2]) * 0.5f;
            const float ex = (b.hi[0] - b.lo[0]) * 0.5f, ey = (b.hi[1] - b.lo[1]) * 0.5f, ez = (b.hi[2] - b.lo[2]) * 0.5f;
            for (int a = 0; a < 3; ++a)
            {
                const float ctr = lane(R[3], a) + lane(R[0], a) * cx + lane(R[1], a) * cy + lane(R[2], a) * cz;
                const float ext = std::fabs(lane(R[0], a)) * ex + std::fabs(lane(R[1], a)) * ey + std::fabs(lane(R[2], a)) * ez;
                lo[a] = std::min(lo[a], ctr - ext);
                hi[a] = std::max(hi[a], ctr + ext);
            }
        }
        // Weights summing to s scale the blend about the origin: the box at the smallest and largest sum.
        float wlo[3], whi[3];
        for (int a = 0; a < 3; ++a)
        {
            const float pts[4] = {lo[a] * sumLo, lo[a] * sumHi, hi[a] * sumLo, hi[a] * sumHi};
            wlo[a] = std::min(std::min(pts[0], pts[1]), std::min(pts[2], pts[3]));
            whi[a] = std::max(std::max(pts[0], pts[1]), std::max(pts[2], pts[3]));
            const float slack = (std::fabs(wlo[a]) + std::fabs(whi[a])) * 1e-4f; // rounding of the sums above
            wlo[a] -= slack, whi[a] += slack;
        }
        // Projection (548 and 512 both put X at cx / cw + r2.x): every corner on the same side of the camera.
        float x0 = 1e30f, y0 = 1e30f, x1 = -1e30f, y1 = -1e30f;
        int side = 0;
        bool straddles = false;
        uint32_t outAll = 0x3Fu; // guard-band planes every corner is outside of (698)
        for (int k = 0; k < 8; ++k)
        {
            const float X = (k & 1) ? whi[0] : wlo[0], Y = (k & 2) ? whi[1] : wlo[1], Z = (k & 4) ? whi[2] : wlo[2];
            const float cx = s.r31.x + s.r28.x * X + s.r29.x * Y + s.r30.x * Z;
            const float cy = s.r31.y + s.r28.y * X + s.r29.y * Y + s.r30.y * Z;
            const float cw = s.r31.w + s.r28.w * X + s.r29.w * Y + s.r30.w * Z;
            if (s.vi12 == 698u)
            {
                // insideGuardBand's tests, each as its two linear halves (outside both = outside against |w|).
                const float t3[3] = {cx * c.c1021.y, cy * c.c1022.y, (0.0f + c.c1021.z) + c.c1022.z * cw};
                uint32_t o = 0u;
                for (int a = 0; a < 3; ++a)
                {
                    if (t3[a] > cw && t3[a] > -cw)
                        o |= 1u << (2 * a);
                    if (t3[a] < cw && t3[a] < -cw)
                        o |= 2u << (2 * a);
                }
                outAll &= o;
            }
            const int sd = cw > 1e-6f ? 1 : cw < -1e-6f ? -1 : 0;
            if (sd == 0 || (side != 0 && sd != side))
                straddles = true;
            side = sd;
            if (straddles)
                continue;
            const float px = cx / cw + s.r2.x, py = cy / cw + s.r2.y;
            x0 = std::min(x0, px), x1 = std::max(x1, px);
            y0 = std::min(y0, py), y1 = std::max(y1, py);
        }
        if (s.vi12 == 698u && outAll != 0u)
            return kInvisible;
        if (straddles)
            return kUnbounded;
        // The packet's 12.4 coordinates would wrap (698 is drawn unwrapped, clipped by the GPU).
        if (s.vi12 != 698u && !(x0 >= 0.0f && y0 >= 0.0f && x1 < 4095.0f && y1 < 4095.0f))
            return kUnbounded;
        if (!(x0 > -1.0e6f && y0 > -1.0e6f && x1 < 1.0e6f && y1 < 1.0e6f))
            return kUnbounded;
        // 698 with every corner behind the camera: the program never draws it this way (no vertex inside), and the
        // guard test above has caught it in this game; anything else behind the camera is not drawn unclipped.
        if (s.vi12 == 698u && side < 0)
            return kUnbounded;
        out[0] = x0, out[1] = y0, out[2] = x1, out[3] = y1;
        return kBounded;
    }

    bool decodeRecord(const uint8_t *rec, size_t bytes, uint8_t *scratch, std::vector<uint8_t> &packet, std::vector<float> *xyw)
    {
        RecordHeader h;
        if (bytes < sizeof(h))
            return false;
        std::memcpy(&h, rec, sizeof(h));
        const Call &c = h.call;
        const size_t bones = static_cast<size_t>(h.boneHi - h.boneLo) * 16u, verts = static_cast<size_t>(c.n) * 80u;
        const size_t expected = static_cast<size_t>(c.n) * 48u; // PS2X_GPU_SKIN_CHECK=1 appends the packet
        if ((bytes != sizeof(h) + bones + verts && bytes != sizeof(h) + bones + verts + expected) || h.boneHi > 1024u ||
            h.boneLo < 5u * c.n || h.boneLo > h.boneHi)
            return false;
        std::memcpy(scratch + h.boneLo * 16u, rec + sizeof(h), bones);
        std::memcpy(scratch, rec + sizeof(h) + bones, verts);
        packet.resize(expected);
        const bool unwrapped = xyw && c.s.vi12 == 698u;
        if (xyw)
            xyw->resize(unwrapped ? 3u * c.n : 0u);
        for (uint32_t i = 0; i < c.n; ++i)
        {
            const Skinned v = skinVertex(scratch, c, i);
            projectVertex(c, v, packet.data() + i * 48u);
            if (unwrapped)
                unwrappedXYW(c, v, xyw->data() + 3u * i);
        }
        if (bytes == sizeof(h) + bones + verts + expected)
        {
            static uint64_t checked = 0u, bad = 0u;
            ++checked;
            if (std::memcmp(packet.data(), rec + sizeof(h) + bones + verts, expected) != 0 && bad++ < 10u)
                std::fprintf(stderr, "[gpuskin] record decodes differently from VU memory (%u vertices)\n", c.n);
            if ((checked & 0xFFFFu) == 0u)
                std::fprintf(stderr, "[gpuskin] check: %llu records, %llu differ\n", (unsigned long long)checked, (unsigned long long)bad);
        }
        return true;
    }
}
