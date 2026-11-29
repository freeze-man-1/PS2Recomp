#include "gs_catalogue.h"

#include "runtime/gs/ps2_gs_memory.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace
{
    constexpr uint32_t kBlocks = 16384u;

    struct Extent
    {
        int32_t w, h;
    };

    // Pixels one 256-byte block holds, per format.
    Extent blockExtent(uint8_t psm)
    {
        switch (psm)
        {
        case 0x02: case 0x0A: case 0x32: case 0x3A: return {16, 8};
        case 0x13: return {16, 16};
        case 0x14: return {32, 16};
        default: return {8, 8};
        }
    }

    // Formats that share a memory arrangement: a write in one reads back unchanged in another of the same group.
    const char *layoutOf(uint8_t psm)
    {
        switch (psm)
        {
        case 0x00: case 0x01: case 0x1B: case 0x24: case 0x2C: return "32";
        case 0x30: case 0x31: return "Z32";
        case 0x02: return "16";
        case 0x0A: return "16S";
        case 0x32: return "Z16";
        case 0x3A: return "Z16S";
        case 0x13: return "8";
        case 0x14: return "4";
        default: return "?";
        }
    }

    const char *psmName(uint8_t psm)
    {
        switch (psm)
        {
        case 0x00: return "CT32";
        case 0x01: return "CT24";
        case 0x02: return "CT16";
        case 0x0A: return "CT16S";
        case 0x13: return "T8";
        case 0x14: return "T4";
        case 0x1B: return "T8H";
        case 0x24: return "T4HL";
        case 0x2C: return "T4HH";
        case 0x30: return "Z32";
        case 0x31: return "Z24";
        case 0x32: return "Z16";
        case 0x3A: return "Z16S";
        default: return "psm?";
        }
    }

    const char *kindName(GSCatalogueBackend::Kind k)
    {
        using K = GSCatalogueBackend::Kind;
        switch (k)
        {
        case K::Initial: return "initial";
        case K::Transfer: return "transfer";
        case K::Color: return "color";
        case K::Depth: return "depth";
        case K::Clear: return "clear";
        case K::LocalCopy: return "localcopy";
        case K::Poke: return "poke";
        case K::Texture: return "texture";
        case K::Clut: return "clut";
        case K::Display: return "display";
        case K::Target: return "target";
        case K::DepthTarget: return "depthtarget";
        case K::Readback: return "readback";
        case K::CopySource: return "copysource";
        case K::Peek: return "peek";
        }
        return "?";
    }

    std::string describe(const GSCatalogueBackend::Surface &s)
    {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "%s %s bp=%u bw=%u", kindName(s.kind), psmName(s.psm), s.base, s.bw);
        return buf;
    }

    // same: the reader sees the writer's pixels in the writer's arrangement. offset: same arrangement and width, other
    // base (a sub-area). reinterpret: anything else.
    const char *relation(const GSCatalogueBackend::Surface &r, const GSCatalogueBackend::Surface &w)
    {
        if (w.kind == GSCatalogueBackend::Kind::Initial)
            return "initial";
        if (r.kind == GSCatalogueBackend::Kind::Clut && r.bw == 0u && std::string(layoutOf(r.psm)) == layoutOf(w.psm) &&
            r.base == w.base)
            return r.psm == w.psm ? "same" : "same-bits";
        const bool sameLayout = std::string(layoutOf(r.psm)) == layoutOf(w.psm);
        if (sameLayout && r.bw == w.bw && r.base == w.base)
            return r.psm == w.psm ? "same" : "same-bits";
        if (sameLayout && r.bw == w.bw)
            return "offset";
        if (sameLayout)
            return "other-width";
        return "reinterpret";
    }

    int32_t clampTo(int32_t v, int32_t lo, int32_t hi) { return std::min(std::max(v, lo), hi); }
}

bool GSCatalogueBackend::Key::operator==(const Key &o) const
{
    return reader.kind == o.reader.kind && reader.psm == o.reader.psm && reader.bw == o.reader.bw &&
           reader.base == o.reader.base && writer.kind == o.writer.kind && writer.psm == o.writer.psm &&
           writer.bw == o.writer.bw && writer.base == o.writer.base;
}

size_t GSCatalogueBackend::KeyHash::operator()(const Key &k) const
{
    uint64_t h = 1469598103934665603ull;
    const uint32_t parts[8] = {uint32_t(k.reader.kind), k.reader.psm, k.reader.bw, k.reader.base,
                               uint32_t(k.writer.kind), k.writer.psm, k.writer.bw, k.writer.base};
    for (uint32_t p : parts)
        h = (h ^ p) * 1099511628211ull;
    return static_cast<size_t>(h);
}

GSCatalogueBackend::GSCatalogueBackend() : m_blocks(kBlocks)
{
    GSMem::InitLookupTables();
}

void GSCatalogueBackend::Initialize(uint8_t *, uint32_t)
{
    m_blocks.assign(kBlocks, Writer{});
}

template <typename Fn>
void GSCatalogueBackend::forBlocks(uint8_t psm, uint32_t base, uint32_t bw, int32_t x0, int32_t y0, int32_t x1, int32_t y1,
                                   Fn &&fn) const
{
    if (x1 < x0 || y1 < y0)
        return;
    const Extent e = blockExtent(psm);
    // Visit one pixel per block: the block grid is aligned to the buffer origin in every format.
    for (int32_t y = y0 - (y0 % e.h); y <= y1; y += e.h)
        for (int32_t x = x0 - (x0 % e.w); x <= x1; x += e.w)
            fn(GSMem::BlockIndex(psm, base, std::max<uint32_t>(bw, 1u), static_cast<uint32_t>(x), static_cast<uint32_t>(y)) % kBlocks);
}

void GSCatalogueBackend::write(const Surface &s, int32_t x0, int32_t y0, int32_t x1, int32_t y1)
{
    forBlocks(s.psm, s.base, s.bw, x0, y0, x1, y1, [&](uint32_t b) { m_blocks[b] = Writer{s, m_frame}; });
}

void GSCatalogueBackend::read(const Surface &s, int32_t x0, int32_t y0, int32_t x1, int32_t y1) const
{
    m_callBlocks.clear();
    std::unordered_map<Key, uint32_t, KeyHash> ages;
    forBlocks(s.psm, s.base, s.bw, x0, y0, x1, y1,
              [&](uint32_t b)
              {
                  const Writer &w = m_blocks[b];
                  const Key key{s, w.surface};
                  ++m_callBlocks[key];
                  uint32_t &age = ages.try_emplace(key, UINT32_MAX).first->second;
                  age = std::min(age, m_frame - w.frame);
              });
    for (const auto &[key, blocks] : m_callBlocks)
    {
        Use &u = m_uses[key];
        ++u.calls;
        u.blocks += blocks;
        u.firstFrame = std::min(u.firstFrame, m_frame);
        u.lastFrame = std::max(u.lastFrame, m_frame);
        u.minAge = std::min(u.minAge, ages[key]);
    }
}

void GSCatalogueBackend::draw(const GSDrawState &state, const GSVertex *v, uint32_t count)
{
    ++m_draws;
    const GSContext &c = state.context;
    const float ofx = static_cast<float>(c.xyoffset.ofx) / 16.0f;
    const float ofy = static_cast<float>(c.xyoffset.ofy) / 16.0f;
    float minX = 1e9f, minY = 1e9f, maxX = -1e9f, maxY = -1e9f;
    float minU = 1e9f, minV = 1e9f, maxU = -1e9f, maxV = -1e9f;
    const float tw = static_cast<float>(1u << std::min<uint32_t>(c.tex0.tw, 10u));
    const float th = static_cast<float>(1u << std::min<uint32_t>(c.tex0.th, 10u));
    for (uint32_t i = 0; i < count; ++i)
    {
        minX = std::min(minX, v[i].x - ofx);
        maxX = std::max(maxX, v[i].x - ofx);
        minY = std::min(minY, v[i].y - ofy);
        maxY = std::max(maxY, v[i].y - ofy);
        float u, t;
        if (state.prim.fst)
        {
            u = static_cast<float>(v[i].u) / 16.0f;
            t = static_cast<float>(v[i].v) / 16.0f;
        }
        else
        {
            const float q = (v[i].q != 0.0f) ? v[i].q : 1.0f;
            u = v[i].s / q * tw;
            t = v[i].t / q * th;
        }
        if (std::isfinite(u) && std::isfinite(t))
        {
            minU = std::min(minU, u);
            maxU = std::max(maxU, u);
            minV = std::min(minV, t);
            maxV = std::max(maxV, t);
        }
    }
    const int32_t x0 = clampTo(static_cast<int32_t>(std::floor(minX)), c.scissor.x0, c.scissor.x1);
    const int32_t x1 = clampTo(static_cast<int32_t>(std::ceil(maxX)) - 1, c.scissor.x0, c.scissor.x1);
    const int32_t y0 = clampTo(static_cast<int32_t>(std::floor(minY)), c.scissor.y0, c.scissor.y1);
    const int32_t y1 = clampTo(static_cast<int32_t>(std::ceil(maxY)) - 1, c.scissor.y0, c.scissor.y1);
    if (x1 < x0 || y1 < y0)
        return;

    if (state.prim.tme && minU <= maxU)
    {
        // The texels the primitive samples, with one texel of margin for filtering, inside the texture.
        const int32_t tx0 = clampTo(static_cast<int32_t>(std::floor(minU)) - 1, 0, static_cast<int32_t>(tw) - 1);
        const int32_t tx1 = clampTo(static_cast<int32_t>(std::ceil(maxU)), 0, static_cast<int32_t>(tw) - 1);
        const int32_t ty0 = clampTo(static_cast<int32_t>(std::floor(minV)) - 1, 0, static_cast<int32_t>(th) - 1);
        const int32_t ty1 = clampTo(static_cast<int32_t>(std::ceil(maxV)), 0, static_cast<int32_t>(th) - 1);
        read(Surface{Kind::Texture, c.tex0.psm, c.tex0.tbw, c.tex0.tbp0}, tx0, ty0, tx1, ty1);
    }

    const bool zte = ((c.test >> 16) & 1u) != 0u;
    const Surface color{Kind::Color, c.frame.psm, static_cast<uint16_t>(c.frame.fbw), c.frame.fbp << 5u};
    const Surface depth{Kind::Depth, c.zbuf.psm, static_cast<uint16_t>(c.frame.fbw), c.zbuf.zbp << 5u};
    const bool colorWrite = c.frame.fbmsk != 0xFFFFFFFFu;
    const bool depthWrite = zte && !c.zbuf.zmask;
    if (colorWrite)
    {
        read(Surface{Kind::Target, color.psm, color.bw, color.base}, x0, y0, x1, y1);
        write(color, x0, y0, x1, y1);
    }
    if (zte)
        read(Surface{Kind::DepthTarget, depth.psm, depth.bw, depth.base}, x0, y0, x1, y1);
    if (depthWrite)
        write(depth, x0, y0, x1, y1);
}

void GSCatalogueBackend::Submit(const GSPrimitiveBatch &batch)
{
    draw(batch.state, batch.vertices.data(), batch.vertexCount);
}

void GSCatalogueBackend::SubmitTriangles(const GSDrawState &state, const GSVertex *vertices, uint32_t count)
{
    for (uint32_t i = 0; i < count; ++i)
        draw(state, vertices + i * 3u, 3u);
}

void GSCatalogueBackend::LoadClut(const GSTex0Reg &tex0, const GSTexClutReg &texclut)
{
    // The front end passes every TEX0 write; load only when the GS would (the CPU backend's rules).
    const bool eightBit = tex0.psm == 0x13 || tex0.psm == 0x1B;
    const bool fourBit = tex0.psm == 0x14 || tex0.psm == 0x24 || tex0.psm == 0x2C;
    if (!eightBit && !fourBit)
        return;
    switch (tex0.cld)
    {
    case 1u: break;
    case 2u: m_clutCbp[0] = tex0.cbp; break;
    case 3u: m_clutCbp[1] = tex0.cbp; break;
    case 4u:
        if (m_clutCbp[0] == tex0.cbp)
            return;
        m_clutCbp[0] = tex0.cbp;
        break;
    case 5u:
        if (m_clutCbp[1] == tex0.cbp)
            return;
        m_clutCbp[1] = tex0.cbp;
        break;
    default: return;
    }
    ++m_cluts;
    if (tex0.csm == 0u)
    {
        // CSM1: 16x16 (8-bit) or 8x2 (4-bit) entries at the CLUT base. They lie in the first page, where every
        // buffer width gives the same blocks, so the width is left open (0).
        read(Surface{Kind::Clut, tex0.cpsm, 0u, tex0.cbp}, 0, 0, eightBit ? 15 : 7, eightBit ? 15 : 1);
    }
    else
    {
        // CSM2: one row of 256 (or 16) entries at (cou, cov) of a buffer cbw wide.
        const int32_t x0 = static_cast<int32_t>(texclut.cou) * 16;
        const int32_t y0 = static_cast<int32_t>(texclut.cov);
        read(Surface{Kind::Clut, tex0.cpsm, texclut.cbw, tex0.cbp}, x0, y0, x0 + (eightBit ? 255 : 15), y0);
    }
}

void GSCatalogueBackend::BeginTransfer(const GSTransferCommand &command)
{
    ++m_transfers;
    const GSBitBltBuf &b = command.bitbltbuf;
    const GSTrxPos &p = command.trxpos;
    const int32_t w = command.trxreg.rrw, h = command.trxreg.rrh;
    if (w == 0 || h == 0)
        return;
    if (command.direction == 0u)
        write(Surface{Kind::Transfer, b.dpsm, b.dbw, b.dbp}, p.dsax, p.dsay, p.dsax + w - 1, p.dsay + h - 1);
    else if (command.direction == 1u)
        read(Surface{Kind::Readback, b.spsm, b.sbw, b.sbp}, p.ssax, p.ssay, p.ssax + w - 1, p.ssay + h - 1);
    else if (command.direction == 2u)
    {
        read(Surface{Kind::CopySource, b.spsm, b.sbw, b.sbp}, p.ssax, p.ssay, p.ssax + w - 1, p.ssay + h - 1);
        write(Surface{Kind::LocalCopy, b.dpsm, b.dbw, b.dbp}, p.dsax, p.dsay, p.dsax + w - 1, p.dsay + h - 1);
    }
}

PresentationFrame GSCatalogueBackend::Present(const GSPresentationRequest &request)
{
    const uint64_t pmode = request.pmode;
    for (int circuit = 0; circuit < 2; ++circuit)
    {
        if (((pmode >> circuit) & 1u) == 0u)
            continue;
        const uint64_t dispfb = circuit == 0 ? request.dispfb1 : request.dispfb2;
        const uint64_t display = circuit == 0 ? request.display1 : request.display2;
        const uint32_t fbp = static_cast<uint32_t>(dispfb & 0x1FFu);
        const uint32_t fbw = static_cast<uint32_t>((dispfb >> 9) & 0x3Fu);
        const uint8_t psm = static_cast<uint8_t>((dispfb >> 15) & 0x1Fu);
        const int32_t dbx = static_cast<int32_t>((dispfb >> 32) & 0x7FFu);
        const int32_t dby = static_cast<int32_t>((dispfb >> 43) & 0x7FFu);
        const uint32_t dw = static_cast<uint32_t>((display >> 32) & 0x0FFFu);
        const uint32_t dh = static_cast<uint32_t>((display >> 44) & 0x07FFu);
        const uint32_t magh = static_cast<uint32_t>((display >> 23) & 0x0Fu);
        const int32_t w = static_cast<int32_t>(std::min<uint32_t>((dw + 1u) / (magh + 1u), 2048u));
        const int32_t h = static_cast<int32_t>(std::min<uint32_t>(dh + 1u, 2048u));
        read(Surface{Kind::Display, psm, static_cast<uint16_t>(fbw), fbp << 5u}, dbx, dby, dbx + w - 1, dby + h - 1);
    }
    return {};
}

bool GSCatalogueBackend::ClearFramebuffer(const GSContext &c, uint32_t)
{
    write(Surface{Kind::Clear, c.frame.psm, static_cast<uint16_t>(c.frame.fbw), c.frame.fbp << 5u}, c.scissor.x0,
          c.scissor.y0, c.scissor.x1, c.scissor.y1);
    return true;
}

uint32_t GSCatalogueBackend::ReadVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y) const
{
    read(Surface{Kind::Peek, static_cast<uint8_t>(psm), static_cast<uint16_t>(bw), base}, int32_t(x), int32_t(y), int32_t(x), int32_t(y));
    return 0u;
}

void GSCatalogueBackend::WriteVram(uint32_t psm, uint32_t base, uint32_t bw, uint32_t x, uint32_t y, uint32_t)
{
    write(Surface{Kind::Poke, static_cast<uint8_t>(psm), static_cast<uint16_t>(bw), base}, int32_t(x), int32_t(y), int32_t(x), int32_t(y));
}

std::string GSCatalogueBackend::report() const
{
    struct Row
    {
        Key key;
        Use use;
    };
    std::vector<Row> rows;
    rows.reserve(m_uses.size());
    for (const auto &[k, u] : m_uses)
        rows.push_back({k, u});
    // Grouped by relation, then by how often the pair occurs.
    const auto rank = [](const Row &r)
    {
        const std::string rel = relation(r.key.reader, r.key.writer);
        return rel == "reinterpret" ? 0 : rel == "other-width" ? 1 : rel == "same-bits" ? 2 : rel == "offset" ? 3 : rel == "same" ? 4 : 5;
    };
    std::sort(rows.begin(), rows.end(), [&](const Row &a, const Row &b)
              {
                  const int ra = rank(a), rb = rank(b);
                  if (ra != rb)
                      return ra < rb;
                  return a.use.calls > b.use.calls;
              });
    std::ostringstream out;
    out << "# frames=" << m_frame << " draws=" << m_draws << " transfers=" << m_transfers << " clut-loads=" << m_cluts
        << " pairs=" << rows.size() << "\n";
    // Patterns: the same pairs without addresses and widths.
    struct Pattern
    {
        uint64_t calls = 0u, blocks = 0u, pairs = 0u;
        uint32_t firstFrame = UINT32_MAX, lastFrame = 0u, minAge = UINT32_MAX;
        std::string example;
    };
    std::vector<std::pair<std::string, Pattern>> patterns;
    {
        std::unordered_map<std::string, size_t> index;
        for (const Row &r : rows)
        {
            const char *rel = relation(r.key.reader, r.key.writer);
            char name[160];
            const char *widths = "";
            if (r.key.reader.bw != r.key.writer.bw && r.key.reader.bw != 0u && std::string(rel) != "initial")
                widths = r.key.reader.bw == 2u * r.key.writer.bw ? " (reader 2x as wide)"
                         : 2u * r.key.reader.bw == r.key.writer.bw ? " (reader half as wide)"
                                                                    : " (other widths)";
            std::snprintf(name, sizeof(name), "%s\t%s %s <- %s %s%s", rel, kindName(r.key.reader.kind), psmName(r.key.reader.psm),
                          kindName(r.key.writer.kind), psmName(r.key.writer.psm), widths);
            auto [it, fresh] = index.try_emplace(name, patterns.size());
            if (fresh)
                patterns.push_back({name, Pattern{}});
            Pattern &p = patterns[it->second].second;
            p.calls += r.use.calls;
            p.blocks += r.use.blocks;
            ++p.pairs;
            p.firstFrame = std::min(p.firstFrame, r.use.firstFrame);
            p.lastFrame = std::max(p.lastFrame, r.use.lastFrame);
            p.minAge = std::min(p.minAge, r.use.minAge);
            if (p.example.empty())
                p.example = describe(r.key.reader) + " <- " + describe(r.key.writer);
        }
    }
    out << "## patterns\n# relation\treader <- writer\tcalls\tblocks\tpairs\tframes\tmin-age\texample\n";
    for (const auto &[name, p] : patterns)
        out << name << '\t' << p.calls << '\t' << p.blocks << '\t' << p.pairs << '\t' << p.firstFrame << '-' << p.lastFrame << '\t'
            << p.minAge << '\t' << p.example << '\n';
    out << "\n## pairs\n# relation\treader\twriter\tcalls\tblocks\tframes\tmin-age\n";
    for (const Row &r : rows)
    {
        out << relation(r.key.reader, r.key.writer) << '\t' << describe(r.key.reader) << '\t' << describe(r.key.writer) << '\t'
            << r.use.calls << '\t' << r.use.blocks << '\t' << r.use.firstFrame << '-' << r.use.lastFrame << '\t' << r.use.minAge
            << '\n';
    }
    return out.str();
}
