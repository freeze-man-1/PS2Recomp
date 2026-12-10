#include "runtime/ps2_vu1.h"
#include "runtime/gs/ps2_gif_arbiter.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_widescreen.h"
#include "runtime/ps2_memory.h"
#include "ps2_vu1_detail.h"
#include "ps2_vu1_native.h"
#include "programs/auto_common.h"
#include "../gs/gs_plain.h"
#include "../gs/gs_skin.h"

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <ps2_log.h>
#include <vector>
#include <map>
#include <string>
#include <unordered_map>
#include <string>
#include <xmmintrin.h>

namespace
{
    constexpr uint8_t laneForComponent(uint32_t component)
    {
        return static_cast<uint8_t>(1u << (3u - component));
    }

    // PS2X_VU1_VERIFY: records PATH1 packets, and holds back the native run's copies.
    struct KickCapture
    {
        std::vector<std::vector<uint8_t>> packets;
        bool submit = true;
    };
    KickCapture *s_kickCapture = nullptr;
    // Whether an enabled D or T halt could happen: only if some instruction in micro memory carries that bit.
    // Scanned once per micro-memory generation, and only while the game has a halt enabled.
    bool mayHalt(const VU1State &state, const uint8_t *code, uint32_t codeSize, uint64_t generation)
    {
        if (!state.dBitEnabled && !state.tBitEnabled)
            return false;
        static uint64_t seen = ~0ull;
        static const uint8_t *seenCode = nullptr;
        static uint32_t bits = 0u; // the D and T bits of all upper instruction words
        if (seen != generation || seenCode != code)
        {
            seen = generation;
            seenCode = code;
            bits = 0u;
            for (uint32_t i = 4u; i + 4u <= codeSize; i += 8u)
            {
                uint32_t upper;
                std::memcpy(&upper, code + i, 4u);
                bits |= upper & 0x18000000u;
            }
        }
        return (state.dBitEnabled && (bits & 0x10000000u)) || (state.tBitEnabled && (bits & 0x08000000u));
    }
    bool s_interpretOnly = false; // a verify run needs the interpreter itself, not a translated program
    uint32_t (*s_kickPath1)(void *owner, uint32_t qwordAddress) = nullptr;

    // Whether the VU1 program running now draws 3D: a translated RenderWare program (programs/program_list.inc) other
    // than im2d* and nullStub. Hand ports (sprite_triangles) and unknown programs count as 2D. Widescreen squeezes 2D.
    bool s_program3D = false;
    bool drawsIn3D(const char *name)
    {
        return name && std::strncmp(name, "im2d", 4) != 0 && std::strcmp(name, "nullStub") != 0;
    }
    void noteProgram(const char *name, bool is3D)
    {
        s_program3D = is3D;
        if (ps2x::widescreen::enabled() && std::getenv("PS2X_WIDESCREEN_LOG"))
        {
            static std::map<std::string, int> s_seen;
            const std::string key = name ? name : "(unknown)";
            if (s_seen[key]++ == 0)
                std::fprintf(stderr, "[widescreen] VU1 program %s: %s\n", key.c_str(), is3D ? "3D" : "2D");
        }
    }

    void submitPath1(PS2Memory *memory, GS *gs, const uint8_t *data, uint32_t bytes)
    {
        if (s_kickCapture)
        {
            s_kickCapture->packets.emplace_back(data, data + bytes);
            if (!s_kickCapture->submit)
                return;
        }
        ps2x::widescreen::setKick3D(s_program3D);
        if (memory)
            memory->submitGifPacket(GifPathId::Path1, data, bytes);
        else if (gs)
            gs->processGIFPacket(data, bytes);
        ps2x::widescreen::setKick3D(false);
    }

    // PS2X_VU1_DUMP=file: raw record of the first runs of every program, for ps2x_vu1check. 16 KB of micro memory, then
    // records: tag ('S'tart, 'R'esume, 'E'nd) | program hash << 8, pc, top, itop, vf, vi, data memory.
    void dumpRun(const char *tag, const uint8_t *code, const uint8_t *data, const VU1State &st, uint32_t pc, uint32_t top, uint32_t itop)
    {
        static std::FILE *file = []() -> std::FILE * { const char *e = std::getenv("PS2X_VU1_DUMP"); return e ? std::fopen(e, "wb") : nullptr; }();
        if (!file)
            return;
        static std::map<uint32_t, uint32_t> counts; // per program: 120 from its first runs, then every 50th run
        const uint32_t program = uint32_t(ps2x::vu1::hashBytes(code, 0x200u)) << 8;
        uint32_t &count = counts[program];
        if (tag[0] != 'E')
            ++count;
        if (count > 20000u || (count > 120u && count % 400u >= 8u))
            return;
        static bool first = true;
        if (first)
            std::fwrite(code, 1, 16384, file);
        first = false;
        const uint32_t head[4] = {uint32_t(uint8_t(tag[0])) | program, pc, top, itop};
        std::fwrite(head, 1, 16, file);
        std::fwrite(st.vf, 1, 512, file);
        for (int i = 0; i < 16; ++i) { const int32_t v = st.vi[i]; std::fwrite(&v, 1, 4, file); }
        std::fwrite(data, 1, 16384, file);
        std::fflush(file);
    }

    void clearXgkick(auto &kick)
    {
        // Leave the 64 KB packet buffer alone: only bytes below copiedBytes are ever read.
        kick.sourceAddress = 0u;
        kick.totalBytes = 0u;
        kick.copiedBytes = 0u;
        kick.currentTagEnd = 0u;
        kick.cycleCredit = 0u;
        kick.issueCycle = 0u;
        kick.active = false;
        kick.currentTagEop = false;
    }

    void reportVerifyMismatch(const char *program, const char *what, uint32_t index, uint64_t native, uint64_t interpreter)
    {
        static std::map<std::string, uint32_t> reports; // per kind, so a frequent one does not hide the others
        if (reports[std::string(program) + what]++ < 100u)
            std::fprintf(stderr, "[vu1-verify] MISMATCH %s %s[%u] native=%llx interp=%llx\n", program, what, index,
                         (unsigned long long)native, (unsigned long long)interpreter);
    }
}

void VU1Interpreter::addVfRead(InstructionUsage &usage, uint8_t reg, uint8_t lanes)
{
    if (lanes == 0u)
        return;
    for (uint32_t index = 0; index < usage.vfReadCount; ++index)
    {
        if (usage.vfRead[index].reg == reg)
        {
            usage.vfRead[index].lanes |= lanes;
            return;
        }
    }
    if (usage.vfReadCount < usage.vfRead.size())
        usage.vfRead[usage.vfReadCount++] = {reg, lanes};
}

void VU1Interpreter::addVfWrite(InstructionUsage &usage, uint8_t reg, uint8_t lanes)
{
    if (reg == 0u || lanes == 0u)
        return;
    if (usage.vfWrite.reg == 0u)
        usage.vfWrite = {reg, lanes};
    else if (usage.vfWrite.reg == reg)
        usage.vfWrite.lanes |= lanes;
}

uint8_t VU1Interpreter::vfReadLanes(const InstructionUsage &usage, uint8_t reg)
{
    for (uint32_t index = 0; index < usage.vfReadCount; ++index)
    {
        if (usage.vfRead[index].reg == reg)
            return usage.vfRead[index].lanes;
    }
    return 0u;
}

VU1Interpreter::VU1Interpreter(Unit unit)
    : m_unit(unit)
{
    // PATH1 packet from VU data memory for native programs, with progressXgkick()'s error handling.
    s_kickPath1 =
             [](void *owner, uint32_t qwordAddress) -> uint32_t
             {
                 auto &self = *static_cast<VU1Interpreter *>(owner);
                 const uint32_t size = self.m_activeVuDataSize;
                 const uint32_t base = (qwordAddress * 16u) % size;
                 uint32_t end = 0u;
                 for (bool eop = false; !eop;)
                 {
                     if (end > XgkickPipeline::kBufferSize - 16u)
                     {
                         self.reportReservedInstruction(false, 0xFFFFFFFBu);
                         return 0u;
                     }
                     uint64_t tagLo = 0;
                     std::memcpy(&tagLo, self.m_activeVuData + (base + end) % size, sizeof(tagLo));
                     const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
                     const uint32_t format = static_cast<uint32_t>((tagLo >> 58) & 0x3u);
                     uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
                     if (nreg == 0u)
                         nreg = 16u;
                     uint64_t bytes = 16u;
                     if (format == 0u)
                         bytes += static_cast<uint64_t>(nloop) * nreg * 16u;
                     else if (format == 1u)
                         bytes += ((static_cast<uint64_t>(nloop) * nreg + 1u) & ~1ull) * 8u;
                     else
                         bytes += static_cast<uint64_t>(nloop) * 16u;
                     if (bytes > XgkickPipeline::kBufferSize - end)
                     {
                         self.reportReservedInstruction(false, 0xFFFFFFFBu);
                         return 0u;
                     }
                     end += static_cast<uint32_t>(bytes);
                     eop = ((tagLo >> 15) & 1u) != 0u;
                 }
                 if (base + end <= size)
                 {
                     submitPath1(self.m_activeMemory, self.m_activeGs, self.m_activeVuData + base, end);
                 }
                 else
                 {
                     for (uint32_t i = 0; i < end; i += 16u)
                         std::memcpy(self.m_xgkick.packet.data() + i, self.m_activeVuData + (base + i) % size, 16u);
                     submitPath1(self.m_activeMemory, self.m_activeGs, self.m_xgkick.packet.data(), end);
                 }
                 return end / 16u;
             };
    reset();
}

void VU1Interpreter::resetScheduler()
{
    if (m_schedulerDirty)
        clearPipelines();
    m_workingClip = m_state.clip;
    m_viBranchBackupValue = 0;
    m_viBranchBackupReg = 0;
    m_viBranchBackupValid = false;
    m_stopRequested = false;
    m_pendingHaltD = false;
    m_pendingHaltT = false;
}

void VU1Interpreter::clearPipelines()
{
    m_schedulerDirty = false;
    m_flagPipeline = {};
    m_fdiv = {};
    m_efu = {};
    m_storePipeline = {};
    m_vfWritePipeline = {};
    m_viWritePipeline = {};
    m_accWritePipeline = {};
    clearXgkick(m_xgkick);
    m_vfReady = {};
    m_viReady = {};
    m_accReady = {};
    m_vfLatestWrite = {};
    m_viLatestWrite = {};
    m_accLatestWrite = {};
    m_nextWriteSequence = 0;
    m_efuResourceReady = 0;
}

void VU1Interpreter::reset()
{
    std::memset(&m_state, 0, sizeof(m_state));
    m_state.vf[0][3] = 1.0f;
    m_state.q = 1.0f;
    m_state.r = 0x3F800000u;
    m_cycle = 0;
    resetScheduler();
}

float VU1Interpreter::broadcast(const float *vf, uint8_t bc)
{
    return normalizeOperand(vf[bc & 3u]);
}

float VU1Interpreter::normalizeOperand(float value) const
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t exponent = (bits >> 23) & 0xFFu;
    if (exponent == 0u)
    {
        bits &= 0x80000000u;
    }
    else if (exponent == 0xFFu)
    {
        bits = (bits & 0x80000000u) | 0x7F7FFFFFu;
    }
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

float VU1Interpreter::normalizeResult(float value, uint32_t &laneFlags) const
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = bits & 0x80000000u;
    const uint32_t magnitude = bits & 0x7FFFFFFFu;
    const uint32_t exponent = (bits >> 23) & 0xFFu;

    laneFlags = sign != 0u ? 0x2u : 0u;
    if (magnitude == 0u)
    {
        laneFlags |= 0x1u;
    }
    else if (exponent == 0u)
    {
        laneFlags |= 0x5u;
        bits = sign;
    }
    else if (exponent == 0xFFu)
    {
        laneFlags |= 0x8u;
        bits = sign | 0x7F7FFFFFu;
    }

    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint32_t VU1Interpreter::microAddressMask() const
{
    return m_unit == Unit::VU1 ? 0x3FFFu : 0x0FFFu;
}

int32_t VU1Interpreter::readBranchVi(uint8_t reg) const
{
    if (reg == 0u)
        return 0;
    if (m_viBranchBackupValid &&
        m_viBranchBackupReg == reg)
    {
        return m_viBranchBackupValue;
    }
    return m_state.vi[reg];
}

void VU1Interpreter::recordViWriteForBranch(uint8_t reg, int32_t oldValue)
{
    if (reg == 0u)
        return;
    m_viBranchBackupValue = oldValue;
    m_viBranchBackupReg = reg;
    m_viBranchBackupValid = true;
}

void VU1Interpreter::applyDest(float *dst, const float *result, uint8_t dest)
{
    if (dest & 0x8u)
        dst[0] = result[0];
    if (dest & 0x4u)
        dst[1] = result[1];
    if (dest & 0x2u)
        dst[2] = result[2];
    if (dest & 0x1u)
        dst[3] = result[3];
}

void VU1Interpreter::applyDestAcc(const float *result, uint8_t dest)
{
    applyDest(m_state.acc, result, dest);
}

void VU1Interpreter::normalizeFmacResult(float *result, uint8_t dest,
                                         uint8_t laneFlags[4])
{
    for (uint32_t component = 0; component < 4u; ++component)
    {
        laneFlags[component] = 0u;
        if ((dest & laneForComponent(component)) == 0u)
            continue;

        long double exactResult = 0.0L;
        if (calculateFmacExactResult(component, exactResult))
        {
            laneFlags[component] = normalizeFmacExactResult(result[component], exactResult);
            continue;
        }

        uint32_t flags = 0u;
        result[component] = normalizeResult(result[component], flags);
        laneFlags[component] = static_cast<uint8_t>(flags);
    }
}

bool VU1Interpreter::calculateFmacExactResult(uint32_t component,
                                               long double &result) const
{
    const uint32_t upper = m_currentUpperInstruction;
    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t special = op >= 0x3Cu
                                ? static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu))
                                : 0xFFu;
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);

    const auto operand = [this](float value)
    {
        return static_cast<long double>(normalizeOperand(value));
    };
    const auto vs = [&](uint32_t lane)
    {
        return operand(m_state.vf[fs][lane]);
    };
    const auto vt = [&](uint32_t lane)
    {
        return operand(m_state.vf[ft][lane]);
    };
    const auto acc = [&](uint32_t lane)
    {
        return operand(m_state.acc[lane]);
    };

    // The multiplier rounds before the adder sees its result: the flags of a sum come from that.
    const auto product = [](long double a, long double b)
    {
        return static_cast<long double>(static_cast<float>(a) * static_cast<float>(b));
    };

    const long double q = operand(m_state.q);
    const long double i = operand(m_state.i);

    if (op < 0x3Cu)
    {
        if (op <= 0x03u)
            result = vs(component) + vt(op & 3u);
        else if (op <= 0x07u)
            result = vs(component) - vt(op & 3u);
        else if (op <= 0x0Bu)
            result = acc(component) + product(vs(component), vt(op & 3u));
        else if (op <= 0x0Fu)
            result = acc(component) - product(vs(component), vt(op & 3u));
        else if (op >= 0x18u && op <= 0x1Bu)
            result = vs(component) * vt(op & 3u);
        else
        {
            switch (op)
            {
            case 0x1Cu:
                result = vs(component) * q;
                break;
            case 0x1Eu:
                result = vs(component) * i;
                break;
            case 0x20u:
                result = vs(component) + q;
                break;
            case 0x21u:
                result = acc(component) + product(vs(component), q);
                break;
            case 0x22u:
                result = vs(component) + i;
                break;
            case 0x23u:
                result = acc(component) + product(vs(component), i);
                break;
            case 0x24u:
                result = vs(component) - q;
                break;
            case 0x25u:
                result = acc(component) - product(vs(component), q);
                break;
            case 0x26u:
                result = vs(component) - i;
                break;
            case 0x27u:
                result = acc(component) - product(vs(component), i);
                break;
            case 0x28u:
                result = vs(component) + vt(component);
                break;
            case 0x29u:
                result = acc(component) + product(vs(component), vt(component));
                break;
            case 0x2Au:
                result = vs(component) * vt(component);
                break;
            case 0x2Cu:
                result = vs(component) - vt(component);
                break;
            case 0x2Du:
                result = acc(component) - product(vs(component), vt(component));
                break;
            case 0x2Eu:
            {
                static constexpr uint8_t left[4] = {1u, 2u, 0u, 3u};
                static constexpr uint8_t right[4] = {2u, 0u, 1u, 3u};
                result = component == 3u
                             ? 0.0L
                             : acc(component) - product(vs(left[component]), vt(right[component]));
                break;
            }
            default:
                return false;
            }
        }
        return true;
    }

    if (special <= 0x03u)
        result = vs(component) + vt(special & 3u);
    else if (special <= 0x07u)
        result = vs(component) - vt(special & 3u);
    else if (special <= 0x0Bu)
        result = acc(component) + product(vs(component), vt(special & 3u));
    else if (special <= 0x0Fu)
        result = acc(component) - product(vs(component), vt(special & 3u));
    else if (special >= 0x18u && special <= 0x1Bu)
        result = vs(component) * vt(special & 3u);
    else
    {
        switch (special)
        {
        case 0x1Cu:
            result = vs(component) * q;
            break;
        case 0x1Eu:
            result = vs(component) * i;
            break;
        case 0x20u:
            result = vs(component) + q;
            break;
        case 0x21u:
            result = acc(component) + product(vs(component), q);
            break;
        case 0x22u:
            result = vs(component) + i;
            break;
        case 0x23u:
            result = acc(component) + product(vs(component), i);
            break;
        case 0x24u:
            result = vs(component) - q;
            break;
        case 0x25u:
            result = acc(component) - product(vs(component), q);
            break;
        case 0x26u:
            result = vs(component) - i;
            break;
        case 0x27u:
            result = acc(component) - product(vs(component), i);
            break;
        case 0x28u:
            result = vs(component) + vt(component);
            break;
        case 0x29u:
            result = acc(component) + product(vs(component), vt(component));
            break;
        case 0x2Au:
            result = vs(component) * vt(component);
            break;
        case 0x2Cu:
            result = vs(component) - vt(component);
            break;
        case 0x2Du:
            result = acc(component) - product(vs(component), vt(component));
            break;
        case 0x2Eu:
        {
            static constexpr uint8_t left[4] = {1u, 2u, 0u, 3u};
            static constexpr uint8_t right[4] = {2u, 0u, 1u, 3u};
            result = component == 3u
                         ? 0.0L
                         : vs(left[component]) * vt(right[component]);
            break;
        }
        default:
            return false;
        }
    }
    return true;
}

uint8_t VU1Interpreter::normalizeFmacExactResult(float &value,
                                                  long double exactResult) const
{
    const bool negative = std::signbit(exactResult);
    const long double magnitude = std::fabs(exactResult);
    const long double maximum = static_cast<long double>(std::numeric_limits<float>::max());
    const long double minimum = static_cast<long double>(std::numeric_limits<float>::min());
    uint8_t flags = negative ? 0x2u : 0u;

    uint32_t bits = negative ? 0x80000000u : 0u;
    if (magnitude == 0.0L)
    {
        flags |= 0x1u;
        std::memcpy(&value, &bits, sizeof(value));
    }
    else if (magnitude > maximum)
    {
        flags |= 0x8u;
        bits |= 0x7F7FFFFFu;
        std::memcpy(&value, &bits, sizeof(value));
    }
    else if (magnitude < minimum)
    {
        flags |= 0x5u;
        std::memcpy(&value, &bits, sizeof(value));
    }

    return flags;
}

uint32_t VU1Interpreter::calculateFmacProductSticky(uint8_t dest) const
{
    uint32_t extraSticky = 0u;
    const uint32_t upper = m_currentUpperInstruction;
    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t special = op >= 0x3Cu ? static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu)) : 0xFFu;
    const bool productSum =
        (op >= 0x08u && op <= 0x0Fu) ||
        op == 0x21u || op == 0x23u || op == 0x25u || op == 0x27u ||
        op == 0x29u || op == 0x2Du || op == 0x2Eu ||
        (special >= 0x08u && special <= 0x0Fu) ||
        special == 0x21u || special == 0x23u || special == 0x25u ||
        special == 0x27u || special == 0x29u || special == 0x2Du;
    if (!productSum)
        return 0u;

    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);
    for (uint32_t component = 0; component < 4u; ++component)
    {
        if ((dest & laneForComponent(component)) == 0u)
            continue;
        static constexpr uint8_t crossLeft[4] = {1u, 2u, 0u, 3u};
        static constexpr uint8_t crossRight[4] = {2u, 0u, 1u, 3u};
        const uint8_t leftComponent = op == 0x2Eu ? crossLeft[component] : static_cast<uint8_t>(component);
        const float left = normalizeOperand(m_state.vf[fs][leftComponent]);
        float right = 0.0f;
        if ((op >= 0x08u && op <= 0x0Fu) || (special >= 0x08u && special <= 0x0Fu))
        {
            right = normalizeOperand(m_state.vf[ft][(op >= 0x08u && op <= 0x0Fu ? op : special) & 3u]);
        }
        else if (op == 0x21u || op == 0x25u || special == 0x21u || special == 0x25u)
        {
            right = normalizeOperand(m_state.q);
        }
        else if (op == 0x23u || op == 0x27u || special == 0x23u || special == 0x27u)
        {
            right = normalizeOperand(m_state.i);
        }
        else if (op == 0x2Eu)
        {
            right = normalizeOperand(m_state.vf[ft][crossRight[component]]);
        }
        else
        {
            right = normalizeOperand(m_state.vf[ft][component]);
        }

        float product = left * right;
        const long double exactProduct = static_cast<long double>(left) * static_cast<long double>(right);
        const uint8_t productFlags = normalizeFmacExactResult(product, exactProduct);
        // Product-sum instructions report Z/S/U/O from the add/subtract result
        // as current flags, while every product condition accumulates into the
        // corresponding sticky flag.
        extraSticky |= productFlags & 0xFu;
    }
    return extraSticky;
}

void VU1Interpreter::updateFmacFlags(const uint8_t laneFlags[4], uint8_t dest,
                                     uint32_t extraSticky)
{
    if (dest == 0u)
        return;

    uint32_t mac = 0u;
    uint32_t status = 0u;
    for (uint32_t component = 0; component < 4u; ++component)
    {
        const uint8_t lane = laneForComponent(component);
        if ((dest & lane) == 0u)
            continue;

        const uint32_t flags = laneFlags[component];
        if ((flags & 0x1u) != 0u)
            mac |= lane;
        if ((flags & 0x2u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 4;
        if ((flags & 0x4u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 8;
        if ((flags & 0x8u) != 0u)
            mac |= static_cast<uint32_t>(lane) << 12;
        status |= flags;
    }

    FlagPipelineEntry *entry = nullptr;
    for (FlagPipelineEntry &candidate : m_flagPipeline)
    {
        if (!candidate.valid)
        {
            entry = &candidate;
            break;
        }
    }
    if (!entry)
    {
        reportReservedInstruction(true, 0xFFFFFFFFu);
        return;
    }

    *entry = {};
    entry->valid = true;
    entry->issueCycle = m_cycle;
    entry->readyCycle = m_cycle + kFmacLatency;
    entry->mac = mac;
    entry->status = status;
    entry->extraSticky = extraSticky;
    entry->writesMac = true;
    entry->writesStatus = true;
}

void VU1Interpreter::applyFmacDest(float *dst, float *result, uint8_t dest)
{
    uint8_t laneFlags[4]{};
    normalizeFmacResult(result, dest, laneFlags);
    updateFmacFlags(laneFlags, dest, calculateFmacProductSticky(dest));
    applyDest(dst, result, dest);
}

void VU1Interpreter::applyFmacDestAcc(float *result, uint8_t dest)
{
    uint8_t laneFlags[4]{};
    normalizeFmacResult(result, dest, laneFlags);
    updateFmacFlags(laneFlags, dest, calculateFmacProductSticky(dest));
    applyDestAcc(result, dest);
}

void VU1Interpreter::queueFsset(uint16_t immediate)
{
    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (entry.valid && entry.issueCycle == m_cycle)
            entry.writesStatus = false;
    }

    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (!entry.valid)
        {
            entry = {};
            entry.valid = true;
            entry.issueCycle = m_cycle;
            entry.readyCycle = m_cycle + kFmacLatency;
            entry.status = static_cast<uint32_t>(immediate) & 0xFC0u;
            entry.writesSticky = true;
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFFEu);
}

void VU1Interpreter::queueClip(uint32_t clip)
{
    m_workingClip = ((m_workingClip << 6) | (clip & 0x3Fu)) & 0xFFFFFFu;
    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (!entry.valid)
        {
            entry = {};
            entry.valid = true;
            entry.issueCycle = m_cycle;
            entry.readyCycle = m_cycle + kFmacLatency;
            entry.clip = m_workingClip;
            entry.writesClip = true;
            return;
        }
    }
    reportReservedInstruction(true, 0xFFFFFFFDu);
}

void VU1Interpreter::queueFcset(uint32_t clip)
{
    m_workingClip = clip & 0xFFFFFFu;
    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (entry.valid && entry.issueCycle == m_cycle)
            entry.writesClip = false;
    }
    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (!entry.valid)
        {
            entry = {};
            entry.valid = true;
            entry.issueCycle = m_cycle;
            entry.readyCycle = m_cycle + kFmacLatency;
            entry.clip = m_workingClip;
            entry.writesClip = true;
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFFAu);
}

void VU1Interpreter::queueQ(float value, uint32_t latency, uint32_t statusDi)
{
    uint32_t ignoredFlags = 0u;
    value = normalizeResult(value, ignoredFlags);
    m_fdiv.valid = true;
    m_fdiv.readyCycle = m_cycle + latency;
    m_fdiv.value = value;
    m_fdiv.statusDi = statusDi & 0x30u;
}

void VU1Interpreter::queueP(float value, uint32_t latency)
{
    uint32_t ignoredFlags = 0u;
    value = normalizeResult(value, ignoredFlags);
    for (ScalarPipelineEntry &entry : m_efu)
    {
        if (!entry.valid)
        {
            entry.valid = true;
            entry.readyCycle = m_cycle + latency;
            entry.value = value;
            // EFU throughput is one cycle shorter than result visibility.
            m_efuResourceReady = m_cycle + (latency > 0u ? latency - 1u : 0u);
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF9u);
}

void VU1Interpreter::queueStore(uint32_t address, const uint32_t words[4], uint8_t laneMask)
{
    for (PendingStore &store : m_storePipeline)
    {
        if (!store.valid)
        {
            store.valid = true;
            store.readyCycle = m_cycle + 1u;
            store.address = address;
            store.laneMask = laneMask;
            std::copy(words, words + 4, store.words.begin());
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFFCu);
}

void VU1Interpreter::queueVfWrite(uint8_t reg, uint8_t laneMask,
                                  const float value[4], uint32_t latency)
{
    if (reg == 0u || laneMask == 0u)
        return;
    for (PendingVfWrite &write : m_vfWritePipeline)
    {
        if (!write.valid)
        {
            write = {};
            write.valid = true;
            write.readyCycle = m_cycle + latency;
            write.sequence = ++m_nextWriteSequence;
            write.reg = reg;
            write.laneMask = laneMask;
            std::copy(value, value + 4, write.value.begin());
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((laneMask & laneForComponent(component)) != 0u)
                    m_vfLatestWrite[reg][component] = write.sequence;
            }
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF7u);
}

void VU1Interpreter::queueViWrite(uint8_t reg, int32_t value, uint32_t latency)
{
    if (reg == 0u)
        return;
    for (PendingViWrite &write : m_viWritePipeline)
    {
        if (!write.valid)
        {
            write = {};
            write.valid = true;
            write.readyCycle = m_cycle + latency;
            write.sequence = ++m_nextWriteSequence;
            write.reg = reg;
            write.value = value;
            m_viLatestWrite[reg] = write.sequence;
            return;
        }
    }
    reportReservedInstruction(false, 0xFFFFFFF6u);
}

void VU1Interpreter::queueAccWrite(uint8_t laneMask, const float value[4], uint32_t latency)
{
    if (laneMask == 0u)
        return;
    for (PendingAccWrite &write : m_accWritePipeline)
    {
        if (!write.valid)
        {
            write = {};
            write.valid = true;
            write.readyCycle = m_cycle + latency;
            write.sequence = ++m_nextWriteSequence;
            write.laneMask = laneMask;
            std::copy(value, value + 4, write.value.begin());
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((laneMask & laneForComponent(component)) != 0u)
                    m_accLatestWrite[component] = write.sequence;
            }
            return;
        }
    }
    reportReservedInstruction(true, 0xFFFFFFF5u);
}

void VU1Interpreter::commitReadyPipelines()
{
    for (FlagPipelineEntry &entry : m_flagPipeline)
    {
        if (!entry.valid || entry.readyCycle > m_cycle)
            continue;

        if (entry.writesMac)
            m_state.mac = entry.mac;
        if (entry.writesStatus)
        {
            const uint32_t current = entry.status & 0xFu;
            m_state.status = (m_state.status & 0xFF0u) | current | ((current | entry.extraSticky) << 6);
        }
        if (entry.writesSticky)
        {
            m_state.status = (m_state.status & 0x03Fu) | (entry.status & 0xFC0u);
        }
        if (entry.writesClip)
            m_state.clip = entry.clip;
        entry = {};
    }

    if (m_fdiv.valid && m_fdiv.readyCycle <= m_cycle)
    {
        m_state.q = m_fdiv.value;
        const uint32_t currentDi = m_fdiv.statusDi & 0x30u;
        m_state.status = (m_state.status & 0xFCFu) | currentDi | (currentDi << 6);
        m_fdiv = {};
    }

    for (ScalarPipelineEntry &entry : m_efu)
    {
        if (entry.valid && entry.readyCycle <= m_cycle)
        {
            m_state.p = entry.value;
            entry = {};
        }
    }

    for (PendingStore &store : m_storePipeline)
    {
        if (!store.valid || store.readyCycle > m_cycle)
            continue;
        if (m_activeVuData && store.address + 16u <= m_activeVuDataSize)
        {
            uint32_t oldWords[4]{};
            std::memcpy(oldWords, m_activeVuData + store.address, sizeof(oldWords));
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((store.laneMask & laneForComponent(component)) != 0u)
                    oldWords[component] = store.words[component];
            }
            std::memcpy(m_activeVuData + store.address, oldWords, sizeof(oldWords));
        }
        store = {};
    }

    for (PendingVfWrite &write : m_vfWritePipeline)
    {
        if (!write.valid || write.readyCycle > m_cycle)
            continue;
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((write.laneMask & laneForComponent(component)) != 0u &&
                m_vfLatestWrite[write.reg][component] == write.sequence)
            {
                m_state.vf[write.reg][component] = write.value[component];
            }
        }
        write = {};
    }

    for (PendingViWrite &write : m_viWritePipeline)
    {
        if (!write.valid || write.readyCycle > m_cycle)
            continue;
        if (m_viLatestWrite[write.reg] == write.sequence)
            m_state.vi[write.reg] = static_cast<int16_t>(write.value);
        write = {};
    }

    for (PendingAccWrite &write : m_accWritePipeline)
    {
        if (!write.valid || write.readyCycle > m_cycle)
            continue;
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((write.laneMask & laneForComponent(component)) != 0u &&
                m_accLatestWrite[component] == write.sequence)
            {
                m_state.acc[component] = write.value[component];
            }
        }
        write = {};
    }
}

void VU1Interpreter::progressXgkick()
{
    if (!m_xgkick.active || !m_activeVuData || m_activeVuDataSize == 0u)
        return;

    ++m_xgkick.cycleCredit;
    while (m_xgkick.active && m_xgkick.cycleCredit >= 2u)
    {
        m_xgkick.cycleCredit -= 2u;
        if (m_xgkick.copiedBytes > XgkickPipeline::kBufferSize - 16u)
        {
            reportReservedInstruction(false, 0xFFFFFFFBu);
            m_xgkick.active = false;
            return;
        }

        const uint32_t qwordOffset = m_xgkick.copiedBytes;
        for (uint32_t i = 0; i < 16u; ++i)
        {
            const uint32_t source = (m_xgkick.sourceAddress + m_xgkick.copiedBytes + i) % m_activeVuDataSize;
            m_xgkick.packet[m_xgkick.copiedBytes + i] = m_activeVuData[source];
        }
        m_xgkick.copiedBytes += 16u;

        if (m_xgkick.currentTagEnd == 0u)
        {
            uint64_t tagLo = 0;
            std::memcpy(&tagLo, m_xgkick.packet.data() + qwordOffset, sizeof(tagLo));
            const uint32_t nloop = static_cast<uint32_t>(tagLo & 0x7FFFu);
            const uint32_t format = static_cast<uint32_t>((tagLo >> 58) & 0x3u);
            uint32_t nreg = static_cast<uint32_t>((tagLo >> 60) & 0xFu);
            if (nreg == 0u)
                nreg = 16u;

            uint64_t tagBytes = 16u;
            if (format == 0u)
                tagBytes += static_cast<uint64_t>(nloop) * nreg * 16u;
            else if (format == 1u)
                tagBytes += ((static_cast<uint64_t>(nloop) * nreg + 1u) & ~1ull) * 8u;
            else if (format == 2u || format == 3u) // FLG=3 ("disabled" in the GS manual) behaves exactly like IMAGE: NLOOP qwords of image data.
                tagBytes += static_cast<uint64_t>(nloop) * 16u;
            else
            {
                reportReservedInstruction(false, 0xFFFFFFF8u);
                m_xgkick.active = false;
                return;
            }

            if (tagBytes > XgkickPipeline::kBufferSize - qwordOffset)
            {
                reportReservedInstruction(false, 0xFFFFFFFBu);
                m_xgkick.active = false;
                return;
            }
            m_xgkick.currentTagEnd = qwordOffset + static_cast<uint32_t>(tagBytes);
            m_xgkick.currentTagEop = ((tagLo >> 15) & 1u) != 0u;
            if (m_xgkick.currentTagEop)
                m_xgkick.totalBytes = m_xgkick.currentTagEnd;
        }

        if (m_xgkick.copiedBytes >= m_xgkick.currentTagEnd)
        {
            if (m_xgkick.currentTagEop)
                finishXgkick();
            else
            {
                // The next transferred qword is another GIFtag.
                m_xgkick.currentTagEnd = 0u;
                m_xgkick.currentTagEop = false;
            }
        }
    }
}

void VU1Interpreter::finishXgkick()
{
    if (!m_xgkick.active)
        return;

    submitPath1(m_activeMemory, m_activeGs, m_xgkick.packet.data(), m_xgkick.totalBytes);
    m_xgkick.active = false;
}

void VU1Interpreter::startXgkick(uint32_t qwordAddress)
{
    if (m_unit != Unit::VU1 || !m_activeVuData || m_activeVuDataSize < 16u)
        return;

    const uint32_t sourceAddress = (qwordAddress * 16u) % m_activeVuDataSize;
    clearXgkick(m_xgkick);
    m_xgkick.active = true;
    m_xgkick.sourceAddress = sourceAddress;
    m_xgkick.cycleCredit = 1u; // XGKICK's issue cycle counts toward PATH1.
    m_xgkick.issueCycle = m_cycle;
}

void VU1Interpreter::advanceOneCycle()
{
    ++m_cycle;
    m_state.cycles = m_cycle;
    // LSU commits become visible at the cycle boundary before PATH1 consumes
    // its next qword from VU memory.
    commitReadyPipelines();
    progressXgkick();
}

void VU1Interpreter::advanceTo(uint64_t targetCycle)
{
    while (m_cycle < targetCycle)
        advanceOneCycle();
}

bool VU1Interpreter::pipelinesPending() const
{
    if (m_fdiv.valid || m_xgkick.active)
        return true;
    for (const ScalarPipelineEntry &entry : m_efu)
        if (entry.valid)
            return true;
    for (const FlagPipelineEntry &entry : m_flagPipeline)
        if (entry.valid)
            return true;
    for (const PendingStore &store : m_storePipeline)
        if (store.valid)
            return true;
    for (const PendingVfWrite &write : m_vfWritePipeline)
        if (write.valid)
            return true;
    for (const PendingViWrite &write : m_viWritePipeline)
        if (write.valid)
            return true;
    for (const PendingAccWrite &write : m_accWritePipeline)
        if (write.valid)
            return true;
    return false;
}

void VU1Interpreter::flushPipelines()
{
    while (pipelinesPending())
        advanceOneCycle();
}

uint64_t VU1Interpreter::calculatePairReadyCycle(const DecodedInstructionPair &decoded) const
{
    uint64_t ready = m_cycle;
    const InstructionUsage *usages[2] = {
        &decoded.upperUsage,
        &decoded.lowerUsage};
    for (const InstructionUsage *usage : usages)
    {
        if (!usage)
            continue;
        for (uint32_t index = 0; index < usage->vfReadCount; ++index)
        {
            const VfAccess &access = usage->vfRead[index];
            for (uint32_t component = 0; component < 4u; ++component)
            {
                if ((access.lanes & laneForComponent(component)) != 0u)
                    ready = std::max(ready, m_vfReady[access.reg][component]);
            }
        }
        for (uint32_t reg = 1; reg < m_viReady.size(); ++reg)
        {
            if ((usage->viRead & (1u << reg)) != 0u)
                ready = std::max(ready, m_viReady[reg]);
        }
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((usage->accRead & laneForComponent(component)) != 0u)
                ready = std::max(ready, m_accReady[component]);
        }
    }

    if (decoded.lowerUsage.pipeline == PipelineFdiv && m_fdiv.valid)
        ready = std::max(ready, m_fdiv.readyCycle);
    if (decoded.lowerUsage.pipeline == PipelineEfu)
        ready = std::max(ready, m_efuResourceReady);
    if (decoded.lowerUsage.waitQ && m_fdiv.valid)
        ready = std::max(ready, m_fdiv.readyCycle);
    if (decoded.lowerUsage.waitP)
    {
        for (const ScalarPipelineEntry &entry : m_efu)
            if (entry.valid)
                ready = std::max(ready, entry.readyCycle);
    }
    if (decoded.lowerUsage.pipeline == PipelineXgkick && m_xgkick.active)
        ready = std::max(ready, m_cycle + 1u);
    return ready;
}

void VU1Interpreter::markPairWrites(const DecodedInstructionPair &decoded)
{
    const VfAccess lowerWrite = decoded.lowerUsage.vfWrite;
    if (lowerWrite.reg != 0u &&
        decoded.suppressedLowerVf != lowerWrite.reg)
    {
        const uint32_t latency = decoded.lowerUsage.vfLatency != 0u
                                     ? decoded.lowerUsage.vfLatency
                                     : decoded.lowerUsage.latency;
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((lowerWrite.lanes & laneForComponent(component)) != 0u)
                m_vfReady[lowerWrite.reg][component] = m_cycle + latency;
        }
    }

    const VfAccess upperWrite = decoded.upperUsage.vfWrite;
    if (upperWrite.reg != 0u)
    {
        const uint32_t latency = decoded.upperUsage.vfLatency != 0u
                                     ? decoded.upperUsage.vfLatency
                                     : decoded.upperUsage.latency;
        for (uint32_t component = 0; component < 4u; ++component)
        {
            if ((upperWrite.lanes & laneForComponent(component)) != 0u)
                m_vfReady[upperWrite.reg][component] = m_cycle + latency;
        }
    }

    for (uint32_t reg = 1; reg < m_viReady.size(); ++reg)
    {
        if ((decoded.lowerUsage.viWrite & (1u << reg)) != 0u)
            m_viReady[reg] = m_cycle + (decoded.lowerUsage.viLatency != 0u ? decoded.lowerUsage.viLatency : decoded.lowerUsage.latency);
    }
    for (uint32_t component = 0; component < 4u; ++component)
    {
        if ((decoded.upperUsage.accWrite & laneForComponent(component)) != 0u)
            m_accReady[component] = m_cycle + kAccForwardLatency;
    }
}

VU1Interpreter::InstructionUsage VU1Interpreter::decodeUpperUsage(uint32_t upper) const
{
    InstructionUsage usage;
    usage.pipeline = PipelineFmac;
    usage.latency = kFmacLatency;

    const uint8_t op = static_cast<uint8_t>(upper & 0x3Fu);
    const uint8_t dest = DEST(upper);
    const uint8_t fs = FS(upper);
    const uint8_t ft = FT(upper);
    const uint8_t fd = FD(upper);

    if (op <= 0x2Fu)
    {
        addVfRead(usage, fs, dest);
        addVfWrite(usage, fd, dest);
        if (op <= 0x1Bu)
            addVfRead(usage, ft, laneForComponent(op & 3u));
        else if (op >= 0x28u)
            addVfRead(usage, ft, op == 0x2Eu ? 0xEu : dest);
        if (op == 0x08u || op == 0x09u || op == 0x0Au || op == 0x0Bu ||
            op == 0x0Cu || op == 0x0Du || op == 0x0Eu || op == 0x0Fu ||
            op == 0x21u || op == 0x23u || op == 0x25u || op == 0x27u ||
            op == 0x29u || op == 0x2Du || op == 0x2Eu)
        {
            usage.accRead = dest;
        }
        return usage;
    }

    if (op >= 0x3Cu)
    {
        const uint8_t special = static_cast<uint8_t>((upper & 3u) | ((upper >> 4) & 0x7Cu));
        const bool writesAcc =
            special <= 0x0Fu ||
            (special >= 0x18u && special <= 0x1Cu) ||
            special == 0x1Eu ||
            (special >= 0x20u && special <= 0x2Au) ||
            (special >= 0x2Cu && special <= 0x2Eu);
        if (writesAcc)
        {
            addVfRead(usage, fs, dest);
            if (special <= 0x1Bu)
                addVfRead(usage, ft, laneForComponent(special & 3u));
            else if ((special >= 0x28u && special <= 0x2Eu))
                addVfRead(usage, ft, special == 0x2Eu ? 0xEu : dest);
            usage.accWrite = dest;
            if ((special >= 0x08u && special <= 0x0Fu) ||
                special == 0x21u || special == 0x23u || special == 0x25u ||
                special == 0x27u || special == 0x29u || special == 0x2Du)
            {
                usage.accRead = dest;
            }
        }
        else if (special >= 0x10u && special <= 0x17u)
        {
            addVfRead(usage, fs, dest);
            addVfWrite(usage, ft, dest);
        }
        else if (special == 0x1Du)
        {
            addVfRead(usage, fs, dest);
            addVfWrite(usage, ft, dest);
        }
        else if (special == 0x1Fu)
        {
            addVfRead(usage, fs, 0xEu);
            addVfRead(usage, ft, 0x1u);
            usage.writesClip = true;
        }
        else if (special != 0x2Fu && special != 0x30u)
        {
            usage.reserved = true;
        }
        return usage;
    }

    usage.reserved = true;
    return usage;
}

VU1Interpreter::InstructionUsage VU1Interpreter::decodeLowerUsage(uint32_t lower) const
{
    InstructionUsage usage;
    if (lower == 0u || lower == 0x8000033Cu)
        return usage;

    const uint8_t opHi = static_cast<uint8_t>((lower >> 25) & 0x7Fu);
    const uint8_t vfT = FT(lower);
    const uint8_t vfS = FS(lower);
    const uint8_t viT = VIT(lower);
    const uint8_t viS = VIS(lower);
    const uint8_t viD = VID(lower);
    const uint8_t dest = DEST(lower);
    auto readVi = [&](uint8_t reg)
    {
        if (reg != 0u)
            usage.viRead |= static_cast<uint16_t>(1u << reg);
    };
    auto writeVi = [&](uint8_t reg)
    {
        if (reg != 0u)
            usage.viWrite |= static_cast<uint16_t>(1u << reg);
    };

    switch (opHi)
    {
    case 0x00:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        addVfWrite(usage, vfT, dest);
        return usage;
    case 0x01:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viT);
        addVfRead(usage, vfS, dest);
        return usage;
    case 0x04:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x05:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viS);
        readVi(viT);
        return usage;
    case 0x08:
    case 0x09:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x10:
    case 0x12:
    case 0x13:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.readsClip = true;
        writeVi(1u);
        return usage;
    case 0x11:
        usage.pipeline = PipelineFmac;
        usage.latency = kFmacLatency;
        usage.writesClip = true;
        return usage;
    case 0x14:
    case 0x16:
    case 0x17:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        writeVi(viT);
        return usage;
    case 0x15:
        usage.pipeline = PipelineFmac;
        usage.latency = kFmacLatency;
        return usage;
    case 0x18:
    case 0x1A:
    case 0x1B:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x1C:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.readsClip = true;
        writeVi(viT);
        return usage;
    case 0x20:
        usage.pipeline = PipelineBranch;
        return usage;
    case 0x21:
        usage.pipeline = PipelineBranch;
        usage.latency = 1u;
        writeVi(viT);
        return usage;
    case 0x24:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        return usage;
    case 0x25:
        usage.pipeline = PipelineBranch;
        usage.latency = 1u;
        readVi(viS);
        writeVi(viT);
        return usage;
    case 0x28:
    case 0x29:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        readVi(viT);
        return usage;
    case 0x2C:
    case 0x2D:
    case 0x2E:
    case 0x2F:
        usage.pipeline = PipelineBranch;
        readVi(viS);
        return usage;
    case 0x40:
        break;
    default:
        usage.reserved = true;
        return usage;
    }

    const uint8_t direct = static_cast<uint8_t>(lower & 0x3Fu);
    if (direct == 0x30u || direct == 0x31u || direct == 0x34u || direct == 0x35u)
    {
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        readVi(viT);
        writeVi(viD);
        return usage;
    }
    if (direct == 0x32u)
    {
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viT);
        return usage;
    }
    if (direct < 0x3Cu)
    {
        usage.reserved = true;
        return usage;
    }

    const uint8_t special = static_cast<uint8_t>((lower & 3u) | ((lower >> 4) & 0x7Cu));
    switch (special)
    {
    case 0x30:
    case 0x31:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfRead(usage, vfS, special == 0x31u ? 0xFu : dest);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x34:
    case 0x36:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        usage.viLatency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viS);
        writeVi(viS);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x35:
    case 0x37:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        readVi(viT);
        writeVi(viT);
        addVfRead(usage, vfS, dest);
        break;
    case 0x38:
        usage.pipeline = PipelineFdiv;
        usage.latency = 7u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x39:
        usage.pipeline = PipelineFdiv;
        usage.latency = 7u;
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x3A:
        usage.pipeline = PipelineFdiv;
        usage.latency = 13u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        addVfRead(usage, vfT, laneForComponent((lower >> 23) & 3u));
        break;
    case 0x3B:
        usage.pipeline = PipelineFdiv;
        usage.waitQ = true;
        break;
    case 0x3C:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        usage.delaysNextBranchRead = true;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        writeVi(viT);
        break;
    case 0x3D:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        readVi(viS);
        addVfWrite(usage, vfT, dest);
        break;
    case 0x3E:
        usage.pipeline = PipelineLsu;
        usage.latency = 4u;
        readVi(viS);
        writeVi(viT);
        break;
    case 0x3F:
        usage.pipeline = PipelineLsu;
        usage.latency = 1u;
        readVi(viS);
        readVi(viT);
        break;
    case 0x40:
    case 0x41:
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfWrite(usage, vfT, dest);
        break;
    case 0x42:
    case 0x43:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        break;
    case 0x64:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineFmac;
        usage.latency = 4u;
        addVfWrite(usage, vfT, dest);
        break;
    case 0x68:
    case 0x69:
        usage.pipeline = PipelineIalu;
        usage.latency = 1u;
        writeVi(viT);
        break;
    case 0x6C:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineXgkick;
        usage.latency = 2u;
        readVi(viS);
        break;
    case 0x70:
    case 0x71:
    case 0x72:
    case 0x73:
    case 0x74:
    case 0x75:
    case 0x76:
    case 0x77:
    case 0x78:
    case 0x79:
    case 0x7A:
    case 0x7C:
    case 0x7D:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineEfu;
        switch (special)
        {
        case 0x70:
            usage.latency = 11u;
            break;
        case 0x71:
        case 0x72:
        case 0x77:
            usage.latency = 18u;
            break;
        case 0x73:
            usage.latency = 24u;
            break;
        case 0x74:
        case 0x75:
        case 0x7C:
            usage.latency = 54u;
            break;
        case 0x76:
        case 0x78:
        case 0x7A:
            usage.latency = 12u;
            break;
        case 0x79:
            usage.latency = 29u;
            break;
        case 0x7D:
            usage.latency = 44u;
            break;
        default:
            break;
        }
        if (special >= 0x70u && special <= 0x73u)
            addVfRead(usage, vfS, 0xEu);
        else if (special == 0x74u)
            addVfRead(usage, vfS, 0xCu);
        else if (special == 0x75u)
            addVfRead(usage, vfS, 0xAu);
        else if (special == 0x76u)
            addVfRead(usage, vfS, 0xFu);
        else
            addVfRead(usage, vfS, laneForComponent((lower >> 21) & 3u));
        break;
    case 0x7B:
        if (m_unit == Unit::VU0)
        {
            usage.reserved = true;
            break;
        }
        usage.pipeline = PipelineEfu;
        usage.waitP = true;
        break;
    default:
        usage.reserved = true;
        break;
    }
    return usage;
}

VU1Interpreter::DecodedInstructionPair VU1Interpreter::decodeInstructionPair(const uint8_t *vuCode, uint32_t pc) const
{
    DecodedInstructionPair decoded;
    std::memcpy(&decoded.lower, vuCode + pc, sizeof(decoded.lower));
    std::memcpy(&decoded.upper, vuCode + pc + sizeof(decoded.lower), sizeof(decoded.upper));
    decoded.iBit = (decoded.upper & 0x80000000u) != 0u;
    decoded.eBit = (decoded.upper & 0x40000000u) != 0u;
    decoded.mBit = (decoded.upper & 0x20000000u) != 0u;
    decoded.dBit = (decoded.upper & 0x10000000u) != 0u;
    decoded.tBit = (decoded.upper & 0x08000000u) != 0u;
    decoded.upperUsage = decodeUpperUsage(decoded.upper);
    if (!decoded.iBit)
        decoded.lowerUsage = decodeLowerUsage(decoded.lower);

    const uint8_t upperWriteReg = decoded.upperUsage.vfWrite.reg;
    if (upperWriteReg != 0u && (vfReadLanes(decoded.lowerUsage, upperWriteReg) != 0u || decoded.lowerUsage.vfWrite.reg == upperWriteReg))
    {
        decoded.upperVfShadowReg = upperWriteReg;
        if (decoded.lowerUsage.vfWrite.reg == upperWriteReg)
            decoded.suppressedLowerVf = upperWriteReg;
    }
    return decoded;
}

void VU1Interpreter::rebuildDecodedCodeCache(const uint8_t *vuCode, uint32_t codeSize,
                                             const PS2Memory *memory, uint64_t generation)
{
    const uint32_t pairCount = std::min<uint32_t>(codeSize / 8u, kMaxDecodedPairs);
    for (uint32_t i = 0; i < pairCount; ++i)
        m_decodedCodeCache[i] = decodeInstructionPair(vuCode, i * 8u);

    m_cachedVuCode = vuCode;
    m_cachedMemory = memory;
    m_cachedCodeSize = codeSize;
    m_cachedCodeGeneration = generation;
    m_decodedCodeCacheValid = true;
}

VU1Interpreter::DecodedInstructionPair VU1Interpreter::getDecodedInstructionPairForPc(
    const uint8_t *vuCode, uint32_t codeSize, PS2Memory *memory, uint32_t pc)
{
    if ((pc & 7u) != 0u)
        return decodeInstructionPair(vuCode, pc);

    const bool trackedVu1Code = memory != nullptr &&
                                ((m_unit == Unit::VU1 && vuCode == memory->getVU1Code()) ||
                                 (m_unit == Unit::VU0 && vuCode == memory->getVU0Code()));
    if (!trackedVu1Code)
        return decodeInstructionPair(vuCode, pc);

    const uint64_t generation = m_unit == Unit::VU1 ? memory->getVU1CodeGeneration() : memory->getVU0CodeGeneration();
    if (!m_decodedCodeCacheValid ||
        m_cachedVuCode != vuCode ||
        m_cachedMemory != memory ||
        m_cachedCodeSize != codeSize ||
        m_cachedCodeGeneration != generation)
    {
        rebuildDecodedCodeCache(vuCode, codeSize, memory, generation);
    }
    const uint32_t pairIndex = pc / 8u;
    if (pairIndex >= kMaxDecodedPairs)
        return decodeInstructionPair(vuCode, pc);
    return m_decodedCodeCache[pairIndex];
}

void VU1Interpreter::reportReservedInstruction(bool upper, uint32_t instruction)
{
    RUNTIME_ERROR(
        "[VU" << (m_unit == Unit::VU1 ? "1" : "0")
              << " reserved " << (upper ? "upper" : "lower")
              << "] cycle=" << m_cycle
              << " pc=0x" << std::hex << m_state.pc
              << " instruction=0x" << instruction
              << std::dec << '\n');
    m_stopRequested = true;
}

void VU1Interpreter::execute(uint8_t *vuCode, uint32_t codeSize,
                             uint8_t *vuData, uint32_t dataSize,
                             GS &gs, PS2Memory *memory,
                             uint32_t startPC, uint32_t top, uint32_t itop,
                             uint32_t maxCycles)
{
    resetScheduler();
    m_state.pc = startPC & microAddressMask();
    m_state.ebit = false;
    m_state.haltAfterDelaySlot = false;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    m_state.top = top;
    m_state.itop = itop;
    m_state.branchPending = false;
    m_state.branchTarget = 0;
    m_state.branchDelay = 0;
    m_state.vf[0][0] = 0.0f;
    m_state.vf[0][1] = 0.0f;
    m_state.vf[0][2] = 0.0f;
    m_state.vf[0][3] = 1.0f;

    const ps2x::vu1::Program *program =
        m_unit == Unit::VU1 && memory && dataSize != 0u && (dataSize & (dataSize - 1u)) == 0u
            ? ps2x::vu1::findProgram(vuCode, codeSize, memory->getVU1CodeGeneration(), m_state.pc)
            : nullptr;
    const bool log = m_unit == Unit::VU1 && memory && ps2x::vu1::logEnabled();
    if (m_unit == Unit::VU1)
    {
        noteProgram(program ? program->name : nullptr, false); // run() below names a translated program
        dumpRun("S", vuCode, vuData, m_state, m_state.pc, top, itop);
    }
    const uint32_t entryPc = m_state.pc;
    const uint64_t entryCycle = m_cycle;
    std::chrono::steady_clock::time_point start{};
    if (log)
        start = std::chrono::steady_clock::now();

    // Native code ignores D/T halts and a short budget; leave those to the interpreter.
    if (!program || mayHalt(m_state, vuCode, codeSize, memory->getVU1CodeGeneration()) || maxCycles < 65536u)
    {
        run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
        if (m_unit == Unit::VU1)
            dumpRun("E", vuCode, vuData, m_state, m_state.pc, top, itop);
    }
    else
    {
        m_activeVuData = vuData;
        m_activeVuDataSize = dataSize;
        m_activeGs = &gs;
        m_activeMemory = memory;
        using ps2x::vu1::Invocation;
        Invocation invocation{
            *program,
            {m_state, vuData, dataSize, this,
             s_kickPath1},
            [](Invocation &call)
            {
                static_cast<VU1Interpreter *>(call.context.owner)
                    ->run(call.code, call.codeSize, call.context.data, call.context.dataSize,
                          *static_cast<GS *>(call.gs), static_cast<PS2Memory *>(call.memory), call.maxCycles);
            },
            [](Invocation &call)
            {
                auto &self = *static_cast<VU1Interpreter *>(call.context.owner);
                // The interpreter rounds toward zero here, including while the GS consumes a kick.
                const unsigned int control = _mm_getcsr();
                _mm_setcsr(control | _MM_ROUND_TOWARD_ZERO);
                self.m_cycle += call.program.native(call.context);
                _mm_setcsr(control);
                self.m_state.cycles = self.m_cycle;
            },
            [](Invocation &call)
            {
                auto &self = *static_cast<VU1Interpreter *>(call.context.owner);
                const char *name = call.program.name;
                const VU1State before = self.m_state;
                const uint64_t cycleBefore = self.m_cycle;
                const uint32_t clipBefore = self.m_workingClip;
                const std::vector<uint8_t> dataBefore(call.context.data, call.context.data + call.context.dataSize);

                KickCapture nativeKicks;
                nativeKicks.submit = false;
                s_kickCapture = &nativeKicks;
                call.native(call);
                const VU1State nativeState = self.m_state;
                const uint64_t nativeCycle = self.m_cycle;
                const uint32_t nativeClip = self.m_workingClip;
                const bool nativeStop = self.m_stopRequested;
                const std::vector<uint8_t> nativeData(call.context.data, call.context.data + call.context.dataSize);

                self.m_state = before;
                self.m_cycle = cycleBefore;
                self.m_workingClip = clipBefore;
                self.m_stopRequested = false;
                std::memcpy(call.context.data, dataBefore.data(), dataBefore.size());

                KickCapture interpreterKicks;
                s_kickCapture = &interpreterKicks;
                s_interpretOnly = true;
                call.interpret(call);
                s_interpretOnly = false;
                s_kickCapture = nullptr;

                uint64_t mismatches = 0;
                const auto check = [&](const char *what, uint32_t index, uint64_t a, uint64_t b)
                {
                    if (a != b)
                    {
                        ++mismatches;
                        reportVerifyMismatch(name, what, index, a, b);
                    }
                };
                const auto checkWords = [&](const char *what, const void *a, const void *b, uint32_t words)
                {
                    for (uint32_t i = 0; i < words; ++i)
                    {
                        uint32_t wordA, wordB;
                        std::memcpy(&wordA, static_cast<const uint8_t *>(a) + i * 4u, 4u);
                        std::memcpy(&wordB, static_cast<const uint8_t *>(b) + i * 4u, 4u);
                        check(what, i, wordA, wordB);
                    }
                };
                const VU1State &st = self.m_state;
                checkWords("vf", nativeState.vf, st.vf, 128u);
                checkWords("vi", nativeState.vi, st.vi, 16u);
                checkWords("acc", nativeState.acc, st.acc, 4u);
                checkWords("q", &nativeState.q, &st.q, 1u);
                checkWords("p", &nativeState.p, &st.p, 1u);
                checkWords("i", &nativeState.i, &st.i, 1u);
                check("r", 0u, nativeState.r, st.r);
                check("pc", 0u, nativeState.pc, st.pc);
                check("mac", 0u, nativeState.mac, st.mac);
                check("status", 0u, nativeState.status, st.status);
                check("clip", 0u, nativeState.clip, st.clip);
                check("workingClip", 0u, nativeClip, self.m_workingClip);
                check("cycles", 0u, nativeState.cycles, st.cycles);
                check("cycle", 0u, nativeCycle, self.m_cycle);
                check("ebit", 0u, nativeState.ebit, st.ebit);
                check("branchPending", 0u, nativeState.branchPending, st.branchPending);
                check("halt", 0u, nativeState.haltAfterDelaySlot, st.haltAfterDelaySlot);
                check("stopped", 0u, nativeState.stoppedByD * 2u + nativeState.stoppedByT, st.stoppedByD * 2u + st.stoppedByT);
                check("stopRequested", 0u, nativeStop, self.m_stopRequested);
                checkWords("data", nativeData.data(), call.context.data, call.context.dataSize / 4u);
                check("kicks", 0u, nativeKicks.packets.size(), interpreterKicks.packets.size());
                if (nativeKicks.packets != interpreterKicks.packets)
                {
                    ++mismatches;
                    reportVerifyMismatch(name, "packet bytes", 0u, 0u, 0u);
                }

                static uint64_t runs = 0, failed = 0, packets = 0;
                ++runs;
                failed += mismatches != 0u;
                packets += interpreterKicks.packets.size();
                if (runs % 10000u == 0u)
                    std::fprintf(stderr, "[vu1-verify] runs=%llu mismatched=%llu packets=%llu\n",
                                 (unsigned long long)runs, (unsigned long long)failed, (unsigned long long)packets);
            },
            vuCode, codeSize, maxCycles, &gs, memory};
        program->run(invocation);
    }

    if (log)
    {
        const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
        ps2x::vu1::logEntry(vuCode, codeSize, memory->getVU1CodeGeneration(), entryPc, false, 0u,
                            m_cycle - entryCycle, elapsed.count());
    }
}

void VU1Interpreter::resume(uint8_t *vuCode, uint32_t codeSize,
                            uint8_t *vuData, uint32_t dataSize,
                            GS &gs, PS2Memory *memory,
                            uint32_t top, uint32_t itop, uint32_t maxCycles)
{
    m_state.top = top;
    m_state.itop = itop;
    m_state.stoppedByD = false;
    m_state.stoppedByT = false;
    if (m_unit == Unit::VU1)
        dumpRun("R", vuCode, vuData, m_state, m_state.pc, top, itop);
    if (m_unit == Unit::VU1 && memory && ps2x::vu1::logEnabled())
    {
        const uint32_t entryPc = m_state.pc;
        const uint64_t entryCycle = m_cycle;
        const auto start = std::chrono::steady_clock::now();
        run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
        const std::chrono::duration<double, std::micro> elapsed = std::chrono::steady_clock::now() - start;
        ps2x::vu1::logEntry(vuCode, codeSize, memory->getVU1CodeGeneration(), entryPc, true, 0u,
                            m_cycle - entryCycle, elapsed.count());
        return;
    }
    run(vuCode, codeSize, vuData, dataSize, gs, memory, maxCycles);
    if (m_unit == Unit::VU1)
        dumpRun("E", vuCode, vuData, m_state, m_state.pc, top, itop);
}

namespace
{
    // PS2X_GPU_SKIN=1: a skinPersp call gs/gs_skin.h covers is not run. Its packet's tag and last four vertices are
    // written, the rest travels to the GS thread as a record (or is filled in by the front end when it decodes the
    // packet here), and the registers the program leaves for the next call are set. False: run the program.
    bool skinDraw(VU1State &st, uint8_t *vu, void *owner, uint64_t &cycle)
    {
        using namespace ps2x::skin;
        static uint64_t calls = 0u, taken = 0u, sent = 0u, unseen = 0u, vertices = 0u;
        static auto last = std::chrono::steady_clock::now();
        ++calls;
        const bool fresh = st.pc == 0u;
        const Setup s = fresh ? setupFromMemory(vu) : setupFromRegisters(st.vf, vu);
        const uint32_t n = st.itop, top = st.top & 0x3FFu;
        const uint32_t out = fresh ? 565u : (static_cast<uint32_t>(st.vi[14]) & 0x3FFu);
        static thread_local Call call;
        const bool apart = out >= top + 5u * n || out + 1u + 3u * n <= top;
        // 698 (guard-band clipping) only when the GS thread draws it in the shader, unclipped and unwrapped
        // (PS2X_GPU_SKIN_SHADER): any path that has to use the packet drops the triangles the program would clip.
        static const bool clipOk = [] { const char *e = std::getenv("PS2X_GPU_SKIN_SHADER"); return e && *e == '1'; }();
        if (n < 5u || 5u * n > 696u || top + 5u * n > 1024u || out + 1u + 3u * n > 1024u || !apart ||
            !prepare(vu, s, top, n, call) || (s.vi12 == 698u && !clipOk))
            return false;
        static thread_local uint32_t bones[2];
        const size_t bytes = recordSize(vu, call, bones[0], bones[1]);
        if (bytes == 0u)
            return false;
        // PS2X_GPU_SKIN_CHECK=1: the record carries the packet too, for the GS thread to compare.
        static const bool check = std::getenv("PS2X_GPU_SKIN_CHECK") && std::getenv("PS2X_GPU_SKIN_CHECK")[0] == '1';
        static thread_local std::vector<uint8_t> record;
        if (check)
        {
            record.resize(bytes + 48u * n);
            writeRecord(vu, call, bones[0], bones[1], record.data());
            for (uint32_t i = 0; i < n; ++i)
                vertexPacket(vu, call, i, record.data() + bytes + 48u * i);
        }
        uint8_t *packet = vu + out * 16u;
        packetTag(call, packet);
        vertexRange(vu, call, n - 4u, 4u, packet + 16u + 48u * (n - 4u));
        using Write = void (*)(const void *, uint8_t *);
        const Write fromVu = [](const void *p, uint8_t *at)
        {
            const Pending &q = *static_cast<const Pending *>(p);
            const uint32_t *b = static_cast<const uint32_t *>(q.recordSource);
            writeRecord(q.vu, *static_cast<const Call *>(q.call), b[0], b[1], at);
        };
        const Write fromCopy = [](const void *p, uint8_t *at)
        {
            const auto &r = *static_cast<const std::vector<uint8_t> *>(static_cast<const Pending *>(p)->recordSource);
            std::memcpy(at, r.data(), r.size());
        };
        Pending pending{vu, &call, n, out, static_cast<uint32_t>(check ? record.size() : bytes), check ? fromCopy : fromVu,
                        check ? static_cast<const void *>(&record) : bones,
                        [](const Pending &p, uint8_t *loops) { vertexRange(p.vu, *static_cast<const Call *>(p.call), 0u, p.n, loops); }};
        g_pending = &pending;
        s_kickPath1(owner, out);
        g_pending = nullptr;
        if (!pending.used && unseen++ < 10u)
            std::fprintf(stderr, "[gpuskin] the GS front end did not see the packet\n");
        ++taken;
        sent += pending.sent;
        vertices += n;
        if (fresh)
        {
            const V4 r[5] = {s.r28, s.r29, s.r30, s.r31, s.r2};
            const int regs[5] = {28, 29, 30, 31, 2};
            for (int k = 0; k < 5; ++k)
                std::memcpy(st.vf[regs[k]], &r[k], 16u);
            st.vi[13] = 430;
            st.vi[14] = 565;
        }
        std::swap(st.vi[13], st.vi[14]);
        st.vi[12] = static_cast<int32_t>(s.vi12);
        st.vi[15] = 39;
        st.pc = 0x2d78u;
        cycle += 71u * n + 40u; // what the program takes, roughly
        const auto now = std::chrono::steady_clock::now();
        if (now - last > std::chrono::seconds(5))
        {
            last = now;
            std::fprintf(stderr, "[gpuskin] skinPersp calls %llu: skipped %llu (%llu sent to the GS thread, %.1f vertices each); filled: flags %llu prim %llu queue %llu state %llu backend %llu submit %llu\n",
                         (unsigned long long)calls, (unsigned long long)taken, (unsigned long long)sent,
                         taken ? double(vertices) / taken : 0.0, (unsigned long long)g_why[1], (unsigned long long)g_why[2],
                         (unsigned long long)g_why[3], (unsigned long long)g_why[4], (unsigned long long)g_why[5], (unsigned long long)g_why[6]);
        }
        return true;
    }
}

namespace
{
    // plainPersp (gs/gs_plain.h): whether this call is one the C++ covers, with what it needs. Writes 1023.y as the
    // program's setup does (the program writes the same value when it runs after all).
    struct PlainCall
    {
        ps2x::plain::Call call;
        uint32_t top, out, other; // vertices, the packet, the other output buffer (vi13)
        bool fresh;
    };
    bool plainCovered(const VU1State &st, uint8_t *vu, PlainCall &pc)
    {
        using namespace ps2x::plain;
        pc.fresh = st.pc == 0u;
        const uint32_t n = st.itop;
        pc.top = st.top & 0x3FFu;
        pc.out = pc.fresh ? 764u : (static_cast<uint32_t>(st.vi[14]) & 0x3FFu);
        pc.other = pc.fresh ? 552u : (static_cast<uint32_t>(st.vi[13]) & 0x3FFu);
        if (n < 5u || pc.top + 4u * n > 976u || pc.out + 1u + 3u * n > 1024u ||
            !(pc.out >= pc.top + 4u * n || pc.out + 1u + 3u * n <= pc.top))
            return false;
        const Setup s = pc.fresh ? setupFromMemory(vu) : ps2x::skin::setupFromRegisters(st.vf, vu);
        return prepare(vu, s, n, pc.call) && allInside(pc.call, vu + pc.top * 16u);
    }

    // PS2X_GPU_PLAIN (default on; =0 runs every call): a covered plainPersp call is not run, as skinDraw() does for skinPersp.
    bool plainDraw(VU1State &st, uint8_t *vu, void *owner, uint64_t &cycle)
    {
        using namespace ps2x::plain;
        static uint64_t calls = 0u, taken = 0u, sent = 0u, unseen = 0u, vertices = 0u;
        static auto last = std::chrono::steady_clock::now();
        ++calls;
        static thread_local PlainCall pc;
        if (!plainCovered(st, vu, pc))
            return false;
        const Call &call = pc.call;
        const uint32_t n = call.n;
        uint8_t *packet = vu + pc.out * 16u;
        packetTag(call, packet);
        if (call.s.vi12 == 608u) // this path writes the tag's yzw into both buffers
            std::memcpy(vu + pc.other * 16u + 4u, packet + 4u, 12u);
        vertexRange(vu + pc.top * 16u, call, n - 4u, 4u, packet + 16u + 48u * (n - 4u));
        ps2x::skin::Pending pending{vu, &call, n, pc.out, static_cast<uint32_t>(recordSize(call)),
                                    [](const void *p, uint8_t *at)
                                    {
                                        const auto &q = *static_cast<const ps2x::skin::Pending *>(p);
                                        writeRecord(q.vu, q.top, *static_cast<const Call *>(q.call), at);
                                    },
                                    nullptr,
                                    [](const ps2x::skin::Pending &p, uint8_t *loops)
                                    { vertexRange(p.vu + p.top * 16u, *static_cast<const Call *>(p.call), 0u, p.n, loops); }};
        pending.top = pc.top;
        pending.plain = true;
        ps2x::skin::g_pending = &pending;
        s_kickPath1(owner, pc.out);
        ps2x::skin::g_pending = nullptr;
        if (!pending.used && unseen++ < 10u)
            std::fprintf(stderr, "[gpuplain] the GS front end did not see the packet\n");
        ++taken;
        sent += pending.sent;
        vertices += n;
        if (pc.fresh)
        {
            const V4 r[5] = {call.s.r28, call.s.r29, call.s.r30, call.s.r31, call.s.r2};
            const int regs[5] = {28, 29, 30, 31, 2};
            for (int k = 0; k < 5; ++k)
                std::memcpy(st.vf[regs[k]], &r[k], 16u);
            st.vi[13] = 552;
            st.vi[14] = 764;
        }
        std::swap(st.vi[13], st.vi[14]);
        st.vi[12] = static_cast<int32_t>(call.s.vi12);
        st.vi[15] = 39;
        st.pc = 0x2aa8u;
        cycle += 40u * n + 40u; // what the program takes, roughly
        const auto now = std::chrono::steady_clock::now();
        if (now - last > std::chrono::seconds(5))
        {
            last = now;
            std::fprintf(stderr, "[gpuplain] plainPersp calls %llu: skipped %llu (%llu sent to the GS thread, %.1f vertices each)\n",
                         (unsigned long long)calls, (unsigned long long)taken, (unsigned long long)sent,
                         taken ? double(vertices) / taken : 0.0);
        }
        return true;
    }
}

void VU1Interpreter::run(uint8_t *vuCode, uint32_t codeSize,
                         uint8_t *vuData, uint32_t dataSize,
                         GS &gs, PS2Memory *memory, uint32_t maxCycles)
{
    m_activeVuData = vuData;
    m_activeVuDataSize = dataSize;
    m_activeGs = &gs;
    m_activeMemory = memory;

    if (m_unit == Unit::VU1 && memory && dataSize == 0x4000u && maxCycles >= 65536u && !s_interpretOnly &&
        !mayHalt(m_state, vuCode, codeSize, memory->getVU1CodeGeneration()))
    {
        const ps2x::vu1::AutoProgram *program =
            ps2x::vu1::findAuto(vuCode, codeSize, memory->getVU1CodeGeneration(), m_state.pc);
        if (program)
        {
            noteProgram(program->name, drawsIn3D(program->name));
            // PS2X_VU1_VERIFY=1 checks every program, =<name> only that one.
            static const char *const verifyOnly = std::getenv("PS2X_VU1_VERIFY");
            const bool verify = ps2x::vu1::verifyEnabled() &&
                                (std::strcmp(verifyOnly, "1") == 0 || std::strcmp(verifyOnly, program->name) == 0);
            const VU1State before = m_state;
            const uint64_t cycleBefore = m_cycle;
            std::vector<uint8_t> dataBefore;
            KickCapture nativeKicks;
            if (verify)
            {
                dataBefore.assign(vuData, vuData + dataSize);
                nativeKicks.submit = false;
                s_kickCapture = &nativeKicks;
            }
            // PS2X_VU1_CAPTURE=<dir>: saves the inputs of calls PS2X_VU1_CAPTURE_SKIP.. (+64) of every program
            // (state, then data memory) for benchmarks of the lifted code outside the game.
            static const char *const captureDir = std::getenv("PS2X_VU1_CAPTURE");
            if (captureDir && *captureDir)
            {
                static const uint64_t skip = std::getenv("PS2X_VU1_CAPTURE_SKIP") ? std::strtoull(std::getenv("PS2X_VU1_CAPTURE_SKIP"), nullptr, 0) : 2000u;
                static std::unordered_map<std::string, uint64_t> calls;
                const uint64_t n = calls[program->name]++;
                if (n >= skip && n < skip + 64u)
                {
                    char path[512];
                    std::snprintf(path, sizeof(path), "%s/%s_%03llu.bin", captureDir, program->name,
                                  static_cast<unsigned long long>(n - skip));
                    if (FILE *f = std::fopen(path, "wb"))
                    {
                        std::fwrite(&m_state, sizeof(m_state), 1, f);
                        std::fwrite(vuData, 1, dataSize, f);
                        std::fclose(f);
                    }
                }
            }
            const unsigned int control = _mm_getcsr();
            _mm_setcsr(control | _MM_ROUND_TOWARD_ZERO | 0x8040u); // FTZ | DAZ
            // PS2X_SKIN_REFCHECK=1: computes every covered skinPersp packet with gs/gs_skin.h beside the program and
            // compares them; also times the program. PS2X_GPU_SKIN (default on): covered calls skip the program (skinDraw()).
            static const bool refCheck = std::getenv("PS2X_SKIN_REFCHECK") && std::getenv("PS2X_SKIN_REFCHECK")[0] == '1';
            // On unless PS2X_GPU_SKIN=0 (bit-exact; see docs/web-renderer-plan.md D).
            static const bool gpuSkin = [] { const char *e = std::getenv("PS2X_GPU_SKIN"); return !e || e[0] != '0'; }();
            const bool isSkin = (gpuSkin || refCheck) && (m_state.pc == 0u || m_state.pc == 0x2d78u) &&
                                std::strcmp(program->name, "skinPersp") == 0;
            if (isSkin && gpuSkin && !refCheck && !verify && !(captureDir && *captureDir) &&
                skinDraw(m_state, vuData, this, m_cycle))
            {
                _mm_setcsr(control);
                resetScheduler();
                m_state.cycles = m_cycle;
                return;
            }
            // PS2X_PLAIN_REFCHECK=1 / PS2X_GPU_PLAIN (default on): the same for plainPersp (gs/gs_plain.h, plainDraw()).
            static const bool plainRef = std::getenv("PS2X_PLAIN_REFCHECK") && std::getenv("PS2X_PLAIN_REFCHECK")[0] == '1';
            static const bool gpuPlain = [] { const char *e = std::getenv("PS2X_GPU_PLAIN"); return !e || e[0] != '0'; }();
            const bool isPlain = (gpuPlain || plainRef) && (m_state.pc == 0u || m_state.pc == 0x2aa8u) &&
                                 std::strcmp(program->name, "plainPersp") == 0;
            if (isPlain && gpuPlain && !plainRef && !verify && !(captureDir && *captureDir) &&
                plainDraw(m_state, vuData, this, m_cycle))
            {
                _mm_setcsr(control);
                resetScheduler();
                m_state.cycles = m_cycle;
                return;
            }
            static uint64_t plainCalls = 0u, plainChecked = 0u, plainBad = 0u;
            static std::vector<uint8_t> plainPkt;
            uint32_t plainOut = ~0u, plainOther = 0u;
            if (plainRef && isPlain)
            {
                ++plainCalls;
                static std::vector<uint8_t> mem;
                mem.assign(vuData, vuData + dataSize);
                PlainCall pc;
                if (plainCovered(m_state, mem.data(), pc))
                {
                    plainOut = pc.out;
                    plainOther = pc.other;
                    plainPkt.resize(16u + 48u * pc.call.n);
                    ps2x::plain::packetTag(pc.call, plainPkt.data());
                    ps2x::plain::vertexRange(mem.data() + pc.top * 16u, pc.call, 0u, pc.call.n, plainPkt.data() + 16u);
                }
            }
            static uint64_t refCovered = 0u, refBad = 0u, refCalls = 0u, refClip = 0u;
            static std::vector<uint8_t> refMem, refPkt;
            bool refRun = false;
            uint32_t refOut = 0u, refN = 0u;
            if (refCheck && isSkin)
            {
                ++refCalls;
                refMem.assign(vuData, vuData + dataSize);
                const ps2x::skin::Setup s = m_state.pc == 0u ? ps2x::skin::setupFromMemory(refMem.data())
                                                             : ps2x::skin::setupFromRegisters(m_state.vf, refMem.data());
                ps2x::skin::Call c;
                refN = m_state.itop;
                refOut = m_state.pc == 0u ? 565u : (static_cast<uint32_t>(m_state.vi[14]) & 0xFFFFu);
                if (ps2x::skin::prepare(refMem.data(), s, m_state.top, refN, c))
                {
                    refRun = true;
                    for (uint32_t i = 0; s.vi12 == 698u && i < refN && refRun; ++i)
                        refRun = ps2x::skin::insideGuardBand(c, ps2x::skin::clipCoords(s, ps2x::skin::skinVertex(refMem.data(), c, i).p));
                    refClip += !refRun;
                    if (refRun)
                    {
                        refPkt.resize(16u + 48u * refN);
                        ps2x::skin::packetTag(c, refPkt.data());
                        for (uint32_t i = 0; i < refN; ++i)
                            ps2x::skin::vertexPacket(refMem.data(), c, i, refPkt.data() + 16u + 48u * i);
                    }
                }
            }
            ps2x::vu1::NativeContext context{m_state, vuData, dataSize, this, s_kickPath1};
            ps2x::vu1::autoBailed = false;
            static uint64_t skinNs = 0u, skinVerts = 0u, skinCycles = 0u, skinCallsTimed = 0u;
            const auto tRun = isSkin ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const uint64_t ranCycles = program->run(context);
            m_cycle += ranCycles;
            if (refCheck && isSkin)
            {
                skinNs += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - tRun).count());
                skinVerts += before.itop;
                skinCycles += ranCycles;
                ++skinCallsTimed;
            }
            if (plainOut != ~0u)
            {
                ++plainChecked;
                const uint32_t n = static_cast<uint32_t>((plainPkt.size() - 16u) / 48u);
                uint32_t wrong = 0u;
                for (uint32_t q = 0; q < 1u + 3u * n; ++q)
                    for (uint32_t l = 0; l < 16u; l += 4u)
                        if ((q % 3u != 1u || l != 12u) && // ST.w is not written
                            std::memcmp(vuData + ((plainOut + q) & 0x3FFu) * 16u + l, plainPkt.data() + q * 16u + l, 4u) != 0)
                            ++wrong;
                const uint32_t vi13 = static_cast<uint32_t>(m_state.vi[13]) & 0x3FFu;
                if ((wrong || vi13 != plainOut || m_state.pc != 0x2aa8u || ps2x::vu1::autoBailed) && plainBad++ < 10u)
                    std::fprintf(stderr, "[plainref] mismatch: %u words of %u vertices (pc 0x%x -> 0x%x, vi13 %u, out %u)\n", wrong, n,
                                 before.pc, m_state.pc, vi13, plainOut);
                (void)plainOther;
            }
            if (plainRef && isPlain)
            {
                static auto last = std::chrono::steady_clock::now();
                if (std::chrono::steady_clock::now() - last > std::chrono::seconds(5))
                {
                    last = std::chrono::steady_clock::now();
                    std::fprintf(stderr, "[plainref] plainPersp calls %llu covered %llu bad %llu\n", (unsigned long long)plainCalls,
                                 (unsigned long long)plainChecked, (unsigned long long)plainBad);
                }
            }
            if (refRun)
            {
                ++refCovered;
                uint32_t wrong = 0u;
                for (uint32_t q = 0; q < 1u + 3u * refN; ++q)
                {
                    const uint32_t a = ((refOut + q) & 0x3FFu) * 16u;
                    for (uint32_t l = 0; l < 16u; l += 4u)
                        if (q % 3u != 1u || l != 12u) // ST.w is not written
                            if (std::memcmp(vuData + a + l, refPkt.data() + q * 16u + l, 4u) != 0)
                            {
                                if (wrong == 0u && refBad < 10u)
                                {
                                    uint32_t x, y;
                                    std::memcpy(&x, vuData + a + l, 4u);
                                    std::memcpy(&y, refPkt.data() + q * 16u + l, 4u);
                                    std::fprintf(stderr, "[skinref] first difference at qword %u lane %u: program %08x reference %08x\n", q, l / 4u, x, y);
                                }
                                ++wrong;
                            }
                }
                if (wrong && refBad < 4u)
                    if (const char *dir = std::getenv("PS2X_SKIN_REFCHECK_DUMP"))
                    {
                        char path[512];
                        std::snprintf(path, sizeof(path), "%s/skinPersp_bad%llu.bin", dir, (unsigned long long)refBad);
                        if (FILE *f = std::fopen(path, "wb"))
                        {
                            std::fwrite(&before, sizeof(before), 1, f);
                            std::fwrite(refMem.data(), 1, refMem.size(), f);
                            std::fwrite(vuData, 1, dataSize, f); // after the program
                            const uint32_t csr = _mm_getcsr();
                            std::fwrite(&csr, 4, 1, f);
                            std::fwrite(refPkt.data(), 1, refPkt.size(), f);
                            std::fclose(f);
                        }
                    }
                if (wrong && refBad++ < 10u)
                    std::fprintf(stderr, "[skinref] mismatch: %u words of %u vertices (pc 0x%x)\n", wrong, refN, before.pc);
            }
            if (refCheck)
            {
                static auto last = std::chrono::steady_clock::now();
                const auto now = std::chrono::steady_clock::now();
                if (now - last > std::chrono::seconds(5))
                {
                    const double secs = std::chrono::duration<double>(now - last).count();
                    std::fprintf(stderr, "[skinref] skinPersp %.1f%% of wall time, %.0f calls/s, %.1f vertices/call, %.0f cycles/call; "
                                         "calls %llu covered %llu bad %llu clipped %llu\n",
                                 skinNs / 1.0e7 / secs, skinCallsTimed / secs, skinCallsTimed ? double(skinVerts) / skinCallsTimed : 0.0,
                                 skinCallsTimed ? double(skinCycles) / skinCallsTimed : 0.0, (unsigned long long)refCalls,
                                 (unsigned long long)refCovered, (unsigned long long)refBad, (unsigned long long)refClip);
                    skinNs = skinVerts = skinCycles = skinCallsTimed = 0u;
                    last = now;
                }
            }
            _mm_setcsr(control);
            resetScheduler();
            m_state.cycles = m_cycle;
            if (!verify)
            {
                if (!ps2x::vu1::autoBailed)
                    return;
                static uint32_t reports = 0;
                if (reports++ < 20u)
                    std::fprintf(stderr, "[vu1] %s left translated code at pc=0x%04x\n", program->name, m_state.pc);
            }
            else
            {
                const VU1State nativeState = m_state;
                const std::vector<uint8_t> nativeData(vuData, vuData + dataSize);
                m_state = before;
                m_cycle = cycleBefore;
                std::memcpy(vuData, dataBefore.data(), dataSize);
                resetScheduler();
                KickCapture kicks;
                s_kickCapture = &kicks;
                static bool inVerify = false;
                if (!inVerify)
                {
                    inVerify = true;
                    run(vuCode, codeSize, vuData, dataSize, gs, memory, 65535u);
                    inVerify = false;
                }
                s_kickCapture = nullptr;
                const bool bailed = ps2x::vu1::autoBailed;
                uint64_t mismatches = 0;
                const auto check = [&](const char *what, const void *a, const void *b, uint32_t words)
                {
                    for (uint32_t i = 0; i < words; ++i)
                    {
                        uint32_t x, y;
                        std::memcpy(&x, static_cast<const uint8_t *>(a) + i * 4u, 4u);
                        std::memcpy(&y, static_cast<const uint8_t *>(b) + i * 4u, 4u);
                        if (x != y)
                        {
                            ++mismatches;
                            reportVerifyMismatch(program->name, what, i, x, y);
                        }
                    }
                };
                if (bailed)
                    reportVerifyMismatch(program->name, "bail", nativeState.pc, before.pc, 0u);
                else
                {
                    check("vf", nativeState.vf, m_state.vf, 128u);
                    check("vi", nativeState.vi, m_state.vi, 16u);
                    check("acc", nativeState.acc, m_state.acc, 4u);
                    check("q", &nativeState.q, &m_state.q, 1u);
                    check("p", &nativeState.p, &m_state.p, 1u);
                    check("pc", &nativeState.pc, &m_state.pc, 1u);
                    check("clip", &nativeState.clip, &m_state.clip, 1u);
                    check("data", nativeData.data(), vuData, dataSize / 4u);
                    if (nativeKicks.packets != kicks.packets)
                    {
                        ++mismatches;
                        reportVerifyMismatch(program->name, "packets", before.pc, nativeKicks.packets.size(), kicks.packets.size());
                        for (size_t k = 0; k < std::min(nativeKicks.packets.size(), kicks.packets.size()); ++k)
                        {
                            const auto &x = nativeKicks.packets[k], &y = kicks.packets[k];
                            for (size_t i = 0; i < std::max(x.size(), y.size()); ++i)
                                if (i >= x.size() || i >= y.size() || x[i] != y[i])
                                {
                                    reportVerifyMismatch(program->name, "packet byte", uint32_t(k), i, x.size());
                                    break;
                                }
                        }
                    }
                }
                static uint64_t runs = 0, failed = 0;
                ++runs;
                failed += mismatches != 0u;
                if (runs % 2000u == 0u)
                    std::fprintf(stderr, "[vu1-verify] auto runs=%llu mismatched=%llu\n", (unsigned long long)runs, (unsigned long long)failed);
                return;
            }
        }
    }

    m_schedulerDirty = true;
    const int previousRoundingMode = std::fegetround();
    const unsigned int interpreterControl = _mm_getcsr();
    const bool useVuRounding = std::fesetround(FE_TOWARDZERO) == 0;
    _mm_setcsr(_mm_getcsr() | 0x8040u); // denormal operands and results are zero (FTZ | DAZ)
    const uint64_t budgetEnd = m_cycle + maxCycles;
    bool programEnded = false;
    while (m_cycle < budgetEnd && !m_stopRequested)
    {
        commitReadyPipelines();
        if (m_state.pc + 8u > codeSize)
            break;

        const DecodedInstructionPair decoded = getDecodedInstructionPairForPc(vuCode, codeSize, memory, m_state.pc);
        if (decoded.upperUsage.reserved || decoded.lowerUsage.reserved)
        {
            reportReservedInstruction(decoded.upperUsage.reserved, decoded.upperUsage.reserved ? decoded.upper : decoded.lower);
            break;
        }

        uint64_t readyCycle = calculatePairReadyCycle(decoded);
        while (readyCycle > m_cycle)
        {
            if (readyCycle >= budgetEnd)
            {
                advanceTo(budgetEnd);
                break;
            }
            advanceTo(readyCycle);
            readyCycle = calculatePairReadyCycle(decoded);
        }
        if (m_cycle >= budgetEnd)
            break;

        uint8_t writtenVi = 0u;
        int32_t oldVi = 0;
        for (uint32_t reg = 1; reg < 16u; ++reg)
        {
            if ((decoded.lowerUsage.viWrite & (1u << reg)) != 0u)
            {
                writtenVi = static_cast<uint8_t>(reg);
                oldVi = m_state.vi[reg];
                break;
            }
        }

        const VfAccess upperWrite = decoded.upperUsage.vfWrite;
        const VfAccess lowerWrite = decoded.lowerUsage.vfWrite;
        const bool hasUpperWrite = upperWrite.reg != 0u;
        const bool hasLowerWrite = lowerWrite.reg != 0u && decoded.suppressedLowerVf != lowerWrite.reg;
        const bool hasDistinctLowerWrite = hasLowerWrite && (!hasUpperWrite || lowerWrite.reg != upperWrite.reg);
        float oldUpperVf[4]{};
        float newUpperVf[4]{};
        float oldLowerVf[4]{};
        float newLowerVf[4]{};
        float oldAcc[4]{};
        float newAcc[4]{};
        if (hasUpperWrite)
            std::memcpy(oldUpperVf, m_state.vf[upperWrite.reg], sizeof(oldUpperVf));
        if (hasDistinctLowerWrite)
            std::memcpy(oldLowerVf, m_state.vf[lowerWrite.reg], sizeof(oldLowerVf));
        if (decoded.upperUsage.accWrite != 0u)
            std::memcpy(oldAcc, m_state.acc, sizeof(oldAcc));

        if (decoded.iBit)
        {
            execUpper(decoded.upper);
            float immediate = 0.0f;
            std::memcpy(&immediate, &decoded.lower, sizeof(immediate));
            m_state.i = normalizeOperand(immediate);
        }
        else if (decoded.upperVfShadowReg != 0u)
        {
            float oldVf[4]{};
            float upperVf[4]{};
            std::memcpy(oldVf,
                        m_state.vf[decoded.upperVfShadowReg],
                        sizeof(oldVf));
            execUpper(decoded.upper);
            std::memcpy(upperVf,
                        m_state.vf[decoded.upperVfShadowReg],
                        sizeof(upperVf));
            std::memcpy(m_state.vf[decoded.upperVfShadowReg],
                        oldVf,
                        sizeof(oldVf));
            execLower(decoded.lower, vuData, dataSize, gs, memory, decoded.upper);
            std::memcpy(m_state.vf[decoded.upperVfShadowReg],
                        upperVf,
                        sizeof(upperVf));
        }
        else
        {
            execUpper(decoded.upper);
            execLower(decoded.lower, vuData, dataSize, gs, memory, decoded.upper);
        }

        m_viBranchBackupValid = false;

        if (hasUpperWrite)
        {
            std::memcpy(newUpperVf, m_state.vf[upperWrite.reg], sizeof(newUpperVf));
            std::memcpy(m_state.vf[upperWrite.reg], oldUpperVf, sizeof(oldUpperVf));
            const uint32_t latency =
                decoded.upperUsage.vfLatency != 0u
                    ? decoded.upperUsage.vfLatency
                    : decoded.upperUsage.latency;
            queueVfWrite(upperWrite.reg, upperWrite.lanes, newUpperVf, latency);
        }
        if (hasDistinctLowerWrite)
        {
            std::memcpy(newLowerVf, m_state.vf[lowerWrite.reg], sizeof(newLowerVf));
            std::memcpy(m_state.vf[lowerWrite.reg], oldLowerVf, sizeof(oldLowerVf));
            const uint32_t latency = decoded.lowerUsage.vfLatency != 0u
                                         ? decoded.lowerUsage.vfLatency
                                         : decoded.lowerUsage.latency;
            queueVfWrite(lowerWrite.reg, lowerWrite.lanes, newLowerVf, latency);
        }
        if (decoded.upperUsage.accWrite != 0u)
        {
            std::memcpy(newAcc, m_state.acc, sizeof(newAcc));
            std::memcpy(m_state.acc, oldAcc, sizeof(oldAcc));
            // ACC is forwarded to the next upper instruction. Its arithmetic
            // flags still use the normal four-cycle FMAC timeline.
            queueAccWrite(decoded.upperUsage.accWrite, newAcc,
                          kAccForwardLatency);
        }
        if (writtenVi != 0u)
        {
            const int32_t newVi = m_state.vi[writtenVi];
            m_state.vi[writtenVi] = oldVi;
            const uint32_t latency =
                decoded.lowerUsage.viLatency != 0u
                    ? decoded.lowerUsage.viLatency
                    : decoded.lowerUsage.latency;
            queueViWrite(writtenVi, newVi, latency);
        }

        markPairWrites(decoded);
        if (writtenVi != 0u && decoded.lowerUsage.delaysNextBranchRead)
            recordViWriteForBranch(writtenVi, oldVi);

        m_state.vf[0][0] = 0.0f;
        m_state.vf[0][1] = 0.0f;
        m_state.vf[0][2] = 0.0f;
        m_state.vf[0][3] = 1.0f;
        m_state.vi[0] = 0;

        uint32_t nextPc = m_state.pc + 8u;
        if (nextPc >= codeSize)
            nextPc = 0u;
        m_state.pc = nextPc;

        if (m_state.branchPending)
        {
            if (m_state.branchDelay == 0u)
            {
                m_state.pc = m_state.branchTarget & microAddressMask();
                m_state.branchPending = false;
            }
            else
            {
                --m_state.branchDelay;
            }
        }

        const bool dHalt = decoded.dBit && m_state.dBitEnabled;
        const bool tHalt = decoded.tBit && m_state.tBitEnabled;
        const bool haltBit = dHalt || tHalt;
        const bool haltBranch = haltBit && decoded.lowerUsage.pipeline == PipelineBranch;

        if (m_state.haltAfterDelaySlot)
        {
            m_state.stoppedByD = m_pendingHaltD;
            m_state.stoppedByT = m_pendingHaltT;
            programEnded = true;
        }
        else if (m_state.ebit)
            programEnded = true;
        else if (haltBit && !haltBranch)
        {
            m_state.stoppedByD = dHalt;
            m_state.stoppedByT = tHalt;
            programEnded = true;
        }
        else if (decoded.eBit)
            m_state.ebit = true;
        else if (haltBranch)
        {
            m_state.haltAfterDelaySlot = true;
            m_pendingHaltD = dHalt;
            m_pendingHaltT = tHalt;
        }

        advanceOneCycle();
        if (programEnded)
            break;
    }

    if (programEnded)
    {
        flushPipelines();
        m_state.ebit = false;
        m_state.haltAfterDelaySlot = false;
        m_pendingHaltD = false;
        m_pendingHaltT = false;
    }
    m_state.cycles = m_cycle;
    if (useVuRounding && previousRoundingMode != -1)
        std::fesetround(previousRoundingMode);
    _mm_setcsr(interpreterControl);
}
