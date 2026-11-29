#include <cstdio>
#include <cstdlib>
#include "iop_memory.h"

#include <algorithm>
#include <cstring>

namespace ps2x::iop::detail
{
    namespace
    {
        constexpr uint32_t kDmaSpu0Chcr = 0x1F8010C8u;
        constexpr uint32_t kDmaSpu1Chcr = 0x1F801508u;
        constexpr uint32_t kDmaStart = 1u << 24u;
        constexpr int kDmaSpu0Irq = 0x24;
        constexpr int kDmaSpu1Irq = 0x28;

        uint32_t alignUp(uint32_t value, uint32_t alignment)
        {
            return (value + alignment - 1u) & ~(alignment - 1u);
        }
    }

    IopMemory::IopMemory()
        : m_ram(RamSize), m_owned(RamSize), m_scratch(ScratchSize)
    {
        reset();
    }

    void IopMemory::reset()
    {
        std::fill(m_ram.begin(), m_ram.end(), uint8_t{0});
        std::fill(m_owned.begin(), m_owned.end(), uint8_t{0});
        std::fill(m_scratch.begin(), m_scratch.end(), uint8_t{0});
        m_hardware.clear();
        m_allocations.clear();
        m_heapCursor = HeapBase;
        m_lowHeapFloor = HeapBase;
        m_moduleArenaTop = 0x00010000u;
        m_interruptStatus = 0;
        m_interruptMask = 0;
        m_interruptControl = 1;
        m_dmaStart.reset();
    }

    uint32_t IopMemory::physicalAddress(uint32_t address) noexcept
    {
        return address & 0x1FFFFFFFu;
    }

    uint8_t IopMemory::read8(uint32_t address) const
    {
        const uint32_t phys = physicalAddress(address);
        if (phys < RamSize)
            return m_ram[phys];
        if (phys >= ScratchBase && phys < ScratchBase + ScratchSize)
            return m_scratch[phys - ScratchBase];
        const uint32_t value = readHardware32(phys & ~3u);
        return static_cast<uint8_t>(value >> ((phys & 3u) * 8u));
    }

    uint16_t IopMemory::read16(uint32_t address) const
    {
        const uint32_t phys = physicalAddress(address);
        if (phys + 1u < RamSize)
        {
            uint16_t value;
            std::memcpy(&value, m_ram.data() + phys, sizeof(value));
            return value;
        }
        return static_cast<uint16_t>(read8(address) | (static_cast<uint16_t>(read8(address + 1u)) << 8u));
    }

    uint32_t IopMemory::read32(uint32_t address) const
    {
        const uint32_t phys = physicalAddress(address);
        if ((phys & 3u) == 0u && phys + 3u < RamSize)
        {
            uint32_t value;
            std::memcpy(&value, m_ram.data() + phys, sizeof(value));
            return value;
        }
        if ((phys & 3u) == 0u && phys >= ScratchBase && phys + 3u < ScratchBase + ScratchSize)
        {
            uint32_t value;
            std::memcpy(&value, m_scratch.data() + (phys - ScratchBase), sizeof(value));
            return value;
        }
        if ((phys & 3u) == 0u && isHardwareAddress(phys))
            return readHardware32(phys);

        return static_cast<uint32_t>(read8(address)) |
               (static_cast<uint32_t>(read8(address + 1u)) << 8u) |
               (static_cast<uint32_t>(read8(address + 2u)) << 16u) |
               (static_cast<uint32_t>(read8(address + 3u)) << 24u);
    }

    void IopMemory::write8(uint32_t address, uint8_t value)
    {
        const uint32_t phys = physicalAddress(address);
        if (phys < RamSize)
        {
            m_ram[phys] = value;
            markOwned(phys, sizeof(value));
            return;
        }
        if (phys >= ScratchBase && phys < ScratchBase + ScratchSize)
        {
            m_scratch[phys - ScratchBase] = value;
            return;
        }
        const uint32_t aligned = phys & ~3u;
        uint32_t current = readHardware32(aligned);
        const uint32_t shift = (phys & 3u) * 8u;
        current = (current & ~(0xFFu << shift)) | (static_cast<uint32_t>(value) << shift);
        writeHardware32(aligned, current);
    }

    void IopMemory::write16(uint32_t address, uint16_t value)
    {
        const uint32_t phys = physicalAddress(address);
        if (phys + 1u < RamSize)
        {
            std::memcpy(m_ram.data() + phys, &value, sizeof(value));
            markOwned(phys, sizeof(value));
            return;
        }
        write8(address, static_cast<uint8_t>(value));
        write8(address + 1u, static_cast<uint8_t>(value >> 8u));
    }

    void IopMemory::write32(uint32_t address, uint32_t value)
    {
        const uint32_t phys = physicalAddress(address);
        if ((phys & 3u) == 0u && phys + 3u < RamSize)
        {
            std::memcpy(m_ram.data() + phys, &value, sizeof(value));
            markOwned(phys, sizeof(value));
            return;
        }
        if ((phys & 3u) == 0u && phys >= ScratchBase && phys + 3u < ScratchBase + ScratchSize)
        {
            std::memcpy(m_scratch.data() + (phys - ScratchBase), &value, sizeof(value));
            return;
        }
        if ((phys & 3u) == 0u)
        {
            writeHardware32(phys, value);
            return;
        }
        write8(address, static_cast<uint8_t>(value));
        write8(address + 1u, static_cast<uint8_t>(value >> 8u));
        write8(address + 2u, static_cast<uint8_t>(value >> 16u));
        write8(address + 3u, static_cast<uint8_t>(value >> 24u));
    }

    bool IopMemory::readRam(uint32_t address, void *destination, size_t size) const
    {
        const uint32_t phys = physicalAddress(address);
        if ((!destination && size != 0u) || phys > RamSize || size > RamSize - phys)
            return false;
        if (size != 0u)
            std::memcpy(destination, m_ram.data() + phys, size);
        return true;
    }

    bool IopMemory::writeRam(uint32_t address, const void *source, size_t size)
    {
        const uint32_t phys = physicalAddress(address);
        if ((!source && size != 0u) || phys > RamSize || size > RamSize - phys)
            return false;
        if (size != 0u)
        {
            std::memcpy(m_ram.data() + phys, source, size);
            markOwned(phys, size);
        }
        return true;
    }

    bool IopMemory::zeroRam(uint32_t address, size_t size)
    {
        const uint32_t phys = physicalAddress(address);
        if (phys > RamSize || size > RamSize - phys)
            return false;
        if (size != 0u)
        {
            std::memset(m_ram.data() + phys, 0, size);
            markOwned(phys, size);
        }
        return true;
    }

    bool IopMemory::ownsRamRange(uint32_t address, size_t size) const
    {
        const uint32_t phys = physicalAddress(address);
        if (phys > RamSize || size > RamSize - phys)
            return false;
        return std::all_of(m_owned.begin() + phys, m_owned.begin() + phys + size,
                           [](uint8_t value)
                           { return value != 0u; });
    }

    void IopMemory::markOwned(uint32_t address, size_t size)
    {
        if (address > RamSize || size > RamSize - address)
            return;
        std::fill(m_owned.begin() + address, m_owned.begin() + address + size, uint8_t{1});
    }

    bool IopMemory::isHardwareAddress(uint32_t address) const
    {
        const uint32_t phys = physicalAddress(address);
        return (phys >= HardwareBase && phys < HardwareEnd) ||
               (phys >= Spu2Base && phys < Spu2End) ||
               (phys >= SifBase && phys < SifEnd);
    }

    uint32_t IopMemory::readHardware32(uint32_t address) const
    {
        const auto value = m_hardware.find(address);
        if (value != m_hardware.end())
            return value->second;
        switch (address)
        {
        case 0x1F801070u:
            return m_interruptStatus;
        case 0x1F801074u:
            return m_interruptMask;
        case 0x1F801078u:
            return m_interruptControl;
        default:
            return 0u;
        }
    }

    void IopMemory::writeHardware32(uint32_t address, uint32_t value)
    {
        switch (address)
        {
        case 0x1F801070u:
            m_interruptStatus &= value;
            return;
        case 0x1F801074u:
            m_interruptMask = value;
            return;
        case 0x1F801078u:
            m_interruptControl = value & 1u;
            return;
        default:
            break;
        }

        m_hardware[address] = value;
        if ((address != kDmaSpu0Chcr && address != kDmaSpu1Chcr) || (value & kDmaStart) == 0u)
            return;

        const bool secondCore = address == kDmaSpu1Chcr;
        m_hardware[address] = value & ~kDmaStart;

        const uint32_t statusAddress = 0x1F900344u + (secondCore ? 0x400u : 0u);
        const uint32_t alignedStatus = statusAddress & ~3u;
        const uint32_t shift = (statusAddress & 2u) * 8u;
        uint32_t status = 0u;
        if (const auto current = m_hardware.find(alignedStatus); current != m_hardware.end())
            status = current->second;
        status |= 0x80u << shift;
        m_hardware[alignedStatus] = status;

        const uint32_t blockControlAddress = address - sizeof(uint32_t);
        uint32_t blockControl = 0u;
        if (const auto current = m_hardware.find(blockControlAddress); current != m_hardware.end())
            blockControl = current->second;
        const uint32_t wordsPerBlock = std::max<uint32_t>(blockControl & 0xFFFFu, 1u);
        const uint32_t blockCount = std::max<uint32_t>(blockControl >> 16u, 1u);
        const uint64_t transferWords = static_cast<uint64_t>(wordsPerBlock) * blockCount;
        m_dmaStart = DmaStart{
            secondCore ? kDmaSpu1Irq : kDmaSpu0Irq,
            std::max<uint64_t>(transferWords * 2u, 64u),
        };
    }

    std::optional<IopMemory::DmaStart> IopMemory::takeDmaStart() noexcept
    {
        std::optional<DmaStart> result = m_dmaStart;
        m_dmaStart.reset();
        return result;
    }

    static bool allocTrace()
    {
        static const bool on = [] { const char *e = std::getenv("PS2X_IOP_TRACE"); return e && *e && *e != '0'; }();
        return on;
    }

    uint32_t IopMemory::allocate(uint32_t size, uint32_t alignment, std::optional<uint32_t> fixed)
    {
        const uint32_t address = allocateBlock(size, alignment, fixed);
        if (allocTrace())
            std::fprintf(stderr, "[IOP:alloc] size=%x align=%x fixed=%x -> %x\n", size, alignment, fixed.value_or(0u), address);
        return address;
    }

    uint32_t IopMemory::allocateBlock(uint32_t size, uint32_t alignment, std::optional<uint32_t> fixed)
    {
        size = alignUp(std::max(size, 1u), 16u);
        alignment = std::max<uint32_t>(alignment, 4u);
        if (fixed)
        {
            const uint32_t address = *fixed;
            if (address < HeapBase || address + size > HeapLimit)
                return 0u;
            for (const auto &block : m_allocations)
                if (address < block.address + block.size && block.address < address + size)
                    return 0u;
            m_allocations.push_back({address, size});
            markOwned(address, size);
            return address;
        }

        // First fit from the bottom of the heap, like the IOP sysmem allocator, so freed blocks are reused.
        uint32_t candidate = alignUp(HeapBase, alignment);
        for (;;)
        {
            bool overlap = false;
            for (const auto &block : m_allocations)
            {
                if (candidate < block.address + block.size && block.address < candidate + size)
                {
                    candidate = alignUp(block.address + block.size, alignment);
                    overlap = true;
                    break;
                }
            }
            if (!overlap)
                break;
        }
        if (candidate > HeapLimit || size > HeapLimit - candidate)
        {
            // Spill into the unused top of the module arena, growing downward.
            constexpr uint32_t kArenaGuard = 0x1000u;
            const uint32_t alignMask = ~(alignment - 1u);
            // First fit downward from HeapBase, so blocks freed in the low heap are reused.
            if (HeapBase < size)
                return 0u;
            uint32_t low = (HeapBase - size) & alignMask;
            for (bool moved = true; moved;)
            {
                moved = false;
                for (const auto &block : m_allocations)
                {
                    if (low < block.address + block.size && block.address < low + size)
                    {
                        if (block.address < size)
                            return 0u;
                        low = (block.address - size) & alignMask;
                        moved = true;
                    }
                }
            }
            if (low < m_moduleArenaTop + kArenaGuard)
                return 0u;
            m_allocations.push_back({low, size});
            markOwned(low, size);
            m_lowHeapFloor = std::min(m_lowHeapFloor, low);
            return low;
        }
        m_allocations.push_back({candidate, size});
        markOwned(candidate, size);
        m_heapCursor = std::max(m_heapCursor, candidate + size);
        return candidate;
    }

    bool IopMemory::freeAllocation(uint32_t address)
    {
        if (allocTrace())
            std::fprintf(stderr, "[IOP:free] %x\n", address);
        const auto block = std::find_if(m_allocations.begin(), m_allocations.end(),
                                        [&](const Allocation &candidate)
                                        { return candidate.address == address; });
        if (block == m_allocations.end())
            return false;
        std::fill(m_owned.begin() + block->address,
                  m_owned.begin() + block->address + block->size,
                  uint8_t{0});
        m_allocations.erase(block);
        return true;
    }

    uint32_t IopMemory::maxFreeMemory() const
    {
        const uint32_t high = m_heapCursor < HeapLimit ? HeapLimit - m_heapCursor : 0u;
        const uint32_t low = m_lowHeapFloor > m_moduleArenaTop + 0x1000u ? m_lowHeapFloor - m_moduleArenaTop - 0x1000u : 0u;
        return std::max(high, low);
    }

    std::optional<IopMemory::Allocation> IopMemory::allocationContaining(uint32_t address) const
    {
        const auto block = std::find_if(m_allocations.begin(), m_allocations.end(),
                                        [&](const Allocation &candidate)
                                        {
                                            return address >= candidate.address &&
                                                   address < candidate.address + candidate.size;
                                        });
        if (block == m_allocations.end())
            return std::nullopt;
        return *block;
    }

    std::string IopMemory::readString(uint32_t address, size_t limit) const
    {
        std::string result;
        result.reserve(std::min<size_t>(limit, 64u));
        for (size_t i = 0; i < limit; ++i)
        {
            const char ch = static_cast<char>(read8(address + static_cast<uint32_t>(i)));
            if (ch == '\0')
                break;
            result.push_back(ch);
        }
        return result;
    }

    namespace
    {
        template <typename T>
        void putValue(std::vector<uint8_t> &out, const T &v)
        {
            const auto *p = reinterpret_cast<const uint8_t *>(&v);
            out.insert(out.end(), p, p + sizeof(T));
        }
        void putBytes(std::vector<uint8_t> &out, const std::vector<uint8_t> &v)
        {
            putValue(out, static_cast<uint64_t>(v.size()));
            out.insert(out.end(), v.begin(), v.end());
        }
        struct StateReader
        {
            const uint8_t *p, *end;
            bool ok = true;
            template <typename T>
            T value()
            {
                T v{};
                if (static_cast<size_t>(end - p) < sizeof(T))
                {
                    ok = false;
                    return v;
                }
                std::memcpy(&v, p, sizeof(T));
                p += sizeof(T);
                return v;
            }
            bool bytes(std::vector<uint8_t> &v)
            {
                const uint64_t n = value<uint64_t>();
                if (!ok || n != v.size() || static_cast<uint64_t>(end - p) < n)
                    return ok = false;
                std::memcpy(v.data(), p, n);
                p += n;
                return true;
            }
        };
    }

    void IopMemory::saveState(std::vector<uint8_t> &out) const
    {
        putValue(out, uint32_t{1}); // layout version
        putBytes(out, m_ram);
        putBytes(out, m_owned);
        putBytes(out, m_scratch);
        putValue(out, static_cast<uint64_t>(m_hardware.size()));
        for (const auto &[address, value] : m_hardware)
        {
            putValue(out, address);
            putValue(out, value);
        }
        putValue(out, static_cast<uint64_t>(m_allocations.size()));
        for (const Allocation &a : m_allocations)
        {
            putValue(out, a.address);
            putValue(out, a.size);
        }
        putValue(out, m_heapCursor);
        putValue(out, m_lowHeapFloor);
        putValue(out, m_moduleArenaTop);
        putValue(out, m_interruptStatus);
        putValue(out, m_interruptMask);
        putValue(out, m_interruptControl);
    }

    bool IopMemory::loadState(const std::vector<uint8_t> &in)
    {
        StateReader r{in.data(), in.data() + in.size()};
        if (r.value<uint32_t>() != 1u)
            return false;
        std::vector<uint8_t> ram(m_ram.size()), owned(m_owned.size()), scratch(m_scratch.size());
        if (!r.bytes(ram) || !r.bytes(owned) || !r.bytes(scratch))
            return false;
        std::unordered_map<uint32_t, uint32_t> hardware;
        for (uint64_t n = r.value<uint64_t>(); r.ok && n > 0; --n)
        {
            const uint32_t address = r.value<uint32_t>();
            hardware[address] = r.value<uint32_t>();
        }
        std::vector<Allocation> allocations;
        for (uint64_t n = r.value<uint64_t>(); r.ok && n > 0; --n)
        {
            Allocation a;
            a.address = r.value<uint32_t>();
            a.size = r.value<uint32_t>();
            allocations.push_back(a);
        }
        const uint32_t heapCursor = r.value<uint32_t>();
        const uint32_t lowHeapFloor = r.value<uint32_t>();
        const uint32_t moduleArenaTop = r.value<uint32_t>();
        const uint32_t interruptStatus = r.value<uint32_t>();
        const uint32_t interruptMask = r.value<uint32_t>();
        const uint32_t interruptControl = r.value<uint32_t>();
        if (!r.ok || r.p != r.end)
            return false;
        // Copied in place: other parts of the emulator keep pointers into these buffers.
        std::copy(ram.begin(), ram.end(), m_ram.begin());
        std::copy(owned.begin(), owned.end(), m_owned.begin());
        std::copy(scratch.begin(), scratch.end(), m_scratch.begin());
        m_hardware.swap(hardware);
        m_allocations.swap(allocations);
        m_heapCursor = heapCursor;
        m_lowHeapFloor = lowHeapFloor;
        m_moduleArenaTop = moduleArenaTop;
        m_interruptStatus = interruptStatus;
        m_interruptMask = interruptMask;
        m_interruptControl = interruptControl;
        m_dmaStart.reset();
        return true;
    }
}
