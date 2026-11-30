#pragma once

#include <atomic>
#include <map>
#include <memory>
#include <shared_mutex>
#include <span>
#include <vector>

#include "common/types.h"
#include "hle/kernel/gpu_memory.h"
#include "render/vulkan/device.h"

// The native renderer's copy of the game's memory in video memory (N3b, ESCOPO_ATUAL.md).
//
// The game maps 4 GiB in all, and its shaders read through raw buffers that span all of it, so
// every mapping is mirrored whole, at the same offsets, in blocks of video memory the CPU maps
// (resizable BAR: the CPU writes it at bus speed, no staging copies). Each block is a buffer
// with a device address, which is how shaders reach game memory (buffer device addresses; the
// shader translator's page table points into the blocks).
//
// Pages the CPU writes are marked dirty — in shadow mode as the GPU layer's write tracking
// reports them (gpu::SetCpuWriteObserver), later by the native renderer's own tracking — and
// copied from game memory (through the backing mapping, never protected) when Flush runs, before
// the GPU work that reads them.
//
// Not handled yet: aliases (the same physical memory mapped twice: a write through one address
// does not dirty the other copy) and pages the GPU writes (the mirror then holds the newer data,
// and game memory has to get it back when the CPU reads it: N5).

namespace render::native {

class MemoryMirror final : public hle::kernel::GpuMemoryObserver {
public:
    // Created on the native renderer's own device; null when the device or mapped video memory
    // is missing (logged).
    static MemoryMirror* Create(vk::Device& device);

    // GpuMemoryObserver: mappings come and go (the memory manager's threads).
    void OnMapped(u64 address, u64 size) override;
    void OnUnmapped(u64 address, u64 size) override;
    void OnProtectionChanged(u64, u64) override {}

    // The CPU wrote [address, address + size): those pages are copied at the next Flush. Any
    // thread (the write tracking's).
    void NoteCpuWrite(u64 address, u64 size);
    // GPU work uses [address, address + size): pages are copied again at the next Flush until
    // they are used while the GPU layer tracks their writes (in shadow mode the layer only
    // reports writes to memory it tracks, and it starts tracking a page only when it first binds
    // it, later than the frontend resolves the work; writes in between were never reported).
    void NoteUse(u64 address, u64 size);
    // Copies every dirty page from game memory into the mirror. Returns the bytes copied.
    u64 Flush();
    // The device address of game address `address` (0 if it is not mirrored).
    u64 DeviceAddress(u64 address) const;
    // The buffer and offset holding [address, address + size), when one block holds all of it.
    bool Locate(u64 address, u64 size, VkBuffer& buffer, u64& offset) const;
    // The pieces of [address, address + size) in the mirror's blocks, in order; holes (nothing
    // mapped) have a null buffer. False when nothing of it is mirrored.
    struct Piece {
        VkBuffer buffer;
        u64 offset, size;
    };
    bool Pieces(u64 address, u64 size, std::vector<Piece>& out) const;

    // Validation: compares the given game pages (4 KiB, page-aligned addresses) with the mirror.
    // Pages still dirty (not flushed) and pages the GPU layer's GPU wrote are skipped, counted.
    struct VerifyResult {
        u64 checked = 0, different = 0, dirty = 0, layer_gpu = 0, unmirrored = 0;
        u64 different_unprotected = 0; // differing where the layer's tracking is off
        u64 first_different = 0;
    };
    VerifyResult Verify(std::span<const u64> pages);

    // Video memory held, in bytes.
    u64 Size() const {
        return mirrored_bytes.load(std::memory_order_relaxed);
    }

private:
    static constexpr u64 PageBits = 12;
    static constexpr u64 MaxBlockSize = 256ull << 20;

    struct Block {
        u64 start = 0, size = 0; // game addresses [start, start + size)
        vk::HostBuffer buffer;
        u64 device_address = 0;
        std::unique_ptr<std::atomic<u64>[]> dirty; // a bit per page
        // A bit per page: NoteUse saw it while the GPU layer tracked writes there (copied once
        // more then; from that point on every write is reported). Shadow mode.
        std::unique_ptr<std::atomic<u64>[]> used;
        std::atomic<bool> any_dirty{false};
        std::unique_ptr<u64[]> recheck; // pages the last flush copied (Flush only)
        bool any_recheck = false;
        u64 DirtyWords() const {
            return ((size >> PageBits) + 63) / 64;
        }
    };

    explicit MemoryMirror(vk::Device& device) : device{device} {}
    // The block holding `address` (shared lock held by the caller).
    Block* Find(u64 address) const;
    void AddBlocks(u64 address, u64 size);
    static void CopyIn(Block& block, u64 offset, u64 size);

    vk::Device& device;
    mutable std::shared_mutex mutex;
    std::map<u64, std::unique_ptr<Block>> blocks; // by start address
    std::atomic<u64> mirrored_bytes{0};
};

} // namespace render::native
