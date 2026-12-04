#pragma once

#include <array>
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
// Every mapping of the game is mirrored in video memory the CPU maps (resizable BAR: the CPU
// writes it at bus speed, no staging copies), in chunks of 2 MiB aligned to the game's addresses,
// suballocated from large slabs. The GPU reaches the mirror through sparse buffers ("windows") of
// 2 GiB, one starting at every GiB of the game's address space, so that windows overlap by 1 GiB:
// every chunk is bound into the two windows that cover it, and any range of up to 1 GiB lies
// whole in the window starting at the GiB below it — with contiguous device addresses, which is
// what the game's shaders need (raw buffers of any size, read through their address, like the GPU
// layer's sparse arenas). Holes (nothing mapped) are not bound: reads there give 0.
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
    // Created on the native renderer's own device; null when the device cannot back sparse
    // buffers with video memory the CPU maps (logged).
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

    // Ranges of up to this size lie whole in one window.
    static constexpr u64 MaxRange = u64{1} << 30;
    // The device address of game address `address` (0 if no window covers it); valid for the
    // MaxRange bytes that follow.
    u64 DeviceAddress(u64 address) const;
    // The window buffer and offset holding [address, address + size) (size <= MaxRange).
    bool Locate(u64 address, u64 size, VkBuffer& buffer, u64& offset) const;
    // The pieces of [address, address + size): one piece, or false.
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
    static constexpr u64 ChunkBits = 21;
    static constexpr u64 ChunkSize = u64{1} << ChunkBits;
    static constexpr u64 PagesPerChunk = ChunkSize >> PageBits; // 512
    static constexpr u64 Words = PagesPerChunk / 64;            // 8
    static constexpr u64 WindowBits = 30;
    static constexpr u64 WindowSize = u64{2} << WindowBits;
    static constexpr u64 SlabSize = 256ull << 20;

    struct Chunk {
        u64 address = 0; // game address of its first byte
        VkDeviceMemory memory = VK_NULL_HANDLE;
        u64 memory_offset = 0;
        u8* data = nullptr;
        std::array<std::atomic<u64>, Words> dirty{}; // a bit per page
        // A bit per page: NoteUse saw it while the GPU layer tracked writes there (copied once
        // more then; from that point on every write is reported). Shadow mode.
        std::array<std::atomic<u64>, Words> used{};
        std::atomic<bool> any_dirty{false};
        std::array<u64, Words> recheck{}; // pages the last flush copied (Flush only)
        bool any_recheck = false;
    };
    struct Window {
        VkBuffer buffer = VK_NULL_HANDLE;
        u64 device_address = 0;
    };

    explicit MemoryMirror(vk::Device& device) : device{device} {}
    // The chunk holding `address`, or null (shared lock held by the caller).
    Chunk* Find(u64 address) const;
    // Makes the chunks of [address, address + size) (unique lock held by the caller).
    void AddChunks(u64 address, u64 size);
    bool BindChunk(Chunk& chunk, bool bind);
    Window* EnsureWindow(u64 index);
    static void CopyIn(Chunk& chunk, u64 offset, u64 size);

    vk::Device& device;
    mutable std::shared_mutex mutex;
    std::map<u64, std::unique_ptr<Chunk>> chunks; // by chunk index (address >> ChunkBits)
    std::map<u64, Window> windows;                 // by window index (address >> WindowBits)
    // The windows of the first TiB, published as they are made (windows are never removed):
    // Locate and DeviceAddress, called for every buffer of every item, read it without the lock.
    std::array<std::atomic<const Window*>, 1024> window_table{};
    const Window* WindowAt(u64 index) const;
    std::vector<vk::Device::MappedMemory> slabs;
    u64 slab_used = SlabSize; // bytes handed out of the last slab
    std::vector<std::pair<VkDeviceMemory, u64>> free_chunks; // {slab memory, offset}
    std::map<VkDeviceMemory, u8*> slab_data;
    std::atomic<u64> mirrored_bytes{0};
    bool failed = false;
};

} // namespace render::native
