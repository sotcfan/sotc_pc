#include "render/native/memory_mirror.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <mutex>
#include <tuple>

#include "common/log.h"
#include "gpu/gpu.h"

namespace render::native {

MemoryMirror* MemoryMirror::Create(vk::Device& device) {
    if (device.MappedVramSize() == 0) {
        LOG_ERROR("Native", "memory mirror: no video memory the CPU can map (resizable BAR)");
        return nullptr;
    }
    auto* mirror = new MemoryMirror{device};
    {
        std::unique_lock lock{mirror->mutex};
        // What the game mapped before the mirror existed; later mappings come through OnMapped.
        for (const auto& [start, end] : hle::kernel::MappedRanges()) {
            mirror->AddChunks(start, end - start);
        }
    }
    if (mirror->failed) {
        LOG_ERROR("Native", "memory mirror: sparse buffers backed by mapped video memory are not "
                            "available");
        delete mirror;
        return nullptr;
    }
    hle::kernel::SetNativeMemoryObserver(mirror);
    LOG_INFO("Native", "memory mirror: {:.2f} GiB of game memory in video memory, {} windows",
             mirror->Size() / double(1ull << 30), mirror->windows.size());
    return mirror;
}

void MemoryMirror::OnMapped(u64 address, u64 size) {
    std::unique_lock lock{mutex};
    AddChunks(address, size);
}

void MemoryMirror::OnUnmapped(u64 address, u64 size) {
    std::unique_lock lock{mutex};
    // Chunks wholly inside the range go; a chunk only partly unmapped stays (its other pages
    // may still be mapped).
    const u64 first = (address + ChunkSize - 1) >> ChunkBits;
    const u64 end = (address + size) >> ChunkBits;
    for (auto it = chunks.lower_bound(first); it != chunks.end() && it->first < end;) {
        Chunk& chunk = *it->second;
        BindChunk(chunk, false);
        free_chunks.emplace_back(chunk.memory, chunk.memory_offset);
        mirrored_bytes.fetch_sub(ChunkSize, std::memory_order_relaxed);
        it = chunks.erase(it);
    }
}

MemoryMirror::Window* MemoryMirror::EnsureWindow(u64 index) {
    if (const auto it = windows.find(index); it != windows.end()) {
        return &it->second;
    }
    Window window;
    if (!device.CreateSparseBuffer(WindowSize, window.buffer, window.device_address) ||
        !device.SparseMappedVram()) {
        failed = true;
        return nullptr;
    }
    Window& added = windows.emplace(index, window).first->second;
    if (index < window_table.size()) {
        window_table[index].store(&added, std::memory_order_release); // map nodes do not move
    }
    // Chunks made before this window existed are bound into it too.
    const u64 first = (index << WindowBits) >> ChunkBits;
    const u64 last = ((index << WindowBits) + WindowSize) >> ChunkBits;
    std::vector<VkSparseMemoryBind> binds;
    for (auto it = chunks.lower_bound(first); it != chunks.end() && it->first < last; ++it) {
        binds.push_back({
            .resourceOffset = it->second->address - (index << WindowBits),
            .size = ChunkSize,
            .memory = it->second->memory,
            .memoryOffset = it->second->memory_offset,
        });
    }
    if (!binds.empty()) {
        const VkSparseBufferMemoryBindInfo info{
            .buffer = added.buffer,
            .bindCount = static_cast<u32>(binds.size()),
            .pBinds = binds.data(),
        };
        device.BindSparse({&info, 1});
    }
    return &added;
}

bool MemoryMirror::BindChunk(Chunk& chunk, bool bind) {
    // The two windows that cover the chunk: the one starting at its GiB and the one before.
    const u64 index = chunk.address >> WindowBits;
    std::array<VkSparseBufferMemoryBindInfo, 2> infos{};
    std::array<VkSparseMemoryBind, 2> binds{};
    u32 count = 0;
    for (const u64 w : {index, index - 1}) {
        if (w > index) { // index 0 has no window before it
            continue;
        }
        Window* window = EnsureWindow(w);
        if (!window) {
            return false;
        }
        binds[count] = {
            .resourceOffset = chunk.address - (w << WindowBits),
            .size = ChunkSize,
            .memory = bind ? chunk.memory : VK_NULL_HANDLE,
            .memoryOffset = bind ? chunk.memory_offset : 0,
        };
        infos[count] = {.buffer = window->buffer, .bindCount = 1, .pBinds = &binds[count]};
        ++count;
    }
    return device.BindSparse({infos.data(), count});
}

void MemoryMirror::AddChunks(u64 address, u64 size) {
    if (size == 0 || failed) {
        return;
    }
    const u64 first = address >> ChunkBits;
    const u64 last = (address + size - 1) >> ChunkBits;
    for (u64 index = first; index <= last; ++index) {
        Chunk* chunk = nullptr;
        if (const auto it = chunks.find(index); it != chunks.end()) {
            chunk = it->second.get();
        } else {
            auto made = std::make_unique<Chunk>();
            made->address = index << ChunkBits;
            if (!free_chunks.empty()) {
                std::tie(made->memory, made->memory_offset) = free_chunks.back();
                free_chunks.pop_back();
            } else {
                if (slab_used == SlabSize) {
                    vk::Device::MappedMemory slab;
                    if (!device.AllocateMappedVram(SlabSize, slab)) {
                        LOG_ERROR("Native", "memory mirror: out of mapped video memory");
                        failed = true;
                        return;
                    }
                    slabs.push_back(slab);
                    slab_data[slab.memory] = slab.data;
                    slab_used = 0;
                }
                made->memory = slabs.back().memory;
                made->memory_offset = slab_used;
                slab_used += ChunkSize;
            }
            made->data = slab_data[made->memory] + made->memory_offset;
            std::memset(made->data, 0, ChunkSize); // holes read as 0
            if (!BindChunk(*made, true)) {
                failed = true;
                return;
            }
            chunk = chunks.emplace(index, std::move(made)).first->second.get();
            mirrored_bytes.fetch_add(ChunkSize, std::memory_order_relaxed);
        }
        // The newly mapped part of the chunk, from game memory.
        const u64 from = std::max(address, chunk->address);
        const u64 to = std::min(address + size, chunk->address + ChunkSize);
        CopyIn(*chunk, from - chunk->address, to - from);
    }
}

MemoryMirror::Chunk* MemoryMirror::Find(u64 address) const {
    const auto it = chunks.find(address >> ChunkBits);
    return it == chunks.end() ? nullptr : it->second.get();
}

void MemoryMirror::CopyIn(Chunk& chunk, u64 offset, u64 size) {
    // Through the backing mapping, which write tracking never protects; pages with nothing behind
    // them are left as they are.
    constexpr u64 PageSize = u64{1} << PageBits;
    while (size > 0) {
        const u64 address = chunk.address + offset;
        const u8* source = hle::kernel::BackingAddress(address);
        const u64 run = source ? hle::kernel::ClampToMapped(address, size) : 0;
        const u64 step =
            run ? std::min(run, size) : std::min(size, PageSize - (address & (PageSize - 1)));
        if (source) {
            std::memcpy(chunk.data + offset, source, step);
        }
        offset += step;
        size -= step;
    }
}

void MemoryMirror::NoteCpuWrite(u64 address, u64 size) {
    if (size == 0) {
        return;
    }
    std::shared_lock lock{mutex};
    const u64 end = address + size;
    for (u64 at = address; at < end;) {
        const u64 chunk_end = ((at >> ChunkBits) + 1) << ChunkBits;
        if (Chunk* chunk = Find(at)) {
            const u64 stop = std::min(end, chunk_end);
            const u64 first = (at - chunk->address) >> PageBits;
            const u64 last = (stop - 1 - chunk->address) >> PageBits;
            for (u64 page = first; page <= last; ++page) {
                chunk->dirty[page / 64].fetch_or(u64{1} << (page % 64), std::memory_order_relaxed);
            }
            chunk->any_dirty.store(true, std::memory_order_release);
        }
        at = chunk_end;
    }
}

void MemoryMirror::NoteUse(u64 address, u64 size) {
    if (size == 0) {
        return;
    }
    std::shared_lock lock{mutex};
    const u64 end = address + size;
    for (u64 at = address; at < end;) {
        const u64 chunk_end = ((at >> ChunkBits) + 1) << ChunkBits;
        if (Chunk* chunk = Find(at)) {
            const u64 stop = std::min(end, chunk_end);
            const u64 first = (at - chunk->address) >> PageBits;
            const u64 last = (stop - 1 - chunk->address) >> PageBits;
            bool any = false;
            for (u64 page = first; page <= last; ++page) {
                const u64 bit = u64{1} << (page % 64);
                if (chunk->used[page / 64].load(std::memory_order_relaxed) & bit) {
                    continue;
                }
                if (gpu::LayerTracksWrites(chunk->address + (page << PageBits))) {
                    chunk->used[page / 64].fetch_or(bit, std::memory_order_relaxed);
                }
                chunk->dirty[page / 64].fetch_or(bit, std::memory_order_relaxed);
                any = true;
            }
            if (any) {
                chunk->any_dirty.store(true, std::memory_order_release);
            }
        }
        at = chunk_end;
    }
}

u64 MemoryMirror::Flush() {
    std::shared_lock lock{mutex};
    u64 copied = 0;
    for (auto& [index, owned] : chunks) {
        Chunk& chunk = *owned;
        const bool dirty = chunk.any_dirty.exchange(false, std::memory_order_acq_rel);
        if (!dirty && !chunk.any_recheck) {
            continue;
        }
        chunk.any_recheck = dirty;
        for (u64 word = 0; word < Words; ++word) {
            // Pages copied at the last flush are copied once more (shadow mode): the GPU layer
            // reports a write when it faults, before the write lands, and writes that follow
            // until it protects the page again are not reported.
            const u64 fresh = chunk.dirty[word].exchange(0, std::memory_order_acq_rel);
            u64 bits = fresh | chunk.recheck[word];
            chunk.recheck[word] = fresh;
            while (bits) {
                const u32 first = static_cast<u32>(std::countr_zero(bits));
                const u32 count = static_cast<u32>(std::countr_one(bits >> first));
                const u64 offset = (word * 64 + first) << PageBits;
                CopyIn(chunk, offset, u64{count} << PageBits);
                copied += u64{count} << PageBits;
                bits &= count == 64 ? 0 : ~(((u64{1} << count) - 1) << first);
            }
        }
    }
    return copied;
}

const MemoryMirror::Window* MemoryMirror::WindowAt(u64 index) const {
    if (index < window_table.size()) {
        return window_table[index].load(std::memory_order_acquire);
    }
    std::shared_lock lock{mutex};
    const auto it = windows.find(index);
    return it == windows.end() ? nullptr : &it->second;
}

u64 MemoryMirror::DeviceAddress(u64 address) const {
    const u64 index = address >> WindowBits;
    const Window* window = WindowAt(index);
    return window ? window->device_address + (address - (index << WindowBits)) : 0;
}

bool MemoryMirror::Locate(u64 address, u64 size, VkBuffer& buffer, u64& offset) const {
    if (size > MaxRange) {
        return false;
    }
    const u64 index = address >> WindowBits;
    const Window* window = WindowAt(index);
    if (!window) {
        return false;
    }
    buffer = window->buffer;
    offset = address - (index << WindowBits);
    return true;
}

bool MemoryMirror::Pieces(u64 address, u64 size, std::vector<Piece>& out) const {
    out.clear();
    VkBuffer buffer;
    u64 offset;
    if (!Locate(address, size, buffer, offset)) {
        return false;
    }
    out.push_back({buffer, offset, size});
    return true;
}

MemoryMirror::VerifyResult MemoryMirror::Verify(std::span<const u64> pages) {
    VerifyResult result;
    std::shared_lock lock{mutex};
    constexpr u64 PageSize = u64{1} << PageBits;
    for (const u64 page : pages) {
        Chunk* chunk = Find(page);
        const u8* game = hle::kernel::BackingAddress(page);
        if (!chunk || !game) {
            ++result.unmirrored;
            continue;
        }
        const u64 index = (page - chunk->address) >> PageBits;
        if (chunk->dirty[index / 64].load(std::memory_order_relaxed) & (u64{1} << (index % 64))) {
            ++result.dirty;
            continue;
        }
        if (gpu::LayerGpuModified(page, PageSize)) {
            ++result.layer_gpu; // the layer's GPU wrote it: game memory may not have it yet
            continue;
        }
        ++result.checked;
        if (std::memcmp(chunk->data + (page - chunk->address), game, PageSize) != 0) {
            // Unprotected in the layer (written since its last upload): later writes there were
            // not reported, so the difference is expected in shadow mode.
            if (gpu::LayerCpuModified(page, PageSize)) {
                ++result.different_unprotected;
            } else if (result.different++ == 0) {
                result.first_different = page;
            }
        }
    }
    return result;
}

} // namespace render::native
