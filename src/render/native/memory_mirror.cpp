#include "render/native/memory_mirror.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <mutex>

#include "common/log.h"
#include "gpu/gpu.h"

namespace render::native {

MemoryMirror* MemoryMirror::Create(vk::Device& device) {
    if (device.MappedVramSize() == 0) {
        LOG_ERROR("Native", "memory mirror: no video memory the CPU can map (resizable BAR)");
        return nullptr;
    }
    auto* mirror = new MemoryMirror{device};
    // What the game mapped before the mirror existed (the executable, mostly); later mappings
    // arrive through OnMapped.
    for (const auto& [start, end] : hle::kernel::MappedRanges()) {
        mirror->AddBlocks(start, end - start);
    }
    hle::kernel::SetNativeMemoryObserver(mirror);
    LOG_INFO("Native", "memory mirror: {:.2f} GiB of game memory in video memory",
             mirror->Size() / double(1ull << 30));
    return mirror;
}

void MemoryMirror::OnMapped(u64 address, u64 size) {
    AddBlocks(address, size);
}

void MemoryMirror::OnUnmapped(u64 address, u64 size) {
    std::unique_lock lock{mutex};
    const u64 end = address + size;
    for (auto it = blocks.lower_bound(address); it != blocks.end() && it->first < end;) {
        Block& block = *it->second;
        if (block.start + block.size > end) {
            // A partial unmap: the rest of the block stays (its pages are simply never used).
            ++it;
            continue;
        }
        mirrored_bytes.fetch_sub(block.size, std::memory_order_relaxed);
        device.Destroy(block.buffer); // the shadow mirror runs no GPU work yet
        it = blocks.erase(it);
    }
}

void MemoryMirror::AddBlocks(u64 address, u64 size) {
    std::unique_lock lock{mutex};
    for (u64 offset = 0; offset < size;) {
        const u64 start = address + offset;
        // A mapping over one that was never unmapped (remapped): keep the existing block.
        if (Find(start)) {
            offset += u64{1} << PageBits;
            continue;
        }
        u64 length = std::min(MaxBlockSize, size - offset);
        if (const auto next = blocks.lower_bound(start); next != blocks.end()) {
            length = std::min(length, next->first - start);
        }
        auto block = std::make_unique<Block>();
        block->start = start;
        block->size = length;
        if (!device.CreateMappedVramBuffer(length, block->buffer)) {
            LOG_ERROR("Native", "memory mirror: no video memory for {:#x}+{:#x}", start, length);
            return;
        }
        block->device_address = device.DeviceAddress(block->buffer);
        block->dirty = std::make_unique<std::atomic<u64>[]>(block->DirtyWords());
        block->used = std::make_unique<std::atomic<u64>[]>(block->DirtyWords());
        block->recheck = std::make_unique<u64[]>(block->DirtyWords());
        CopyIn(*block, 0, length);
        mirrored_bytes.fetch_add(length, std::memory_order_relaxed);
        blocks.emplace(start, std::move(block));
        offset += length;
    }
}

MemoryMirror::Block* MemoryMirror::Find(u64 address) const {
    auto it = blocks.upper_bound(address);
    if (it == blocks.begin()) {
        return nullptr;
    }
    --it;
    Block* block = it->second.get();
    return address < block->start + block->size ? block : nullptr;
}

void MemoryMirror::CopyIn(Block& block, u64 offset, u64 size) {
    // Through the backing mapping, which write tracking never protects; mapped memory may have
    // holes in its backing (nothing behind a page yet): those are left as they are.
    while (size > 0) {
        const u64 address = block.start + offset;
        const u8* source = hle::kernel::BackingAddress(address);
        const u64 run = source ? hle::kernel::ClampToMapped(address, size) : 0;
        constexpr u64 PageSize = u64{1} << PageBits;
        const u64 step =
            run ? std::min(run, size) : std::min(size, PageSize - (address & (PageSize - 1)));
        if (source) {
            std::memcpy(block.buffer.data + offset, source, step);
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
        Block* block = Find(at);
        if (!block) {
            at = (at & ~((u64{1} << PageBits) - 1)) + (u64{1} << PageBits);
            continue;
        }
        const u64 block_end = std::min(end, block->start + block->size);
        const u64 first = (at - block->start) >> PageBits;
        const u64 last = (block_end - 1 - block->start) >> PageBits;
        for (u64 page = first; page <= last; ++page) {
            block->dirty[page / 64].fetch_or(u64{1} << (page % 64), std::memory_order_relaxed);
        }
        block->any_dirty.store(true, std::memory_order_release);
        at = block_end;
    }
}

void MemoryMirror::NoteUse(u64 address, u64 size) {
    if (size == 0) {
        return;
    }
    std::shared_lock lock{mutex};
    const u64 end = address + size;
    for (u64 at = address; at < end;) {
        Block* block = Find(at);
        if (!block) {
            at = (at & ~((u64{1} << PageBits) - 1)) + (u64{1} << PageBits);
            continue;
        }
        const u64 block_end = std::min(end, block->start + block->size);
        const u64 first = (at - block->start) >> PageBits;
        const u64 last = (block_end - 1 - block->start) >> PageBits;
        bool any = false;
        for (u64 page = first; page <= last; ++page) {
            const u64 bit = u64{1} << (page % 64);
            if (block->used[page / 64].load(std::memory_order_relaxed) & bit) {
                continue;
            }
            if (gpu::LayerTracksWrites(block->start + (page << PageBits))) {
                block->used[page / 64].fetch_or(bit, std::memory_order_relaxed);
            }
            block->dirty[page / 64].fetch_or(bit, std::memory_order_relaxed);
            any = true;
        }
        if (any) {
            block->any_dirty.store(true, std::memory_order_release);
        }
        at = block_end;
    }
}

u64 MemoryMirror::Flush() {
    std::shared_lock lock{mutex};
    u64 copied = 0;
    for (auto& [start, owned] : blocks) {
        Block& block = *owned;
        const bool dirty = block.any_dirty.exchange(false, std::memory_order_acq_rel);
        const bool recheck = block.any_recheck;
        if (!dirty && !recheck) {
            continue;
        }
        block.any_recheck = dirty;
        const u64 words = block.DirtyWords();
        for (u64 word = 0; word < words; ++word) {
            // Pages copied at the last flush are copied once more (shadow mode): the GPU layer
            // reports a write when it faults, before the write lands, and writes that follow
            // until it protects the page again are not reported.
            const u64 fresh = block.dirty[word].exchange(0, std::memory_order_acq_rel);
            u64 bits = fresh | block.recheck[word];
            block.recheck[word] = fresh;
            while (bits) {
                // A run of dirty pages in this word.
                const u32 first = static_cast<u32>(std::countr_zero(bits));
                const u32 count = static_cast<u32>(std::countr_one(bits >> first));
                const u64 offset = (word * 64 + first) << PageBits;
                const u64 length =
                    std::min<u64>(u64{count} << PageBits, block.size - std::min(offset, block.size));
                CopyIn(block, offset, length);
                copied += length;
                bits &= count == 64 ? 0 : ~(((u64{1} << count) - 1) << first);
            }
        }
    }
    return copied;
}

u64 MemoryMirror::DeviceAddress(u64 address) const {
    std::shared_lock lock{mutex};
    const Block* block = Find(address);
    return block ? block->device_address + (address - block->start) : 0;
}

bool MemoryMirror::Locate(u64 address, u64 size, VkBuffer& buffer, u64& offset) const {
    std::shared_lock lock{mutex};
    const Block* block = Find(address);
    if (!block || address + size > block->start + block->size) {
        return false;
    }
    buffer = block->buffer.buffer;
    offset = address - block->start;
    return true;
}

bool MemoryMirror::Pieces(u64 address, u64 size, std::vector<Piece>& out) const {
    std::shared_lock lock{mutex};
    out.clear();
    bool any = false;
    for (u64 at = address, end = address + size; at < end;) {
        const Block* block = Find(at);
        if (!block) {
            // A hole (memory the game has not mapped yet: streamed mips): up to the next block.
            const auto next = blocks.upper_bound(at);
            const u64 hole_end = next == blocks.end() ? end : std::min(end, next->first);
            out.push_back({VK_NULL_HANDLE, 0, hole_end - at});
            at = hole_end;
            continue;
        }
        any = true;
        const u64 length = std::min(end, block->start + block->size) - at;
        out.push_back({block->buffer.buffer, at - block->start, length});
        at += length;
    }
    return any;
}

MemoryMirror::VerifyResult MemoryMirror::Verify(std::span<const u64> pages) {
    VerifyResult result;
    std::shared_lock lock{mutex};
    for (const u64 page : pages) {
        Block* block = Find(page);
        const u8* game = hle::kernel::BackingAddress(page);
        if (!block || !game || page + (u64{1} << PageBits) > block->start + block->size) {
            ++result.unmirrored;
            continue;
        }
        const u64 index = (page - block->start) >> PageBits;
        if (block->dirty[index / 64].load(std::memory_order_relaxed) & (u64{1} << (index % 64))) {
            ++result.dirty;
            continue;
        }
        if (gpu::LayerGpuModified(page, u64{1} << PageBits)) {
            ++result.layer_gpu; // the layer's GPU wrote it: game memory may not have it yet
            continue;
        }
        ++result.checked;
        // Reading mapped video memory is slow (uncached): a few pages per check only.
        if (std::memcmp(block->buffer.data + (page - block->start), game, u64{1} << PageBits) != 0) {
            // Unprotected in the layer (written since its last upload): later writes there were
            // not reported, so the difference is expected in shadow mode.
            if (gpu::LayerCpuModified(page, u64{1} << PageBits)) {
                ++result.different_unprotected;
            } else {
                if (result.different++ == 0) {
                    result.first_different = page;
                }
            }
        }
    }
    return result;
}

} // namespace render::native
