// SPDX-FileCopyrightText: Copyright 2024-2026 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <bit>

#include <cstdlib>

#include <algorithm>
#include <atomic>
#include <deque>
#include <mutex>
#include <vector>

#include "common/types.h"
#include "video_core/buffer_cache/region_manager.h"

namespace VideoCore {

class MemoryTracker {
public:
    static constexpr u64 MAX_CPU_PAGE_BITS = 40;
    static constexpr u64 NUM_HIGH_PAGES = 1ULL << (MAX_CPU_PAGE_BITS - HIGHER_PAGE_BITS);
    static constexpr u64 MANAGER_POOL_SIZE = 32;

public:
    explicit MemoryTracker(PageManager& tracker_)
        : tracker{&tracker_}, readbacks_mode{EmulatorSettings.GetReadbacksMode()} {}
    ~MemoryTracker() = default;

    /// Returns true if a region has been modified from the GPU
    bool IsRegionGpuModified(VAddr cpu_addr, u64 size) noexcept {
        return IteratePages(cpu_addr, size, [](RegionManager* manager, u64 offset, u64 size) {
            return manager->template IsRegionModified<Type::GPU>(offset, size);
        });
    }

    /// sotcport: whether every page of a region is GPU-modified (and so read-protected: the CPU
    /// cannot have written any of it unnoticed).
    bool IsRegionFullyGpuModified(VAddr cpu_addr, u64 size) noexcept {
        bool full = true;
        IteratePages(cpu_addr, size, [&full](RegionManager* manager, u64 offset, u64 size) {
            full &= manager->template IsRegionFullyModified<Type::GPU>(offset, size);
        });
        return full;
    }

    /// sotcport (SOTC_ASYNC_WRITE_TRACKING): see PageManager::SyncWrites.
    void SyncWrites(VAddr cpu_addr, u64 size) {
        tracker->SyncWrites(cpu_addr, size);
    }

    /// Returns true if a region has been modified from the CPU
    bool IsRegionCpuModified(VAddr cpu_addr, u64 size) noexcept {
        return IteratePages(cpu_addr, size, [](RegionManager* manager, u64 offset, u64 size) {
            return manager->template IsRegionModified<Type::CPU>(offset, size);
        });
    }

    /// Unmark region as modified from the host GPU
    void UnmarkRegionAsGpuModified(VAddr cpu_addr, u64 size, bool is_write) noexcept {
        IteratePages(cpu_addr, size, [is_write](RegionManager* manager, u64 offset, u64 size) {
            if (is_write) {
                manager->template ChangeRegionState<StateOp::Set, StateOp::Clear>(offset, size);
            } else {
                manager->template ChangeRegionState<StateOp::None, StateOp::Clear>(offset, size);
            }
        });
        if (is_write) {
            NoteCpuDirty(cpu_addr, size); // sotcport: CPU-modified now
        }
    }

    /// Mark region as modified from the CPU
    void MarkRegionAsCpuModified(VAddr cpu_addr, u64 size) noexcept {
        IteratePages(cpu_addr, size, [](RegionManager* manager, u64 offset, u64 size) {
            manager->template ChangeRegionState<StateOp::Set, StateOp::None>(offset, size);
        });
        NoteCpuDirty(cpu_addr, size);
    }

    /// sotcport: [cpu_addr, +size) may have become CPU-modified: its 16 MiB high pages are marked
    /// in a bitmap (cpu_dirty) that BufferCache::SynchronizeDmaBuffers takes, so it syncs those
    /// pages only instead of scanning all resident memory (the scan ran at nearly every draw with
    /// DMA access while the camera turned: ~110,000 write faults a second keep some memory always
    /// modified; ~8% of the draw recording thread, 2026-10-19). Also bumps cpu_marks.
    void NoteCpuDirty(VAddr cpu_addr, u64 size) noexcept {
        if (size == 0) {
            return;
        }
        const u64 first = cpu_addr >> HIGHER_PAGE_BITS;
        const u64 last = std::min<u64>((cpu_addr + size - 1) >> HIGHER_PAGE_BITS,
                                       NUM_HIGH_PAGES - 1);
        for (u64 page = first; page <= last; ++page) {
            cpu_dirty[page / 64].fetch_or(u64{1} << (page % 64), std::memory_order_release);
        }
        cpu_marks.fetch_add(1, std::memory_order_release);
    }

    /// sotcport: calls func(address, size) for every high page marked by NoteCpuDirty since the
    /// last call, clearing the marks first (a write marking again meanwhile is seen next time).
    template <typename Func>
    void TakeCpuDirty(Func&& func) {
        for (u64 word = 0; word < cpu_dirty.size(); ++word) {
            if (cpu_dirty[word].load(std::memory_order_relaxed) == 0) {
                continue;
            }
            u64 bits = cpu_dirty[word].exchange(0, std::memory_order_acq_rel);
            while (bits) {
                const u64 page = word * 64 + std::countr_zero(bits);
                bits &= bits - 1;
                func(page << HIGHER_PAGE_BITS, HIGHER_PAGE_SIZE);
            }
        }
    }

    /// sotcport: changes whenever memory may have become CPU-modified (see
    /// BufferCache::SynchronizeDmaBuffers).
    [[nodiscard]] u64 CpuMarks() const noexcept {
        return cpu_marks.load(std::memory_order_acquire);
    }
    void NoteCpuMarks() noexcept {
        cpu_marks.fetch_add(1, std::memory_order_release);
    }

    /// sotcport: see RegionManager::ExtendWriteFault.
    void ExtendWriteFault(VAddr cpu_addr, u64 size) noexcept {
        IteratePages(cpu_addr, size, [](RegionManager* manager, u64 offset, u64 size) {
            manager->ExtendWriteFault(offset, size);
        });
        NoteCpuDirty(cpu_addr, size);
    }

    /// Removes all protection from a page and ensures GPU data has been flushed if requested
    void InvalidateRegion(VAddr cpu_addr, u64 size, auto&& on_flush) noexcept {
        if (readbacks_mode == GpuReadbacksMode::Disabled) {
            return MarkRegionAsCpuModified(cpu_addr, size);
        }
        bool should_flush = false;
        IteratePages(cpu_addr, size, [&should_flush](RegionManager* manager, u64 offset, u64 size) {
            const auto bounds = manager->GetBounds(offset, size);
            manager->Lock(bounds);
            const bool modified = manager->template IsRegionModified<Type::GPU>(offset, size);
            if (!modified) {
                manager->template ChangeRegionState<StateOp::Set, StateOp::None, false>(offset,
                                                                                        size);
            }
            should_flush |= modified;
            manager->Unlock(bounds);
        });
        NoteCpuDirty(cpu_addr, size);
        if (should_flush) {
            on_flush();
        }
    }

    /// Call 'func' for each CPU modified range and unmark those pages as CPU modified
    void ForEachUploadRange(VAddr cpu_addr, u64 size, bool is_written, auto&& func) {
        IteratePages<true>(
            cpu_addr, size, [&func, is_written](RegionManager* manager, u64 offset, u64 size) {
                // sotcport: buffers are bound for every draw and mostly have nothing to
                // upload; for a read-only use that means nothing to change either, so skip the
                // lock and the state update. A CPU write racing with this check is no different
                // from one landing right after the locked scan.
                // SOTC_NO_UPLOAD_PRECHECK=1 turns this off (diagnostics).
                static const bool precheck = !std::getenv("SOTC_NO_UPLOAD_PRECHECK");
                if (precheck && !is_written &&
                    !manager->template IsRegionModified<Type::CPU>(offset, size)) {
                    return;
                }
                // sotcport: the same for a buffer bound for writing again (dispatch after
                // dispatch): nothing CPU-modified and every page already GPU-modified (and read
                // protected) means nothing changes. A readback completing meanwhile cannot clear
                // these pages: the buffer cache added the exact range first (ObtainBuffer).
                if (precheck && is_written &&
                    !manager->template IsRegionModified<Type::CPU>(offset, size) &&
                    manager->template IsRegionFullyModified<Type::GPU>(offset, size)) {
                    return;
                }
                if (is_written) {
                    manager->template ForEachModifiedRange<Type::CPU, StateOp::Clear, StateOp::Set>(
                        offset, size, func);
                } else {
                    manager
                        ->template ForEachModifiedRange<Type::CPU, StateOp::Clear, StateOp::None>(
                            offset, size, func);
                }
            });
    }

    /// Call 'func' for each GPU modified range and unmark those pages as GPU modified
    template <bool clear>
    void ForEachDownloadRange(VAddr cpu_addr, u64 size, auto&& func) {
        constexpr auto gpu_op = clear ? StateOp::Clear : StateOp::None;
        IteratePages(cpu_addr, size, [&func](RegionManager* manager, u64 offset, u64 size) {
            manager->template ForEachModifiedRange<Type::GPU, StateOp::None, gpu_op>(offset, size,
                                                                                     func);
        });
    }

private:
    template <bool create_region_on_fail = false, typename Func>
    bool IteratePages(VAddr cpu_address, u64 size, Func&& func) {
        using FuncReturn = typename std::invoke_result<Func, RegionManager*, u64, size_t>::type;
        static constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
        u64 remaining_size = size;
        u64 page_index = cpu_address >> HIGHER_PAGE_BITS;
        u64 page_offset = cpu_address & HIGHER_PAGE_MASK;
        while (remaining_size > 0) {
            const u64 copy_amount = std::min(HIGHER_PAGE_SIZE - page_offset, remaining_size);
            // sotcport: published by CreateRegion from another thread (see there).
            auto* region = std::atomic_ref{top_tier[page_index]}.load(std::memory_order_acquire);
            if (region) {
                if constexpr (BOOL_BREAK) {
                    if (func(region, page_offset, copy_amount)) {
                        return true;
                    }
                } else {
                    func(region, page_offset, copy_amount);
                }
            } else if constexpr (create_region_on_fail) {
                region = CreateRegion(page_index);
                if constexpr (BOOL_BREAK) {
                    if (func(region, page_offset, copy_amount)) {
                        return true;
                    }
                } else {
                    func(region, page_offset, copy_amount);
                }
            }
            page_index++;
            page_offset = 0;
            remaining_size -= copy_amount;
        }
        return false;
    }

    RegionManager* CreateRegion(u64 page_index) {
        // sotcport: both stages of the two-stage draw pipeline obtain buffers (stage A for DMA
        // and copies, stage B for draws), so both can come to a 16 MiB page nobody used before.
        // Unlocked, two threads could take the same manager off the free list for two different
        // pages: one page's state then stood for the other's, the page watchers went out of step
        // and an assertion stopped the game ("Not enough watchers", loading into the game on a
        // GTX 1650, 2026-10-19). The manager is published only once it is ready.
        std::scoped_lock lock{create_mutex};
        auto* existing = std::atomic_ref{top_tier[page_index]}.load(std::memory_order_acquire);
        if (existing) {
            return existing; // another thread created it meanwhile
        }
        const VAddr base_cpu_addr = page_index << HIGHER_PAGE_BITS;
        if (free_managers.empty()) {
            manager_pool.emplace_back();
            auto& last_pool = manager_pool.back();
            for (size_t i = 0; i < MANAGER_POOL_SIZE; i++) {
                std::construct_at(&last_pool[i], tracker, 0);
                free_managers.push_back(&last_pool[i]);
            }
        }
        auto* new_manager = free_managers.back();
        new_manager->SetCpuAddress(base_cpu_addr);
        free_managers.pop_back();
        NoteCpuDirty(base_cpu_addr, HIGHER_PAGE_SIZE); // starts with every page CPU-modified
        std::atomic_ref{top_tier[page_index]}.store(new_manager, std::memory_order_release);
        return new_manager;
    }

    PageManager* tracker;
    const u32 readbacks_mode;
    std::deque<std::array<RegionManager, MANAGER_POOL_SIZE>> manager_pool;
    std::vector<RegionManager*> free_managers;
    std::mutex create_mutex; // sotcport: see CreateRegion
    std::array<RegionManager*, NUM_HIGH_PAGES> top_tier{};
    std::atomic<u64> cpu_marks{1}; ///< sotcport: see CpuMarks
    std::array<std::atomic<u64>, NUM_HIGH_PAGES / 64> cpu_dirty{}; ///< sotcport: NoteCpuDirty
};

} // namespace VideoCore
