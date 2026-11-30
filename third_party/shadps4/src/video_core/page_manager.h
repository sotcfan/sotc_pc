// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include "common/alignment.h"
#include "common/types.h"
#include "video_core/buffer_cache/region_definitions.h"

namespace Vulkan {
class Rasterizer;
}

namespace VideoCore {

struct UffdImpl;
struct SignalImpl;

enum class PageOp : s8 {
    None = 0,
    Track = 1,
    Untrack = -1,
};

class PageManager {
    static constexpr size_t PM_PAGE_BITS = 12;
    static constexpr size_t PM_PAGE_SIZE = 1ULL << PM_PAGE_BITS;

public:
    explicit PageManager(Vulkan::Rasterizer* rasterizer);
    ~PageManager();

    /// Register a range of mapped gpu memory.
    void OnGpuMap(VAddr address, size_t size);

    /// Unregister a range of gpu memory that was unmapped.
    void OnGpuUnmap(VAddr address, size_t size);

    /// Updates watches in the pages touching the specified region.
    void UpdatePageWatchers(VAddr addr, u64 size, PageOp write_op) const;

    /// Updates watches in the pages touching the inclusive bounds using a mask.
    void UpdatePageWatchersForRegion(VAddr base_addr, const Bounds& bounds,
                                     const RegionBits& write_mask, const RegionBits& read_mask,
                                     PageOp write_op, PageOp read_op) const;

    /// sotcport (SOTC_ASYNC_WRITE_TRACKING, see SignalImpl in the .cpp): the game submitted
    /// command buffers; returns the epoch to wait for before reading their data (0: nothing to
    /// wait for, tracking by faults).
    u64 NoteSubmit();
    /// Waits until the CPU writes made before the submission of `epoch` are known (marked as
    /// CPU-modified, as a write fault would have done).
    void WaitTracked(u64 epoch);
    /// Whether CPU writes are tracked asynchronously (then known only after WaitTracked or
    /// SyncWrites).
    [[nodiscard]] bool AsyncTracking() const;
    /// Makes the CPU writes to [addr, +size) known now (marked as a fault would have done).
    void SyncWrites(VAddr addr, u64 size);
    /// sotcport (SOTC_VERIFY_BUFFERS): the 2 MiB granules the CPU has written to (found by
    /// write faults or scans), as addresses.
    void WrittenGranules(std::vector<VAddr>& out) const;
    /// sotcport (SOTC_VERIFY_BUFFERS): a page's watcher counts, hot state and host protection.
    std::string DescribePage(VAddr addr) const;
    /// sotcport: whether CPU writes to the page at `addr` are tracked now (reported).
    bool IsWriteTracked(VAddr addr) const;
    /// Statistics for the SOTC_PERF report.
    std::string AsyncTrackingReport(double seconds);

    /// Returns page aligned address.
    static constexpr VAddr GetPageAddr(VAddr addr) {
        return Common::AlignDown(addr, PM_PAGE_SIZE);
    }

    /// Returns address of the next page.
    static constexpr VAddr GetNextPageAddr(VAddr addr) {
        return Common::AlignUp(addr + 1, PM_PAGE_SIZE);
    }

private:
    friend struct UffdImpl;
    friend struct SignalImpl;
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace VideoCore
