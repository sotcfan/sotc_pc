// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <immintrin.h>
#include <thread>
#include <utility>
#include "common/adaptive_mutex.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/debug.h"
#include "common/div_ceil.h"
#include "common/error.h"
#include "common/multi_level_page_table.h"
#include "common/signal_context.h"
#include "common/thread.h"
#include "core/emulator_settings.h"
#include "core/memory.h"
#include "core/signals.h"
#include "video_core/page_manager.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "perf_temp.h" // sotcport TEMP
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#ifndef _WIN64
#include <sys/mman.h>
#include "common/adaptive_mutex.h"
#else
#include <windows.h>
#endif

#ifdef __linux__
#include <thread>
#include <fcntl.h>
#include <linux/fs.h> // sotcport: PAGEMAP_SCAN
#include <linux/userfaultfd.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#else
#include "common/spin_lock.h"
#endif

namespace VideoCore {
struct PageManager::Impl {
    struct PageState {
        u8 num_write_watchers;
        u8 num_read_watchers;

        Core::MemoryPermission WritePerm() const noexcept {
            return num_write_watchers == 0 ? Core::MemoryPermission::Write
                                           : Core::MemoryPermission::None;
        }

        Core::MemoryPermission ReadPerm() const noexcept {
            return num_read_watchers == 0 ? Core::MemoryPermission::Read
                                          : Core::MemoryPermission::None;
        }

        Core::MemoryPermission Perms() const noexcept {
            return ReadPerm() | WritePerm();
        }

        template <bool is_read>
        u8 GetPage() const {
            if constexpr (is_read) {
                return num_read_watchers;
            } else {
                return num_write_watchers;
            }
        }

        constexpr Core::MemoryPermission Update(PageOp write_op, bool update_write = true,
                                                PageOp read_op = PageOp::None,
                                                bool update_read = false) {
            if (update_read) {
                if (read_op == PageOp::Track) {
                    ASSERT_MSG(num_read_watchers == 0, "Too many watchers");
                } else if (read_op == PageOp::Untrack) {
                    ASSERT_MSG(num_read_watchers > 0, "Not enough watchers");
                }
                num_read_watchers += std::to_underlying(read_op);
            }
            if (update_write) {
                if (write_op == PageOp::Track) {
                    ASSERT_MSG(num_write_watchers < 255, "Too many watchers");
                } else if (write_op == PageOp::Untrack) {
                    ASSERT_MSG(num_write_watchers > 0, "Not enough watchers");
                }
                num_write_watchers += std::to_underlying(write_op);
            }
            return Perms();
        }
    };

    static constexpr size_t ADDRESS_BITS = 40;
    static constexpr size_t NUM_ADDRESS_PAGES = 1ULL << (40 - PM_PAGE_BITS);
    static constexpr size_t NUM_ADDRESS_LOCKS = NUM_ADDRESS_PAGES / NUM_REGION_PAGES;
    inline static Vulkan::Rasterizer* rasterizer;

    Impl() = default;
    virtual ~Impl() = default;

    // sotcport (SOTC_ASYNC_WRITE_TRACKING, see AsyncWriteTracker): 2 MiB granules whose write
    // watching is done by asynchronous userfaultfd write protection ("hot") instead of the host
    // protection. Null while that is off. Changed only with the granule's page locks held.
    static constexpr u32 GranuleBits = 21;
    static constexpr u64 PagesPerGranule = 1ull << (GranuleBits - PM_PAGE_BITS);
    static constexpr u64 NumGranules = 1ull << (ADDRESS_BITS - GranuleBits);
    std::unique_ptr<std::atomic<u64>[]> hot_granules;
    [[nodiscard]] bool IsHot(u64 page) const noexcept {
        const u64 granule = (page >> (GranuleBits - PM_PAGE_BITS)) & (NumGranules - 1);
        return hot_granules &&
               (hot_granules[granule / 64].load(std::memory_order_acquire) >> (granule % 64)) & 1;
    }
    /// The host protection a page gets: its watchers' (PageState::Perms), except in a hot
    /// granule, where writes are not caught by the host protection (only reads are).
    [[nodiscard]] Core::MemoryPermission Effective(u64 page, const PageState& state) const {
        if (IsHot(page)) {
            return state.num_read_watchers ? Core::MemoryPermission::None
                                           : Core::MemoryPermission::ReadWrite;
        }
        return state.Perms();
    }

    virtual void OnMap(VAddr address, size_t size) {
        EnsurePages(address, address + size);
        ReapplyProtection(address, size);
    }

    // sotcport: gives the pages of [address, +size) that something still watches the host
    // protection their state says they have. A new mapping (or the game's sceKernelMprotect)
    // replaces the host protection of its pages, and pages can be watched while nothing is
    // mapped there: an image spanning a streamed texture's unmapped mips is tracked whole. Such
    // pages came back writable with their state still saying "protected", so a later Track
    // changed no protection and the game's writes there went unnoticed: textures kept old
    // contents (colored blocks, 2026-10-14). The page locks are held until the protection is
    // applied, as in UpdatePageWatchers, so no other change can land in between.
    // SOTC_NO_REPROTECT=1 turns this off (A/B).
    void ReapplyProtection(VAddr address, size_t size) {
        static const bool disabled = std::getenv("SOTC_NO_REPROTECT") != nullptr;
        if (disabled || size == 0) {
            return;
        }
        const u64 page_start = address >> PM_PAGE_BITS;
        const u64 page_end = Common::DivCeil(address + size, PM_PAGE_SIZE);
        u64 range_begin = 0;
        u64 range_pages = 0;
        Core::MemoryPermission range_perms{};
        u64 reprotected = 0;
        const auto flush = [&] {
            if (range_pages > 0) {
                Protect(range_begin << PM_PAGE_BITS, range_pages << PM_PAGE_BITS, range_perms);
                reprotected += range_pages;
                range_pages = 0;
            }
        };
        for (u64 page = page_start; page != page_end; ++page) {
            PageState* state = cached_pages.find(page);
            if (!state) {
                flush();
                continue;
            }
            locks[page].lock();
            if (state->num_write_watchers == 0 && state->num_read_watchers == 0) {
                flush();
                continue;
            }
            const auto perms = Effective(page, *state);
            if (range_pages > 0 && perms != range_perms) {
                flush();
            }
            if (range_pages == 0) {
                range_begin = page;
                range_perms = perms;
            }
            ++range_pages;
        }
        flush();
        for (u64 page = page_start; page != page_end; ++page) {
            if (auto* lock = locks.find(page)) {
                lock->unlock();
            }
        }
        // TEMP: how often it finds watched pages (SOTC_PERF).
        if (reprotected && perf::Enabled()) {
            static std::atomic<u64> total{0};
            static std::atomic<u32> calls{0};
            total += reprotected;
            if (const u32 n = ++calls; n <= 10 || n % 100 == 0) {
                LOG_INFO(Render, "protection reapplied to {} watched pages of {:#x}-{:#x} "
                                 "({} calls, {} pages so far)",
                         reprotected, address, address + size, n, total.load());
            }
        }
    }

    virtual void OnUnmap(VAddr address, size_t size) {
        // No-op
    }

    virtual void Protect(VAddr address, size_t size, Core::MemoryPermission perms) = 0;

    void EnsurePages(VAddr begin, VAddr end) {
        end = std::min(end, VAddr{1} << ADDRESS_BITS) - 1;
        const size_t start_page = begin >> PM_PAGE_BITS;
        const size_t end_page = end >> PM_PAGE_BITS;
        cached_pages.reserve(start_page, end_page);
        locks.reserve(start_page, end_page);
    }

    void UpdatePageWatchers(VAddr addr, u64 size, PageOp write_op) {
        const u64 page_start = addr >> PM_PAGE_BITS;
        const u64 page_end = Common::DivCeil(addr + size, PM_PAGE_SIZE);

        Core::MemoryPermission perms{};
        u64 range_begin = page_start;
        u64 range_pages = 0;
        u64 potential_pages = 0;

        const auto release_pending = [&] {
            if (range_pages > 0) {
                Protect(range_begin << PM_PAGE_BITS, range_pages << PM_PAGE_BITS, perms);
                range_pages = 0;
                potential_pages = 0;
            }
        };

        // Iterate requested pages
        const u64 aligned_addr = page_start << PM_PAGE_BITS;
        const u64 aligned_end = page_end << PM_PAGE_BITS;
        if (!rasterizer->IsMapped(aligned_addr, aligned_end - aligned_addr)) {
            LOG_WARNING(Render,
                        "Tracking memory region {:#x} - {:#x} which is not fully GPU mapped.",
                        aligned_addr, aligned_end);
            EnsurePages(aligned_addr, aligned_end);
        }

        for (u64 page = page_start; page != page_end; ++page) {
            PageState* state = cached_pages.find(page);
            if (!state) {
                continue;
            }

            locks[page].lock();

            const auto old_perms = Effective(page, *state);
            if (page == page_start) {
                perms = old_perms;
            }

            // Apply the change to the page state
            state->Update(write_op);
            const auto new_perms = Effective(page, *state);
            if (new_perms != perms) [[unlikely]] {
                // If the protection changed add pending (un)protect action
                release_pending();
                perms = new_perms;
            } else if (range_pages != 0) {
                ++potential_pages;
            }

            // If the page must be (un)protected
            if (new_perms != old_perms) {
                if (range_pages == 0) {
                    // Start a new potential range
                    range_begin = page;
                    potential_pages = 1;
                }
                // Extend current range up to potential range
                range_pages = potential_pages;
            }
        }

        // Add pending (un)protect action
        release_pending();

        for (u64 page = page_start; page != page_end; ++page) {
            if (auto* lock = locks.find(page)) {
                lock->unlock();
            }
        }
    }

    void UpdatePageWatchersForRegion(VAddr base_addr, const Bounds& bounds,
                                     const RegionBits& write_mask, const RegionBits& read_mask,
                                     PageOp write_op, PageOp read_op) {
        const u64 page_start = bounds.start_word * PAGES_PER_WORD + bounds.start_page;
        const u64 page_end = bounds.end_word * PAGES_PER_WORD + bounds.end_page + 1;
        // sotcport: only the stretches of pages whose watchers change (a mask bit set), each
        // with the pages around it up to MaxGap unchanged pages (so their protection can still
        // be applied in one call, as before). The bounds span from the first to the last changed
        // page of a 16 MiB region: after a DMA sync (BufferCache::SynchronizeDmaBuffers) the
        // pages the game wrote are spread over it, and every page in between was locked,
        // looked at and unlocked (~3% of the draw recording thread, 2026-10-19).
        constexpr u64 MaxGap = 16;
        const auto changes = [&](u64 word) {
            u64 bits = 0;
            if (write_op != PageOp::None) {
                bits |= write_mask[word];
            }
            if (read_op != PageOp::None) {
                bits |= read_mask[word];
            }
            return bits;
        };
        // The next page from `page` on whose watchers change, or page_end.
        const auto next_change = [&](u64 page) {
            while (page < page_end) {
                const u64 bits = changes(page / PAGES_PER_WORD) >> (page % PAGES_PER_WORD);
                if (bits != 0) {
                    return std::min(page + std::countr_zero(bits), page_end);
                }
                page = Common::AlignUp(page + 1, PAGES_PER_WORD);
            }
            return page_end;
        };
        // The end of the stretch starting at `page` (a changed page): past its last changed page
        // that is followed by more than MaxGap unchanged ones.
        const auto stretch_end = [&](u64 page) {
            u64 last = page;
            for (u64 next = next_change(page + 1); next < page_end && next - last <= MaxGap;
                 next = next_change(next + 1)) {
                last = next;
            }
            return last + 1;
        };
        for (u64 first = next_change(page_start); first < page_end;) {
            const u64 last = stretch_end(first);
            UpdatePageWatchersForStretch(base_addr, first, last, write_mask, read_mask, write_op,
                                         read_op);
            first = next_change(last);
        }
    }

    // The original UpdatePageWatchersForRegion, for the pages [page_start, page_end) of the
    // region at base_addr: their locks are held until their protection is applied.
    void UpdatePageWatchersForStretch(VAddr base_addr, u64 page_start, u64 page_end,
                                      const RegionBits& write_mask, const RegionBits& read_mask,
                                      PageOp write_op, PageOp read_op) {
        const u64 base_page = base_addr >> PM_PAGE_BITS;

        Core::MemoryPermission perms{};
        u64 range_begin = base_page + page_start;
        u64 range_pages = 0;
        u64 potential_pages = 0;

        const auto release_pending = [&] {
            if (range_pages > 0) {
                Protect(range_begin << PM_PAGE_BITS, range_pages << PM_PAGE_BITS, perms);
                range_pages = 0;
                potential_pages = 0;
            }
        };

        for (u64 page = page_start; page != page_end; ++page) {
            // Apply the change to the page state
            const bool update_write = write_op != PageOp::None && write_mask.GetPage(page);
            const bool update_read = read_op != PageOp::None && read_mask.GetPage(page);
            PageState* state = cached_pages.find(base_page + page);
            if (!state && (update_write || update_read)) {
                // sotcport: a page the buffer cache starts or stops watching that has no state
                // yet (nothing mapped near it when the states were made: the table is filled per
                // mapping). Skipping it left the region saying "watched" with no watcher counted;
                // once the game mapped memory there the state was made with none, and the next
                // stop asserted ("Not enough watchers", on a GTX 1650 loading into the game,
                // 2026-10-19). The state is made now, so the count stays in step.
                const VAddr page_addr = (base_page + page) << PM_PAGE_BITS;
                EnsurePages(page_addr, page_addr + PM_PAGE_SIZE);
                state = cached_pages.find(base_page + page);
                static std::atomic<u32> reported{0};
                if (reported.fetch_add(1, std::memory_order_relaxed) < 8) {
                    LOG_WARNING(Render, "page {:#x}: watchers changed before it had a state",
                                page_addr);
                }
            }
            if (!state) {
                continue;
            }

            locks[base_page + page].lock();

            const auto old_perms = Effective(base_page + page, *state);
            if (page == page_start) {
                perms = old_perms;
            }

            state->Update(write_op, update_write, read_op, update_read);
            const auto new_perms = Effective(base_page + page, *state);

            if (new_perms != perms) [[unlikely]] {
                // If the protection changed add pending (un)protect action
                release_pending();
                perms = new_perms;
            } else if (range_pages != 0) {
                // If the protection did not change, extend the potential range
                ++potential_pages;
            }

            // If the page must be (un)protected
            if (new_perms != old_perms) {
                if (range_pages == 0) {
                    // Start a new potential range
                    range_begin = base_page + page;
                    potential_pages = 1;
                }
                // Extend current rango up to potential range
                range_pages = potential_pages;
            }
        }

        // Add pending (un)protect action
        release_pending();

        for (u64 page = page_start; page != page_end; ++page) {
            if (auto* lock = locks.find(base_page + page)) {
                lock->unlock();
            }
        }
    }

    struct PageTraits {
        using Entry = PageState;
        static constexpr size_t ADDRESS_SPACE_BITS = ADDRESS_BITS;
        static constexpr size_t L1_BITS = 16;
        static constexpr size_t PAGE_BITS = PM_PAGE_BITS;
        static constexpr bool NULL_CHECK = false;
    };
    Common::MultiLevelPageTable<PageTraits> cached_pages;
    // sotcport: one byte per page, taken and released inline. The page locks are taken for
    // every page of every range whose watchers change (UpdatePageWatchersForRegion: the draw
    // recording thread re-protects the pages it uploads, often hundreds at a time), and a
    // pthread adaptive mutex there meant two calls into libc per page and 40 bytes of lock per
    // 4 KiB page (~4% of the draw recording thread, 2026-10-19). Held only for the state update
    // and the mprotect that follows it, so waiting by spinning is enough; a holder that lost its
    // CPU is waited for with yields.
    struct PageLock {
        std::atomic<u8> held; // zero-initialized with the table's pages

        void lock() noexcept {
            while (held.exchange(1, std::memory_order_acquire) != 0) {
                for (u32 spins = 0; held.load(std::memory_order_relaxed) != 0; ++spins) {
                    if (spins < 256) {
                        _mm_pause();
                    } else {
                        std::this_thread::yield();
                    }
                }
            }
        }
        void unlock() noexcept {
            held.store(0, std::memory_order_release);
        }
    };
    struct MutexTraits {
        using Entry = PageLock;
        static constexpr size_t ADDRESS_SPACE_BITS = ADDRESS_BITS;
        static constexpr size_t L1_BITS = 16;
        static constexpr size_t PAGE_BITS = PM_PAGE_BITS;
        static constexpr bool NULL_CHECK = false;
    };
    Common::MultiLevelPageTable<MutexTraits> locks;
};

#ifdef __linux__
struct UffdImpl : public PageManager::Impl {
private:
    std::jthread ufd_thread;
    int uffd;

public:
    UffdImpl(Vulkan::Rasterizer* rasterizer_) : Impl() {
        rasterizer = rasterizer_;
        uffd = syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY);
        if (uffd == -1) {
            LOG_ERROR(Common_Memory,
                      "userfaultfd syscall failed: {}, falling back to signal implementation",
                      Common::GetLastErrorMsg());
            throw std::runtime_error("userfaultfd");
        }

        // Request uffdio features from kernel.
        uffdio_api api;
        api.api = UFFD_API;
        api.features = UFFD_FEATURE_THREAD_ID;
        const int ret = ioctl(uffd, UFFDIO_API, &api);
        if (ret != 0) {
            LOG_ERROR(Common_Memory,
                      "uffdio_api call failed: {}, falling back to signal implementation",
                      Common::GetLastErrorMsg());
            throw std::runtime_error("uffdio_api");
        }

        // Create uffd handler thread
        ufd_thread = std::jthread([&](std::stop_token token) { UffdHandler(token); });
    }

    ~UffdImpl() = default;

    void OnMap(VAddr address, size_t size) override {
        PageManager::Impl::OnMap(address, size);
        uffdio_register reg;
        reg.range.start = address;
        reg.range.len = size;
        reg.mode = UFFDIO_REGISTER_MODE_WP;
        const int ret = ioctl(uffd, UFFDIO_REGISTER, &reg);
        ASSERT_MSG(ret != -1, "Uffdio register failed with error: {}", Common::GetLastErrorMsg());
    }

    void OnUnmap(VAddr address, size_t size) override {
        uffdio_range range;
        range.start = address;
        range.len = size;
        const int ret = ioctl(uffd, UFFDIO_UNREGISTER, &range);
        ASSERT_MSG(ret != -1, "Uffdio unregister failed with error: {}", Common::GetLastErrorMsg());
    }

    void Protect(VAddr address, size_t size, Core::MemoryPermission perms) override {
        bool allow_write = True(perms & Core::MemoryPermission::Write);
        uffdio_writeprotect wp;
        wp.range.start = address;
        wp.range.len = size;
        wp.mode = allow_write ? UFFDIO_WRITEPROTECT_MODE_DONTWAKE : UFFDIO_WRITEPROTECT_MODE_WP;
        const int ret = ioctl(uffd, UFFDIO_WRITEPROTECT, &wp);
        ASSERT_MSG(ret != -1, "Uffdio writeprotect failed with error: {}",
                   Common::GetLastErrorMsg());
    }

    void UffdHandler(std::stop_token token) {
        Common::SetCurrentThreadName("shadPS4:Uffd");

        auto regions = Core::Memory::Instance()->GetAddressSpace().GetUsableRegions();
        for (auto& region : regions) {
            OnMap(region.lower(), region.upper());
        }
        LOG_INFO(Common_Memory, "registered reserved memory with userfaultfd");

        while (!token.stop_requested()) {
            pollfd pollfd;
            pollfd.fd = uffd;
            pollfd.events = POLLIN;

            // Block until the descriptor is ready for data reads.
            const int pollres = poll(&pollfd, 1, -1);
            switch (pollres) {
            case -1:
                perror("Poll userfaultfd");
                continue;
                break;
            case 0:
                continue;
            case 1:
                break;
            default:
                UNREACHABLE_MSG("Unexpected number of descriptors {} out of poll", pollres);
            }

            // We don't want an error condition to have occured.
            ASSERT_MSG(!(pollfd.revents & POLLERR), "POLLERR on userfaultfd");

            // We waited until there is data to read, we don't care about anything else.
            if (!(pollfd.revents & POLLIN)) {
                continue;
            }

            // Read message from kernel.
            uffd_msg msg;
            const int readret = read(uffd, &msg, sizeof(msg));
            if (readret == -1) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    continue;
                }
                LOG_ERROR(Common_Memory, "Unexpected result of uffd read: {}",
                          Common::GetLastErrorMsg());
                break;
            }
            ASSERT_MSG(readret == sizeof(msg), "Unexpected short read, exiting");
            ASSERT(msg.arg.pagefault.flags & UFFD_PAGEFAULT_FLAG_WP);

            // Notify rasterizer about the fault.
            const VAddr addr = msg.arg.pagefault.address;
            const auto ptid = msg.arg.pagefault.feat.ptid;
            rasterizer->InvalidateMemory(addr, 1,
                                         ptid == rasterizer->GetGpuCommandProcessorThreadId());

            // Some calls to InvalidateMemory never reach the UFFDIO_WRITEPROTECT ioctl in
            // ::Protect, therefore we use MODE_DONTWAKE and wake the thread with UFFDIO_WAKE here
            uffdio_range wake;
            wake.start = msg.arg.pagefault.address;
            wake.len = PageManager::PM_PAGE_SIZE;
            const int ret = ioctl(uffd, UFFDIO_WAKE, &wake);
            ASSERT_MSG(ret != -1, "Waking thread {} failed with: {}", ptid,
                       Common::GetLastErrorMsg());
        }
    }
};
#endif // __linux__

// sotcport (SOTC_VERIFY_BUFFERS): granules ever written, never cleared.
static std::array<std::atomic<u64>, (1ull << (40 - 21)) / 64> g_ever_written{};
static const bool g_verify_buffers = std::getenv("SOTC_VERIFY_BUFFERS") != nullptr;
static void NoteEverWritten(VAddr addr) {
    if (g_verify_buffers) {
        const u64 granule = (addr >> 21) & ((1ull << 19) - 1);
        g_ever_written[granule / 64].fetch_or(u64{1} << (granule % 64), std::memory_order_relaxed);
    }
}

struct SignalImpl : public PageManager::Impl {
    SignalImpl(Vulkan::Rasterizer* rasterizer_) : Impl() {
        rasterizer = rasterizer_;
        instance = this;
#ifdef __linux__
        StartAsyncTracking();
#endif

        // Should be called first.
        constexpr auto priority = std::numeric_limits<u32>::min();
        Core::Signals::Instance()->RegisterAccessViolationHandler(GuestFaultSignalHandler,
                                                                  priority);
    }

    void Protect(VAddr address, size_t size, Core::MemoryPermission perms) override {
        RENDERER_TRACE;
        auto* memory = Core::Memory::Instance();
        auto& impl = memory->GetAddressSpace();
        ASSERT_MSG(perms != Core::MemoryPermission::Write,
                   "Attempted to protect region as write-only which is not a valid permission");
        impl.Protect(address, size, perms);
    }

    // sotcport TEMP (SOTC_PERF): the code address behind a fault, for attributing readbacks
    // (only the faulting instruction: following frame pointers here could fault on the game's
    // small fiber stacks).
    static u64 GameFaultSite(void* context) {
        return reinterpret_cast<u64>(Common::GetRip(context));
    }

    ~SignalImpl() override {
#ifdef __linux__
        if (tracker_thread.joinable()) {
            tracker_thread.request_stop();
            submit_epoch.fetch_add(1, std::memory_order_release);
            submit_epoch.notify_all();
            tracker_thread.join();
        }
        if (uffd >= 0) {
            close(uffd);
        }
        if (pagemap >= 0) {
            close(pagemap);
        }
#endif
    }

    inline static SignalImpl* instance = nullptr;
    static constexpr size_t PM_PAGE_BITS = PageManager::PM_PAGE_BITS;
    static constexpr size_t PM_PAGE_SIZE = PageManager::PM_PAGE_SIZE;

#ifdef __linux__
    // ---- sotcport: asynchronous write tracking (SOTC_ASYNC_WRITE_TRACKING=1) ----------------
    //
    // Write watching by host protection costs a fault per page written, handled on the writing
    // thread: a signal, the handler's bookkeeping and an mprotect with its TLB shootdowns. In
    // the forest that was ~176,000 faults a second, ~9 ms of CPU a frame spread over the game's
    // job threads (2026-11-29), and re-protecting the pages the batch sync uploads was much of
    // that sync's ~33 us on the draw recording thread.
    //
    // Most of it is the same small set of memory written frame after frame: ~80 granules of
    // 2 MiB in 5 s, out of 2,236 holding watched pages (1.6 GB). So:
    //  - A granule starts "cold": its watched pages are write-protected by the host protection,
    //    as before. The first write fault in it makes it "hot" (Promote).
    //  - In a hot granule the watched pages stay writable; the whole granule is write-protected
    //    by userfaultfd in asynchronous mode (UFFD_FEATURE_WP_ASYNC): a write just clears the
    //    page's protection bit in the kernel (~0.3 us, no signal, no thread stopped).
    //  - Every submission of the game bumps submit_epoch; a thread of ours (sotc:WriteTrack)
    //    then asks the kernel which pages of the hot granules were written (PAGEMAP_SCAN, which
    //    also protects them again) and does for the watched ones what a fault would have done
    //    (Rasterizer::InvalidateMemory). The command processor waits for the scan that followed
    //    a command buffer's submission before the buffer's data is synchronized (WaitTracked,
    //    Rasterizer::BeginCommandBuffer): the game writes a command buffer's data before
    //    submitting it, so every such write is known by then, as it was with faults.
    //  - A hot granule with no writes for a while goes back to cold (Demote), so scans stay
    //    small.
    // Reads of GPU-written memory are still caught by the host protection (signals).
    // The game's memory is mapped twice (the game's view and our mirror, gpu_memory.h): only
    // the game's view is registered, so our own writes through the mirror do not count.

    int uffd = -1;
    int pagemap = -1;
    bool async = false;
    std::jthread tracker_thread;
    std::atomic<u64> submit_epoch{0};
    std::atomic<u64> tracked_epoch{0};
    std::mutex tracker_mutex; ///< promotions and demotions (not the page locks: see Promote)
    std::unique_ptr<u32[]> last_written; ///< per granule: the scan that last found a write
    u32 scan_number = 1;
    std::vector<page_region> regions;
    std::vector<std::pair<VAddr, VAddr>> pieces; ///< scratch: mapped pieces of a granule run
    std::vector<std::pair<VAddr, VAddr>> found;  ///< scratch: written regions of a scan
    // Statistics (SOTC_PERF).
    std::atomic<u64> stat_promotions{0}, stat_demotions{0}, stat_scans{0}, stat_scan_ns{0},
        stat_written_pages{0}, stat_invalidated_runs{0}, stat_skipped_gpu{0}, stat_ioctl_ns{0},
        stat_invalidate_ns{0}, stat_ioctls{0}, stat_sync_scans{0}, stat_sync_found{0};

    void StartAsyncTracking() {
        const char* env = std::getenv("SOTC_ASYNC_WRITE_TRACKING");
        if (!env || env[0] != '1') {
            return;
        }
        if (!VideoCore::BufferCache::BatchSync()) {
            LOG_WARNING(Render, "SOTC_ASYNC_WRITE_TRACKING needs SOTC_BATCH_SYNC=1: off");
            return;
        }
        uffd = static_cast<int>(syscall(SYS_userfaultfd, O_CLOEXEC | O_NONBLOCK | UFFD_USER_MODE_ONLY));
        if (uffd < 0) {
            LOG_WARNING(Render, "asynchronous write tracking: userfaultfd failed ({}): off",
                        Common::GetLastErrorMsg());
            return;
        }
        uffdio_api api{};
        api.api = UFFD_API;
        api.features = UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_HUGETLBFS_SHMEM |
                       UFFD_FEATURE_WP_UNPOPULATED;
        pagemap = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
        if (ioctl(uffd, UFFDIO_API, &api) != 0 || pagemap < 0) {
            LOG_WARNING(Render, "asynchronous write tracking: not supported by the kernel ({}): "
                                "off (needs Linux 6.7 or later)",
                        Common::GetLastErrorMsg());
            close(uffd);
            uffd = -1;
            return;
        }
        hot_granules = std::make_unique<std::atomic<u64>[]>(NumGranules / 64);
        last_written = std::make_unique<u32[]>(NumGranules);
        regions.resize(1024);
        async = true;
        tracker_thread = std::jthread([this](std::stop_token stop) { TrackerLoop(stop); });
        LOG_INFO(Render, "asynchronous write tracking on (userfaultfd, PAGEMAP_SCAN)");
    }

    void OnMap(VAddr address, size_t size) override {
        if (async) {
            // Registered for asynchronous write protection (again after the game's mprotect or
            // a new mapping: a new mapping is a new area the kernel knows nothing about), and
            // write-protected where its granules are hot.
            uffdio_register reg{};
            reg.range.start = address;
            reg.range.len = size;
            reg.mode = UFFDIO_REGISTER_MODE_WP;
            if (ioctl(uffd, UFFDIO_REGISTER, &reg) != 0) {
                static std::atomic<u32> reported{0};
                if (reported.fetch_add(1) < 8) {
                    LOG_WARNING(Render, "asynchronous write tracking: [{:#x}, {:#x}) not "
                                        "registered: {}",
                                address, address + size, Common::GetLastErrorMsg());
                }
            } else {
                const u64 first = address >> GranuleBits;
                const u64 last = (address + size - 1) >> GranuleBits;
                for (u64 granule = first; granule <= last; ++granule) {
                    if (IsHot(granule << (GranuleBits - PM_PAGE_BITS))) {
                        const VAddr lo = std::max<VAddr>(address, granule << GranuleBits);
                        const VAddr hi = std::min<VAddr>(address + size, (granule + 1) << GranuleBits);
                        WriteProtect(lo, hi - lo);
                    }
                }
            }
        }
        PageManager::Impl::OnMap(address, size);
    }

    bool WriteProtect(VAddr address, u64 size) {
        uffdio_writeprotect wp{};
        wp.range.start = address;
        wp.range.len = size;
        wp.mode = UFFDIO_WRITEPROTECT_MODE_WP;
        return ioctl(uffd, UFFDIO_WRITEPROTECT, &wp) == 0;
    }

    void SetHot(u64 granule, bool hot) {
        const u64 bit = u64{1} << (granule % 64);
        if (hot) {
            hot_granules[granule / 64].fetch_or(bit, std::memory_order_release);
        } else {
            hot_granules[granule / 64].fetch_and(~bit, std::memory_order_release);
        }
    }

    /// The pages of a granule locked (in address order, as everywhere), and unlocked.
    void LockGranule(u64 granule) {
        const u64 first = granule * PagesPerGranule;
        for (u64 page = first; page < first + PagesPerGranule; ++page) {
            if (auto* lock = locks.find(page)) {
                lock->lock();
            }
        }
    }
    void UnlockGranule(u64 granule) {
        const u64 first = granule * PagesPerGranule;
        for (u64 page = first; page < first + PagesPerGranule; ++page) {
            if (auto* lock = locks.find(page)) {
                lock->unlock();
            }
        }
    }

    /// Gives every page of the granule the host protection Effective says (page locks held).
    void ApplyEffective(u64 granule) {
        const u64 first = granule * PagesPerGranule;
        u64 run_begin = 0;
        u64 run_pages = 0;
        Core::MemoryPermission run_perms{};
        const auto flush = [&] {
            if (run_pages) {
                Protect(run_begin << PM_PAGE_BITS, run_pages << PM_PAGE_BITS, run_perms);
                run_pages = 0;
            }
        };
        for (u64 page = first; page < first + PagesPerGranule; ++page) {
            const PageState* state = cached_pages.find(page);
            // Only watched pages differ between the two ways (an unwatched page is writable in
            // both); the others are left as they are.
            if (!state || (state->num_write_watchers == 0 && state->num_read_watchers == 0)) {
                flush();
                continue;
            }
            const auto perms = Effective(page, *state);
            if (run_pages && (perms != run_perms || run_begin + run_pages != page)) {
                flush();
            }
            if (!run_pages) {
                run_begin = page;
                run_perms = perms;
            }
            ++run_pages;
        }
        flush();
    }

    /// The mapped pieces of [begin, end) (only those are registered).
    void MappedPieces(VAddr begin, VAddr end) {
        pieces.clear();
        rasterizer->ForEachMappedRangeInRange(begin, end - begin, [&](const auto& range) {
            pieces.emplace_back(std::max<VAddr>(range.lower(), begin),
                                std::min<VAddr>(range.upper(), end));
        });
    }

    /// From the write fault handler: the granule of a page just written becomes hot.
    void Promote(VAddr address) {
        const u64 granule = (address >> GranuleBits) & (NumGranules - 1);
        if (IsHot(granule * PagesPerGranule)) {
            return;
        }
        std::scoped_lock guard{tracker_mutex};
        if (IsHot(granule * PagesPerGranule)) {
            return;
        }
        const VAddr base = granule << GranuleBits;
        LockGranule(granule);
        // Write-protected first, while the watched pages are still read-only: a write between
        // this and the host protection change below faults as before; one after it is caught
        // by the next scan.
        MappedPieces(base, base + (VAddr{1} << GranuleBits));
        bool protected_all = !pieces.empty();
        for (const auto& [lo, hi] : pieces) {
            protected_all &= WriteProtect(lo, hi - lo);
        }
        if (protected_all) {
            SetHot(granule, true);
            last_written[granule] = scan_number;
            ApplyEffective(granule);
            stat_promotions.fetch_add(1, std::memory_order_relaxed);
        }
        UnlockGranule(granule);
    }

    /// Scans [begin, end) for pages written since the last scan, protecting them again; adds
    /// the written regions to `found`.
    void ScanRange(VAddr begin, VAddr end) {
        while (begin < end) {
            pm_scan_arg arg{};
            arg.size = sizeof(arg);
            arg.flags = PM_SCAN_WP_MATCHING;
            arg.start = begin;
            arg.end = end;
            arg.vec = reinterpret_cast<u64>(regions.data());
            arg.vec_len = regions.size();
            arg.category_mask = PAGE_IS_WRITTEN;
            arg.return_mask = PAGE_IS_WRITTEN;
            const auto t0 = std::chrono::steady_clock::now();
            const long count = ioctl(pagemap, PAGEMAP_SCAN, &arg);
            stat_ioctl_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - t0).count(),
                                    std::memory_order_relaxed);
            stat_ioctls.fetch_add(1, std::memory_order_relaxed);
            if (count < 0) {
                static std::atomic<u32> reported{0};
                if (reported.fetch_add(1) < 8) {
                    LOG_ERROR(Render, "PAGEMAP_SCAN of [{:#x}, {:#x}) failed: {}", begin, end,
                              Common::GetLastErrorMsg());
                }
                return;
            }
            for (long i = 0; i < count; ++i) {
                found.emplace_back(regions[i].start, regions[i].end);
            }
            if (arg.walk_end <= begin || arg.walk_end >= end) {
                return;
            }
            begin = arg.walk_end;
        }
    }

    /// What a write fault would have done, for the watched pages of the written regions.
    void Invalidate(std::span<const std::pair<VAddr, VAddr>> written) {
        for (const auto& [begin, end] : written) {
            stat_written_pages.fetch_add((end - begin) >> PM_PAGE_BITS, std::memory_order_relaxed);
            NoteEverWritten(begin);
            for (u64 granule = begin >> GranuleBits; granule <= (end - 1) >> GranuleBits;
                 ++granule) {
                last_written[granule & (NumGranules - 1)] = scan_number;
            }
            VAddr run = 0;
            VAddr run_end = 0;
            const auto flush = [&] {
                if (run_end > run) {
                    const auto t0 = std::chrono::steady_clock::now();
                    // As the fault handler passes it: on the GPU threads (SyncWrites from
                    // stage B) the caches are this thread's to use inline.
                    rasterizer->InvalidateMemory(run, run_end - run,
                                                 rasterizer->IsGpuSideThread());
                    stat_invalidate_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                     std::chrono::steady_clock::now() - t0).count(),
                                                 std::memory_order_relaxed);
                    stat_invalidated_runs.fetch_add(1, std::memory_order_relaxed);
                }
                run = run_end = 0;
            };
            for (VAddr page = begin >> PM_PAGE_BITS; page < end >> PM_PAGE_BITS; ++page) {
                const PageState* state = cached_pages.find(page);
                // Watched pages only. A page the GPU wrote is read-protected, so the CPU cannot
                // have written it since: it must have become GPU-written after the CPU's write
                // (a write after the submission that should have covered it); left alone rather
                // than downloading over it from here.
                if (state && state->num_write_watchers && state->num_read_watchers) {
                    stat_skipped_gpu.fetch_add(1, std::memory_order_relaxed);
                }
                if (!state || !state->num_write_watchers || state->num_read_watchers) {
                    flush();
                    continue;
                }
                const VAddr address = page << PM_PAGE_BITS;
                if (run_end != address) {
                    flush();
                    run = address;
                }
                run_end = address + PM_PAGE_SIZE;
            }
            flush();
        }
    }

    void Demote(u64 granule) {
        std::unique_lock guard{tracker_mutex};
        const VAddr base = granule << GranuleBits;
        LockGranule(granule);
        SetHot(granule, false);
        // Watched pages read-only again, then whatever was written before that is collected.
        ApplyEffective(granule);
        found.clear();
        ScanRange(base, base + (VAddr{1} << GranuleBits));
        UnlockGranule(granule);
        guard.unlock();
        Invalidate(found);
        stat_demotions.fetch_add(1, std::memory_order_relaxed);
    }

    void TrackerLoop(std::stop_token stop) {
        Common::SetCurrentThreadName("sotc:WriteTrack");
        // SOTC_ASYNC_DEMOTE_SCANS: scans without a write after which a granule goes cold again.
        static const u32 demote_after = [] {
            const char* env = std::getenv("SOTC_ASYNC_DEMOTE_SCANS");
            return env ? static_cast<u32>(std::strtoul(env, nullptr, 10)) : 2000u;
        }();
        u64 seen = 0;
        std::vector<std::pair<VAddr, VAddr>> runs;
        while (!stop.stop_requested()) {
            submit_epoch.wait(seen, std::memory_order_acquire);
            if (stop.stop_requested()) {
                break;
            }
            seen = submit_epoch.load(std::memory_order_acquire);
            const auto start = std::chrono::steady_clock::now();
            ++scan_number;
            // The hot granules, in runs of consecutive ones.
            runs.clear();
            {
                std::scoped_lock guard{tracker_mutex};
                for (u64 word = 0; word < NumGranules / 64; ++word) {
                    u64 bits = hot_granules[word].load(std::memory_order_acquire);
                    while (bits) {
                        const u64 granule = word * 64 + std::countr_zero(bits);
                        bits &= bits - 1;
                        const VAddr lo = granule << GranuleBits;
                        if (!runs.empty() && runs.back().second == lo) {
                            runs.back().second = lo + (VAddr{1} << GranuleBits);
                        } else {
                            runs.emplace_back(lo, lo + (VAddr{1} << GranuleBits));
                        }
                    }
                }
                // One scan per run: the kernel skips what is not registered (holes, memory the
                // GPU does not map) when asked to protect without PM_SCAN_CHECK_WPASYNC.
                found.clear();
                for (const auto& [begin, end] : runs) {
                    ScanRange(begin, end);
                }
            }
            const auto written = found; // Demote reuses `found`
            Invalidate(written);
            // Granules quiet for a while go cold.
            for (const auto& [begin, end] : runs) {
                for (u64 granule = begin >> GranuleBits; granule < end >> GranuleBits; ++granule) {
                    if (scan_number - last_written[granule] > demote_after) {
                        Demote(granule);
                    }
                }
            }
            tracked_epoch.store(seen, std::memory_order_release);
            tracked_epoch.notify_all();
            stat_scans.fetch_add(1, std::memory_order_relaxed);
            stat_scan_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - start)
                                       .count(),
                                   std::memory_order_relaxed);
        }
    }

    /// A scan of one range, now, on the calling thread (see BufferCache::ObtainBuffer).
    void SyncWrites(VAddr address, u64 size) {
        // Only hot granules can hold writes not known yet: in a cold one a write to a watched
        // page faults and is marked at once.
        bool any_hot = false;
        for (VAddr granule = address >> GranuleBits; granule <= (address + size - 1) >> GranuleBits;
             ++granule) {
            any_hot |= IsHot(granule * PagesPerGranule);
        }
        if (!any_hot) {
            return;
        }
        thread_local std::vector<std::pair<VAddr, VAddr>> written;
        thread_local std::vector<page_region> buffer(64);
        const VAddr begin = address & ~(PM_PAGE_SIZE - 1);
        const VAddr end = (address + size + PM_PAGE_SIZE - 1) & ~(PM_PAGE_SIZE - 1);
        written.clear();
        for (VAddr at = begin; at < end;) {
            pm_scan_arg arg{};
            arg.size = sizeof(arg);
            arg.flags = PM_SCAN_WP_MATCHING;
            arg.start = at;
            arg.end = end;
            arg.vec = reinterpret_cast<u64>(buffer.data());
            arg.vec_len = buffer.size();
            arg.category_mask = PAGE_IS_WRITTEN;
            arg.return_mask = PAGE_IS_WRITTEN;
            const long count = ioctl(pagemap, PAGEMAP_SCAN, &arg);
            if (count < 0) {
                break;
            }
            for (long i = 0; i < count; ++i) {
                written.emplace_back(buffer[i].start, buffer[i].end);
            }
            if (arg.walk_end <= at || arg.walk_end >= end) {
                break;
            }
            at = arg.walk_end;
        }
        stat_sync_scans.fetch_add(1, std::memory_order_relaxed);
        if (!written.empty()) {
            stat_sync_found.fetch_add(1, std::memory_order_relaxed);
            Invalidate(written);
        }
    }

    u64 NoteSubmit() {
        if (!async) {
            return 0;
        }
        const u64 epoch = submit_epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
        submit_epoch.notify_one();
        return epoch;
    }

    void WaitTracked(u64 epoch) {
        if (!async || epoch == 0) {
            return;
        }
        for (u64 done = tracked_epoch.load(std::memory_order_acquire); done < epoch;
             done = tracked_epoch.load(std::memory_order_acquire)) {
            tracked_epoch.wait(done, std::memory_order_acquire);
        }
    }

    std::string AsyncReport(double seconds) {
        if (!async) {
            return "off";
        }
        u64 hot = 0;
        for (u64 word = 0; word < NumGranules / 64; ++word) {
            hot += std::popcount(hot_granules[word].load(std::memory_order_relaxed));
        }
        const u64 scans = stat_scans.exchange(0);
        const u64 scan_ns = stat_scan_ns.exchange(0);
        return fmt::format("{} hot granules, {:.0f} promotions/s, {:.0f} demotions/s, {:.0f} "
                           "scans/s ({:.1f} us each, {:.1f} ms/s), {:.0f} written pages/s, {:.0f} "
                           "invalidations/s, {:.0f} GPU-written pages skipped/s; ioctls {:.0f}/s "
                           "{:.1f} ms/s, invalidations {:.1f} ms/s; range scans {:.0f}/s, {:.0f}/s "
                           "found writes",
                           hot, stat_promotions.exchange(0) / seconds,
                           stat_demotions.exchange(0) / seconds, scans / seconds,
                           scans ? scan_ns / 1e3 / scans : 0.0, scan_ns / 1e6 / seconds,
                           stat_written_pages.exchange(0) / seconds,
                           stat_invalidated_runs.exchange(0) / seconds,
                           stat_skipped_gpu.exchange(0) / seconds,
                           stat_ioctls.exchange(0) / seconds, stat_ioctl_ns.exchange(0) / 1e6 / seconds,
                           stat_invalidate_ns.exchange(0) / 1e6 / seconds,
                           stat_sync_scans.exchange(0) / seconds,
                           stat_sync_found.exchange(0) / seconds);
    }
#endif // __linux__

    static bool GuestFaultSignalHandler(void* context, void* fault_address) {
        const auto addr = reinterpret_cast<VAddr>(fault_address);
        if (perf::Enabled()) {
            perf::SetFaultSite(GameFaultSite(context)); // sotcport TEMP
        }
        const auto size = std::min<u64>(8, PageManager::GetNextPageAddr(addr) - addr);
        // sotcport: with the two-stage draw pipeline the draw recording thread owns the caches
        // too: its faults are handled inline like the GPU command thread's (which first waits
        // for that thread to run dry, in InvalidateMemory/ReadMemory).
        const auto is_gpu_thread = rasterizer->IsGpuSideThread();
        if (Common::IsWriteError(context)) {
            NoteEverWritten(addr); // sotcport: SOTC_VERIFY_BUFFERS
            if (!rasterizer->InvalidateMemory(addr, size, is_gpu_thread)) {
                return false;
            }
            rasterizer->ExtendWriteFault(addr); // sotcport
#ifdef __linux__
            if (instance->async) {
                instance->Promote(addr); // sotcport: SOTC_ASYNC_WRITE_TRACKING
            }
#endif
            return true;
        } else {
            return rasterizer->ReadMemory(addr, size, is_gpu_thread);
        }
        return false;
    }
};

PageManager::PageManager(Vulkan::Rasterizer* rasterizer_) {
#ifdef __linux__
    if (EmulatorSettings.IsUserfaultfdTracking()) {
        try {
            impl = std::make_unique<UffdImpl>(rasterizer_);
            LOG_INFO(Config, "Memory tracking method: userfaultfd");
            return;
        } catch (const std::runtime_error& e) {
            // if uffd is unsupported, falls back to SignalImpl
        }
    }
    LOG_INFO(Config, "Memory tracking method: signals");
#endif
    impl = std::make_unique<SignalImpl>(rasterizer_);
}

PageManager::~PageManager() = default;

u64 PageManager::NoteSubmit() {
#ifdef __linux__
    if (SignalImpl::instance) {
        return SignalImpl::instance->NoteSubmit();
    }
#endif
    return 0;
}

void PageManager::WaitTracked(u64 epoch) {
#ifdef __linux__
    if (SignalImpl::instance) {
        SignalImpl::instance->WaitTracked(epoch);
    }
#endif
}

bool PageManager::IsWriteTracked(VAddr addr) const {
    const auto* state = impl->cached_pages.find(addr >> PM_PAGE_BITS);
    return state && state->num_write_watchers > 0;
}

std::string PageManager::DescribePage(VAddr addr) const {
    const u64 page = addr >> PM_PAGE_BITS;
    std::string text;
    if (const auto* state = impl->cached_pages.find(page)) {
        text = fmt::format("watchers w{} r{}{}", state->num_write_watchers, state->num_read_watchers,
                           impl->IsHot(page) ? " hot" : "");
    } else {
        text = "no page state";
    }
    // The host protection, from /proc/self/maps (slow: diagnostics only).
    if (FILE* maps = std::fopen("/proc/self/maps", "r")) {
        char line[512];
        while (std::fgets(line, sizeof(line), maps)) {
            unsigned long lo, hi;
            char perms[8];
            if (std::sscanf(line, "%lx-%lx %7s", &lo, &hi, perms) == 3 && lo <= addr && addr < hi) {
                text += fmt::format(", host {} [{:#x}-{:#x})", perms, lo, hi);
                break;
            }
        }
        std::fclose(maps);
    }
    return text;
}

void PageManager::WrittenGranules(std::vector<VAddr>& out) const {
    out.clear();
    for (u64 word = 0; word < g_ever_written.size(); ++word) {
        u64 bits = g_ever_written[word].load(std::memory_order_relaxed);
        while (bits) {
            out.push_back((word * 64 + std::countr_zero(bits)) << 21);
            bits &= bits - 1;
        }
    }
}

bool PageManager::AsyncTracking() const {
#ifdef __linux__
    return SignalImpl::instance && SignalImpl::instance->async;
#else
    return false;
#endif
}

void PageManager::SyncWrites(VAddr addr, u64 size) {
#ifdef __linux__
    if (SignalImpl::instance && SignalImpl::instance->async) {
        SignalImpl::instance->SyncWrites(addr, size);
    }
#endif
}

std::string PageManager::AsyncTrackingReport(double seconds) {
#ifdef __linux__
    if (SignalImpl::instance) {
        return SignalImpl::instance->AsyncReport(seconds);
    }
#endif
    return "off";
}

void PageManager::OnGpuMap(VAddr address, size_t size) {
    impl->OnMap(address, size);
}

void PageManager::OnGpuUnmap(VAddr address, size_t size) {
    impl->OnUnmap(address, size);
}

void PageManager::UpdatePageWatchers(VAddr addr, u64 size, PageOp write_op) const {
    impl->UpdatePageWatchers(addr, size, write_op);
}

void PageManager::UpdatePageWatchersForRegion(VAddr base_addr, const Bounds& bounds,
                                              const RegionBits& write_mask,
                                              const RegionBits& read_mask, PageOp write_op,
                                              PageOp read_op) const {
    impl->UpdatePageWatchersForRegion(base_addr, bounds, write_mask, read_mask, write_op, read_op);
}

} // namespace VideoCore
