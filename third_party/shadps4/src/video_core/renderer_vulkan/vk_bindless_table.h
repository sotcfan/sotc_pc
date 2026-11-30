// SPDX-FileCopyrightText: Copyright 2026 sotcport
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

// sotcport (M4, SOTC_BINDLESS_IMAGES=1): the global image table. Shaders take their read-only
// images from one large array of sampled image descriptors (descriptor set 1, binding 0;
// Shader::ImageResource::is_bindless) by an index the CPU writes per draw into the flatbuf,
// instead of a descriptor pushed per draw. Each image view gets one entry per image layout it is
// sampled in (the descriptor holds the layout), written once when first used and freed when the
// view is destroyed (after the GPU is done with it: TextureCache::DeleteImage defers that).
//
// Entry 0 is a null descriptor: an image the game left unbound reads as zero, as on the GCN.
// Entries FIRST_ROTATING..FIRST_FREE-1 are rewritten in turn for views the texture cache does
// not own (FSR's result in the game's final draw, one a frame).

#include <array>
#include <mutex>
#include <vector>

#include "common/types.h"
#include "video_core/renderer_vulkan/vk_common.h"

namespace Vulkan {

class Instance;

class BindlessTable {
public:
    explicit BindlessTable(const Instance& instance);
    ~BindlessTable();

    BindlessTable(const BindlessTable&) = delete;
    BindlessTable& operator=(const BindlessTable&) = delete;

    /// The table while it exists (SOTC_BINDLESS_IMAGES=1 and supported), else nullptr.
    static BindlessTable* Get();

    vk::DescriptorSetLayout Layout() const {
        return *layout;
    }
    vk::DescriptorSet Set() const {
        return set;
    }

    /// A new entry holding `view` in `image_layout`. Any thread (serialized here).
    u32 Allocate(vk::ImageView view, vk::ImageLayout image_layout);
    /// Frees an entry: nothing recorded after this may use it, and the GPU is done with what
    /// was (deferred destruction). Any thread.
    void Release(u32 index);
    /// An entry for a view the texture cache does not own, valid for the work recorded until
    /// ROTATING_ENTRIES more such calls (one a frame: frames in flight are fewer).
    u32 Rotating(vk::ImageView view, vk::ImageLayout image_layout);

private:
    void Write(u32 index, vk::ImageView view, vk::ImageLayout image_layout);

    static constexpr u32 FIRST_ROTATING = 1;
    static constexpr u32 ROTATING_ENTRIES = 8;
    static constexpr u32 FIRST_FREE = FIRST_ROTATING + ROTATING_ENTRIES;

    vk::Device device;
    vk::UniqueDescriptorSetLayout layout;
    vk::UniqueDescriptorPool pool;
    vk::DescriptorSet set;
    std::mutex mutex;
    std::vector<u32> free_entries;
    u32 next_entry = FIRST_FREE;
    u32 next_rotating = 0;
    u32 capacity{};
};

/// The entries an image view holds in the table, one per image layout (ImageView::bindless).
/// Moving hands them over; destroying frees them.
struct BindlessEntries {
    BindlessEntries() = default;
    BindlessEntries(const BindlessEntries&) = delete;
    BindlessEntries& operator=(const BindlessEntries&) = delete;
    BindlessEntries(BindlessEntries&& other) noexcept : entries{other.entries}, count{other.count} {
        other.count = 0;
    }
    BindlessEntries& operator=(BindlessEntries&& other) noexcept {
        if (this != &other) {
            ReleaseAll();
            entries = other.entries;
            count = other.count;
            other.count = 0;
        }
        return *this;
    }
    ~BindlessEntries() {
        ReleaseAll();
    }

    /// The entry of `view` in `image_layout`, made on first use.
    u32 Get(vk::ImageView view, vk::ImageLayout image_layout);
    /// sotcport (draw lanes): the entry for `image_layout` if it was made already, else ~0u.
    [[nodiscard]] u32 Peek(vk::ImageLayout image_layout) const {
        for (u32 i = 0; i < count && i < entries.size(); ++i) {
            if (entries[i].layout == image_layout) {
                return entries[i].index;
            }
        }
        return ~0u;
    }

private:
    void ReleaseAll();

    struct Entry {
        vk::ImageLayout layout;
        u32 index;
    };
    // A view is sampled in 1-2 layouts (shader read-only; general or feedback loop while also a
    // target); a fifth one replaces the oldest (its entry is leaked: never seen in practice).
    std::array<Entry, 4> entries{};
    u32 count = 0;
};

} // namespace Vulkan
