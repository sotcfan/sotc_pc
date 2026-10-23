// SPDX-FileCopyrightText: Copyright 2026 sotcport
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <atomic>

#include "common/assert.h"
#include "common/logging/log.h"
#include "shader_recompiler/resource.h"
#include "video_core/renderer_vulkan/vk_bindless_table.h"
#include "video_core/renderer_vulkan/vk_instance.h"

namespace Vulkan {

namespace {
std::atomic<BindlessTable*> g_table{nullptr};
} // namespace

BindlessTable::BindlessTable(const Instance& instance) : device{instance.GetDevice()} {
    // The shaders declare arrays of exactly this size (Shader::BINDLESS_IMAGE_TABLE_SIZE).
    capacity = Shader::BINDLESS_IMAGE_TABLE_SIZE;
    vk::PhysicalDeviceVulkan12Properties vk12_props{};
    vk::PhysicalDeviceProperties2 props{.pNext = &vk12_props};
    instance.GetPhysicalDevice().getProperties2(&props);
    ASSERT_MSG(vk12_props.maxPerStageDescriptorUpdateAfterBindSampledImages >= capacity &&
                   vk12_props.maxDescriptorSetUpdateAfterBindSampledImages >= capacity,
               "Global image table: {} entries, the device allows {}/{}", capacity,
               vk12_props.maxPerStageDescriptorUpdateAfterBindSampledImages,
               vk12_props.maxDescriptorSetUpdateAfterBindSampledImages);

    // Partially bound: only the entries a draw reads must be valid. Update after bind and
    // unused while pending: entries are written while command buffers using others are recorded
    // or executing.
    const vk::DescriptorBindingFlags binding_flags =
        vk::DescriptorBindingFlagBits::ePartiallyBound |
        vk::DescriptorBindingFlagBits::eUpdateAfterBind |
        vk::DescriptorBindingFlagBits::eUpdateUnusedWhilePending;
    const vk::DescriptorSetLayoutBindingFlagsCreateInfo flags_ci{
        .bindingCount = 1,
        .pBindingFlags = &binding_flags,
    };
    const vk::DescriptorSetLayoutBinding binding{
        .binding = 0,
        .descriptorType = vk::DescriptorType::eSampledImage,
        .descriptorCount = capacity,
        .stageFlags = vk::ShaderStageFlagBits::eAll,
    };
    const vk::DescriptorSetLayoutCreateInfo layout_ci{
        .pNext = &flags_ci,
        .flags = vk::DescriptorSetLayoutCreateFlagBits::eUpdateAfterBindPool,
        .bindingCount = 1,
        .pBindings = &binding,
    };
    auto [layout_result, new_layout] = device.createDescriptorSetLayoutUnique(layout_ci);
    ASSERT_MSG(layout_result == vk::Result::eSuccess, "Global image table layout: {}",
               vk::to_string(layout_result));
    layout = std::move(new_layout);

    const vk::DescriptorPoolSize pool_size{
        .type = vk::DescriptorType::eSampledImage,
        .descriptorCount = capacity,
    };
    const vk::DescriptorPoolCreateInfo pool_ci{
        .flags = vk::DescriptorPoolCreateFlagBits::eUpdateAfterBind,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &pool_size,
    };
    auto [pool_result, new_pool] = device.createDescriptorPoolUnique(pool_ci);
    ASSERT_MSG(pool_result == vk::Result::eSuccess, "Global image table pool: {}",
               vk::to_string(pool_result));
    pool = std::move(new_pool);

    const vk::DescriptorSetLayout set_layout = *layout;
    const vk::DescriptorSetAllocateInfo alloc_info{
        .descriptorPool = *pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &set_layout,
    };
    auto [set_result, sets] = device.allocateDescriptorSets(alloc_info);
    ASSERT_MSG(set_result == vk::Result::eSuccess, "Global image table set: {}",
               vk::to_string(set_result));
    set = sets[0];

    // Entry 0: the null image (robustness2's nullDescriptor, required by the GPU layer).
    Write(0, VK_NULL_HANDLE, vk::ImageLayout::eShaderReadOnlyOptimal);
    g_table.store(this, std::memory_order_release);
    LOG_INFO(Render_Vulkan, "Global image table: {} entries", capacity);
}

BindlessTable::~BindlessTable() {
    // Views destroyed after this (the texture cache's, at exit) have nothing left to free.
    g_table.store(nullptr, std::memory_order_release);
}

BindlessTable* BindlessTable::Get() {
    return g_table.load(std::memory_order_acquire);
}

void BindlessTable::Write(u32 index, vk::ImageView view, vk::ImageLayout image_layout) {
    const vk::DescriptorImageInfo image_info{
        .imageView = view,
        .imageLayout = image_layout,
    };
    const vk::WriteDescriptorSet write{
        .dstSet = set,
        .dstBinding = 0,
        .dstArrayElement = index,
        .descriptorCount = 1,
        .descriptorType = vk::DescriptorType::eSampledImage,
        .pImageInfo = &image_info,
    };
    device.updateDescriptorSets(write, {});
}

u32 BindlessTable::Allocate(vk::ImageView view, vk::ImageLayout image_layout) {
    std::scoped_lock lock{mutex};
    u32 index;
    if (!free_entries.empty()) {
        index = free_entries.back();
        free_entries.pop_back();
    } else {
        ASSERT_MSG(next_entry < capacity, "Global image table full ({} entries)", capacity);
        index = next_entry++;
    }
    Write(index, view, image_layout);
    return index;
}

void BindlessTable::Release(u32 index) {
    if (index < FIRST_FREE) {
        return;
    }
    std::scoped_lock lock{mutex};
    free_entries.push_back(index);
}

u32 BindlessTable::Rotating(vk::ImageView view, vk::ImageLayout image_layout) {
    std::scoped_lock lock{mutex};
    const u32 index = FIRST_ROTATING + next_rotating;
    next_rotating = (next_rotating + 1) % ROTATING_ENTRIES;
    Write(index, view, image_layout);
    return index;
}

u32 BindlessEntries::Get(vk::ImageView view, vk::ImageLayout image_layout) {
    for (u32 i = 0; i < count; ++i) {
        if (entries[i].layout == image_layout) {
            return entries[i].index;
        }
    }
    auto* table = BindlessTable::Get();
    if (!table) {
        return 0;
    }
    const u32 index = table->Allocate(view, image_layout);
    if (count < entries.size()) {
        entries[count++] = {image_layout, index};
    } else {
        // Leaked, not freed: work in flight may still use it.
        std::shift_right(entries.begin(), entries.end(), 1);
        entries[0] = {image_layout, index};
    }
    return index;
}

void BindlessEntries::ReleaseAll() {
    if (count == 0) {
        return;
    }
    if (auto* table = BindlessTable::Get()) {
        for (u32 i = 0; i < count; ++i) {
            table->Release(entries[i].index);
        }
    }
    count = 0;
}

} // namespace Vulkan
