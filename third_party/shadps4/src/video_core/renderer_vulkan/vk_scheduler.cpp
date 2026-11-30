// SPDX-FileCopyrightText: Copyright 2025 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/assert.h"
#include "common/debug.h"
#include "common/thread.h"
#include "host_module.h" // sotcport
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <functional>
#include <unordered_map>
#include "video_core/renderer_vulkan/vk_instance.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_draw_pipe.h"
#include "perf_temp.h" // sotcport TEMP

namespace Vulkan {

std::mutex Scheduler::submit_mutex;

Scheduler::Scheduler(const Instance& instance, bool threaded_recording)
    : instance{instance}, work_semaphore{instance}, command_pool{instance, &work_semaphore},
      primary_pool{instance, &work_semaphore} {
#if TRACY_GPU_ENABLED
    profiler_scope = reinterpret_cast<tracy::VkCtxScope*>(std::malloc(sizeof(tracy::VkCtxScope)));
#endif
    // sotcport: threaded recording (SOTC_VK_RECORD_THREAD=0 records on the caller).
    const char* env = std::getenv("SOTC_VK_RECORD_THREAD");
    if (threaded_recording && !(env && env[0] == '0')) {
        record_chunk = AcquireChunk();
        recorder_thread = std::jthread(std::bind_front(&Scheduler::RecorderThread, this));
        recording_threaded = true;
        // SOTC_ASYNC_SUBMIT=1 (experiment, not validated yet): the recording thread ends,
        // submits and begins the command buffers itself (SubmitAsync). Without it, the thread
        // asking for a submission waits for the recording thread and submits.
        async_submit = std::getenv("SOTC_ASYNC_SUBMIT") != nullptr;
    }
    BeginSession();
    priority_pending_ops_thread =
        std::jthread(std::bind_front(&Scheduler::PriorityPendingOpsThread, this));
}

Scheduler::~Scheduler() {
#if TRACY_GPU_ENABLED
    std::free(profiler_scope);
#endif
}

void Scheduler::BeginRendering(const RenderState& new_state) {
    // sotcport (draw lanes): a lane's own render pass state.
    bool& rendering = lane_stream ? lane_stream->is_rendering : is_rendering;
    RenderState& current = lane_stream ? lane_stream->render_state : render_state;
    if (!lane_stream) {
        CheckOwner(); // TEMP (two-stage draw pipeline)
    }
    if (rendering && current == new_state) {
        return;
    }
    EndRendering();
    rendering = true;
    current = new_state;

    // sotcport: built and recorded from a copy of the state (threaded recording).
    Record([state = current](vk::CommandBuffer cmdbuf) {
        std::array<vk::RenderingAttachmentInfo, 8> color_attachments;
        for (u32 i = 0; i < state.num_color_attachments; ++i) {
            const auto& cb = state.color_attachments[i];
            color_attachments[i] = vk::RenderingAttachmentInfo{
                .imageView = cb.image_view,
                .imageLayout = cb.image_layout,
                .loadOp = cb.is_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
                .storeOp = vk::AttachmentStoreOp::eStore,
                .clearValue =
                    vk::ClearValue{.color = vk::ClearColorValue{.uint32 = cb.clear_value}},
            };
        }

        const auto& db = state.depth_stencil_attachment;
        const vk::RenderingAttachmentInfo depth_attachment = {
            .imageView = db.image_view,
            .imageLayout = db.image_layout,
            .loadOp = db.depth_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .clearValue = vk::ClearValue{.depthStencil = vk::ClearDepthStencilValue{
                                             .depth = std::bit_cast<float>(db.clear_value[0])}},
        };
        const vk::RenderingAttachmentInfo stencil_attachment = {
            .imageView = db.image_view,
            .imageLayout = db.image_layout,
            .loadOp =
                db.stencil_clear ? vk::AttachmentLoadOp::eClear : vk::AttachmentLoadOp::eLoad,
            .storeOp = vk::AttachmentStoreOp::eStore,
            .clearValue = vk::ClearValue{.depthStencil =
                                             vk::ClearDepthStencilValue{.stencil = db.clear_value[1]}},
        };

        const vk::RenderingInfo rendering_info = {
            .renderArea =
                {
                    .offset = {0, 0},
                    .extent = {state.width, state.height},
                },
            .layerCount = state.num_layers,
            .colorAttachmentCount = state.num_color_attachments,
            .pColorAttachments = color_attachments.data(),
            .pDepthAttachment = db.has_depth ? &depth_attachment : nullptr,
            .pStencilAttachment = db.has_stencil ? &stencil_attachment : nullptr,
        };
        cmdbuf.beginRendering(rendering_info);
    });
}

void Scheduler::EndRendering() {
    bool& rendering = lane_stream ? lane_stream->is_rendering : is_rendering; // sotcport
    if (!lane_stream) {
        CheckOwner(); // TEMP (two-stage draw pipeline)
    }
    if (!rendering) {
        return;
    }
    rendering = false;
    perf::Add(perf::RenderingEnd, 0); // sotcport TEMP
    Record([](vk::CommandBuffer cmdbuf) { cmdbuf.endRendering(); });
}

// --- sotcport: threaded recording (from bbport, the Bloodborne PC port) ------------------

void Scheduler::TraceDirectRecording(void* caller) {
    static const bool enabled = [] {
        const char* env = std::getenv("SOTC_RECORDER_TRACE");
        return env && env[0] == '1';
    }();
    if (!enabled) {
        return;
    }
    static std::mutex mutex;
    static std::unordered_map<void*, u64> callers;
    static u64 total = 0;
    std::scoped_lock lock{mutex};
    callers[caller]++;
    if (++total % 5000 != 0) {
        return;
    }
    std::vector<std::pair<u64, void*>> sorted;
    for (const auto& [address, count] : callers) {
        sorted.emplace_back(count, address);
    }
    std::ranges::sort(sorted, std::greater{});
    std::string text;
    for (size_t i = 0; i < sorted.size() && i < 8; i++) {
        const auto offset = reinterpret_cast<u64>(sorted[i].second) -
                            sotc_host::ModuleBaseOf(sorted[i].second);
        text += fmt::format(" | {:#x} x{}", offset, sorted[i].first);
    }
    LOG_INFO(Render_Vulkan, "direct recordings by caller (of {}):{}", total, text);
}

std::unique_ptr<RecordChunk> Scheduler::AcquireChunk() {
    std::scoped_lock lk{recorder_mutex};
    if (free_chunks.empty()) {
        return std::make_unique<RecordChunk>();
    }
    auto chunk = std::move(free_chunks.back());
    free_chunks.pop_back();
    return chunk;
}

void Scheduler::KickRecording(bool force) {
    if (lane_stream) { // sotcport (draw lanes): stage B hands the lane's commands on
        return;
    }
    CheckOwner(); // TEMP (two-stage draw pipeline)
    if (!recording_threaded) {
        return;
    }
    // Callers kick where nobody holds the raw command buffer: deferral resumes.
    direct_mode = false;
    // Batches of tens of KiB keep the handoff cheap next to the work it carries.
    if (!force && full_chunks.empty() && record_chunk->Size() < 32 * 1024) {
        return;
    }
    if (full_chunks.empty() && record_chunk->Empty()) {
        return;
    }
    bool wake;
    {
        std::scoped_lock lk{recorder_mutex};
        for (auto& chunk : full_chunks) {
            recorder_queue.push_back(std::move(chunk));
        }
        if (!record_chunk->Empty()) {
            recorder_queue.push_back(std::move(record_chunk));
        }
        wake = recorder_sleeping;
        queued_chunks.store(recorder_queue.size(), std::memory_order_release);
    }
    full_chunks.clear();
    // A busy recorder picks the new blocks up by itself: waking it is a system call.
    if (wake) {
        recorder_cv.notify_one();
    }
    if (!record_chunk) {
        record_chunk = AcquireChunk();
    }
}

void Scheduler::BeginLane(LaneStream& lane) {
    ASSERT(recording_threaded && !lane_stream);
    if (!lane.chunk) {
        lane.chunk = AcquireChunk();
    }
    lane.serial = 0;
    lane.render_state = render_state;
    lane.is_rendering = is_rendering;
    // The values stage B has (they only matter where this lane's first draw sets nothing: a
    // test it leaves off), all committed again by that first draw.
    lane.dynamic_state = dynamic_state;
    lane.dynamic_state.Invalidate();
    lane_stream = &lane;
}

void Scheduler::AppendLane(LaneStream& lane) {
    CheckOwner(); // TEMP (two-stage draw pipeline)
    ASSERT(!lane_stream && recording_threaded && !direct_mode);
    if (!record_chunk->Empty()) {
        full_chunks.push_back(std::move(record_chunk));
    }
    for (auto& chunk : lane.full) {
        full_chunks.push_back(std::move(chunk));
    }
    lane.full.clear();
    if (!lane.chunk->Empty()) {
        full_chunks.push_back(std::move(lane.chunk));
        lane.chunk = AcquireChunk();
    }
    if (!record_chunk) {
        record_chunk = AcquireChunk();
    }
    record_serial += lane.serial + 1;
    is_rendering = lane.is_rendering;
    render_state = lane.render_state;
    // What the GPU has once the lane's commands ran (each of its draws committed its changes).
    dynamic_state = lane.dynamic_state;
    dynamic_state.ClearDirty();
}

void Scheduler::DiscardLane(LaneStream& lane) {
    for (auto& chunk : lane.full) {
        chunk->Discard();
        std::scoped_lock lk{recorder_mutex};
        free_chunks.push_back(std::move(chunk));
    }
    lane.full.clear();
    if (lane.chunk) {
        lane.chunk->Discard();
    }
}

void Scheduler::SyncRecording() {
    if (!recording_threaded) {
        return;
    }
    KickRecording(true);
    std::unique_lock lk{recorder_mutex};
    recorder_idle_cv.wait(lk, [this] { return recorder_queue.empty() && !recorder_busy; });
}

void Scheduler::RecorderThread(std::stop_token stoken) {
    Common::SetCurrentThreadName("shadow:VkRecorder");
    while (true) {
        // Spin briefly before sleeping: the next block usually follows within microseconds, and
        // a sleeping recorder costs the GPU thread a wake-up system call.
        const auto spin_until = std::chrono::steady_clock::now() + std::chrono::microseconds(200);
        for (u32 spins = 1; queued_chunks.load(std::memory_order_acquire) == 0; ++spins) {
            __builtin_ia32_pause();
            if (!(spins & 255) &&
                (stoken.stop_requested() || std::chrono::steady_clock::now() >= spin_until)) {
                break;
            }
        }
        std::unique_ptr<RecordChunk> chunk;
        {
            std::unique_lock lk{recorder_mutex};
            recorder_sleeping = true;
            recorder_cv.wait(lk, stoken, [this] { return !recorder_queue.empty(); });
            recorder_sleeping = false;
            if (recorder_queue.empty()) {
                return; // stop requested
            }
            chunk = std::move(recorder_queue.front());
            recorder_queue.pop_front();
            queued_chunks.store(recorder_queue.size(), std::memory_order_release);
            recorder_busy = true;
        }
        // recording_cmdbuf only changes after SyncRecording(), which waits for this thread.
        chunk->Execute(recording_cmdbuf);
        {
            std::scoped_lock lk{recorder_mutex};
            free_chunks.push_back(std::move(chunk));
            recorder_busy = false;
            if (recorder_queue.empty()) {
                recorder_idle_cv.notify_all();
            }
        }
    }
}

vk::CommandBuffer Scheduler::UploadCommandBuffer() {
    CheckOwner(); // TEMP (two-stage draw pipeline)
    auto& upload_cmdbuf = sessions.back().upload;
    if (upload_cmdbuf) {
        return upload_cmdbuf;
    }
    const vk::CommandBufferBeginInfo begin_info = {
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
    };
    upload_cmdbuf = command_pool.Commit();
    Check(upload_cmdbuf.begin(begin_info));
    return upload_cmdbuf;
}

void Scheduler::Flush(SubmitInfo& info) {
    CheckOwner(); // TEMP (two-stage draw pipeline)
    // When flushing, we only send data to the driver; no waiting is necessary.
    SubmitExecution(info);
}

void Scheduler::Flush() {
    CheckOwner(); // TEMP (two-stage draw pipeline)
    SubmitInfo info{};
    Flush(info);
}

void Scheduler::Finish() {
    CheckOwner(); // TEMP (two-stage draw pipeline)
    // When finishing, we need to wait for the submission to have executed on the device.
    const u64 presubmit_tick = CurrentTick();
    SubmitInfo info{};
    SubmitExecution(info);
    Wait(presubmit_tick);
}

void Scheduler::Wait(u64 tick) {
    perf::Scope perf_scope{perf::SchedulerWait}; // sotcport TEMP
    if (tick >= work_semaphore.CurrentTick()) {
        // Make sure we are not waiting for the current tick without signalling
        SubmitInfo info{};
        Flush(info);
    }
    work_semaphore.Wait(tick);
}

void Scheduler::PopPendingOperations() {
    // sotcport (adapted from bbport, step 1b of docs/parallel_gpu.md): this runs on every
    // draw and dispatch, and used to take the lock and query the timeline semaphore (an ioctl)
    // each time. Now it returns at once when nothing is queued, and while the oldest operation
    // is not yet due it asks the GPU only once every 32 calls (the operations are frees of
    // images and views and the fault buffer parse, which can wait a few draws; whoever needs
    // one done right away waits for its tick first, which refreshes the known tick).
    // SOTC_SLOW_PENDING_OPS=1 restores the old behavior (diagnostics, A/B measurements).
    static const bool fast = std::getenv("SOTC_SLOW_PENDING_OPS") == nullptr;
    if (fast && num_pending_ops.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::unique_lock lk(pending_ops_mutex);
    if (!fast) {
        work_semaphore.Refresh();
    } else if (pending_ops.empty()) {
        return;
    } else if (!work_semaphore.IsFree(pending_ops.front().gpu_tick)) {
        if ((++pending_polls & 31) != 0) {
            return;
        }
        work_semaphore.Refresh();
    }
    while (!pending_ops.empty() && work_semaphore.IsFree(pending_ops.front().gpu_tick)) {
        pending_ops.front().callback();
        pending_ops.pop();
        num_pending_ops.fetch_sub(1, std::memory_order_release);
    }
}

void Scheduler::BeginSession() {
    EndSession();

    auto& session = sessions.emplace_back();

    const vk::CommandBufferBeginInfo begin_info = {
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
    };
    session.primary = primary_pool.Commit();
    Check(session.primary.begin(begin_info));
    GpuTimingBegin(session.primary); // sotcport (SOTC_GPU_TIMING)
    // sotcport: the recording thread is idle here (EndSession synced it).
    recording_cmdbuf = session.primary;
    direct_mode = false;

    // Invalidate dynamic state so it gets applied to the new command buffer.
    dynamic_state.Invalidate();

#if TRACY_GPU_ENABLED
    auto* profiler_ctx = instance.GetProfilerContext();
    if (profiler_ctx) {
        static const auto scope_loc =
            GPU_SCOPE_LOCATION("Guest Frame", MarkersPalette::GpuMarkerColor);
        new (profiler_scope) tracy::VkCtxScope{profiler_ctx, &scope_loc, current_cmdbuf, true};
    }
#endif
}

void Scheduler::EndSession() {
    if (sessions.empty()) {
        return;
    }

    if (on_session) {
        on_session();
    }

    const auto& session = sessions.back();
    if (session.upload) {
        Check(session.upload.end());
    }

    EndRendering();
    SyncRecording(); // sotcport: every recorded command is in the buffer before it ends
    GpuTimingEnd(session.primary); // sotcport (SOTC_GPU_TIMING)
    Check(session.primary.end());
}

void Scheduler::SubmitExecution(SubmitInfo& info) {
    if (async_submit) {
        SubmitAsync(info);
        return;
    }
    std::scoped_lock lk{submit_mutex};
    const u64 signal_value = work_semaphore.NextTick();


#if TRACY_GPU_ENABLED
    auto* profiler_ctx = instance.GetProfilerContext();
    if (profiler_ctx) {
        profiler_scope->~VkCtxScope();
        TracyVkCollect(profiler_ctx, current_cmdbuf);
    }
#endif

    if (on_submit) {
        on_submit(info);
    }

    EndSession();

    std::vector<vk::CommandBuffer> cmd_buffers;
    cmd_buffers.reserve(sessions.size() * 2);

    for (const auto& session : sessions) {
        if (session.upload) {
            cmd_buffers.push_back(session.upload);
        }
        cmd_buffers.push_back(session.primary);
    }
    sessions.clear();

    const vk::Semaphore timeline = work_semaphore.Handle();
    info.AddSignal(timeline, signal_value);

    std::array<vk::PipelineStageFlags, std::tuple_size_v<decltype(info.wait_semas)>>
        wait_stage_masks;
    wait_stage_masks.fill(vk::PipelineStageFlagBits::eAllCommands);

    const vk::TimelineSemaphoreSubmitInfo timeline_si = {
        .waitSemaphoreValueCount = info.num_wait_semas,
        .pWaitSemaphoreValues = info.wait_ticks.data(),
        .signalSemaphoreValueCount = info.num_signal_semas,
        .pSignalSemaphoreValues = info.signal_ticks.data(),
    };

    const vk::SubmitInfo submit_info = {
        .pNext = &timeline_si,
        .waitSemaphoreCount = info.num_wait_semas,
        .pWaitSemaphores = info.wait_semas.data(),
        .pWaitDstStageMask = wait_stage_masks.data(),
        .commandBufferCount = static_cast<u32>(cmd_buffers.size()),
        .pCommandBuffers = cmd_buffers.data(),
        .signalSemaphoreCount = info.num_signal_semas,
        .pSignalSemaphores = info.signal_semas.data(),
    };

    // sotcport: no ImGui textures to upload.
    auto submit_result = instance.GetGraphicsQueue().submit(submit_info, info.fence);
    ASSERT_MSG(submit_result != vk::Result::eErrorDeviceLost, "Device lost during submit");

    work_semaphore.Refresh();
    // sotcport (SOTC_GPU_TIMING): the command buffers just submitted finish at signal_value.
    for (auto& pending : timing_unsubmitted) {
        pending.tick = signal_value;
        timing_pending.push_back(pending);
    }
    timing_unsubmitted.clear();
    GpuTimingCollect();
    BeginSession();

    // Apply pending operations
    PopPendingOperations();
}

void Scheduler::SubmitAsync(SubmitInfo& info) {
    // sotcport: with threaded recording, ending the command buffer used to wait for the
    // recording thread to catch up (SyncRecording) on the thread asking for the submission:
    // ~2,000 cycles per dispatch on average on the draw recording thread, which flushes
    // every 256 draws and dispatches and for every readback. Now the submission is one more
    // recorded command: the recording thread ends the buffer, submits it (in order, under
    // submit_mutex) and begins the next one; the caller goes on recording at once. The tick
    // is decided here, so waiting for it (a host wait on the timeline) works as before.
    u64 signal_value;
    {
        // Only the tick and the sparse binds (queued now, ahead of the buffers that use
        // them) under the queue lock: the recording thread takes it to submit, so holding it
        // while anything here waits for that thread (pending operations may) would deadlock.
        std::scoped_lock lk{submit_mutex};
        signal_value = work_semaphore.NextTick();
        if (on_submit) {
            on_submit(info);
        }
    }
    if (on_session) {
        on_session();
    }
    AsyncSubmit submit{};
    for (auto& session : sessions) {
        if (session.upload) {
            Check(session.upload.end());
            ASSERT(submit.num_uploads < submit.uploads.size());
            submit.uploads[submit.num_uploads++] = session.upload;
        }
    }
    sessions.clear();
    sessions.emplace_back(); // the next session (its primary lives on the recording thread)
    EndRendering();
    info.AddSignal(work_semaphore.Handle(), signal_value);
    submit.info = info;
    Record([this, submit](vk::CommandBuffer cmdbuf) { RecorderSubmit(cmdbuf, submit); });
    KickRecording(true); // the submission ends its block: the next one uses the new buffer
    direct_mode = false;
    dynamic_state.Invalidate();
    work_semaphore.Refresh();
    PopPendingOperations();
}

void Scheduler::RecorderSubmit(vk::CommandBuffer cmdbuf, const AsyncSubmit& submit) {
    // Recording thread (see SubmitExecution): every command recorded before the submission is
    // in `cmdbuf` now. The primary pool is only used on this thread from here on.
    GpuTimingEnd(cmdbuf);
    Check(cmdbuf.end());
    std::array<vk::CommandBuffer, 5> cmd_buffers;
    u32 count = 0;
    for (u32 i = 0; i < submit.num_uploads; ++i) {
        cmd_buffers[count++] = submit.uploads[i];
    }
    cmd_buffers[count++] = cmdbuf;
    const auto& info = submit.info;
    std::array<vk::PipelineStageFlags, std::tuple_size_v<decltype(info.wait_semas)>>
        wait_stage_masks;
    wait_stage_masks.fill(vk::PipelineStageFlagBits::eAllCommands);
    const vk::TimelineSemaphoreSubmitInfo timeline_si = {
        .waitSemaphoreValueCount = info.num_wait_semas,
        .pWaitSemaphoreValues = info.wait_ticks.data(),
        .signalSemaphoreValueCount = info.num_signal_semas,
        .pSignalSemaphoreValues = info.signal_ticks.data(),
    };
    const vk::SubmitInfo submit_info = {
        .pNext = &timeline_si,
        .waitSemaphoreCount = info.num_wait_semas,
        .pWaitSemaphores = info.wait_semas.data(),
        .pWaitDstStageMask = wait_stage_masks.data(),
        .commandBufferCount = count,
        .pCommandBuffers = cmd_buffers.data(),
        .signalSemaphoreCount = info.num_signal_semas,
        .pSignalSemaphores = info.signal_semas.data(),
    };
    {
        std::scoped_lock lk{submit_mutex};
        const auto result = instance.GetGraphicsQueue().submit(submit_info, info.fence);
        ASSERT_MSG(result != vk::Result::eErrorDeviceLost, "Device lost during submit");
        for (auto& pending : timing_unsubmitted) {
            pending.tick = info.signal_ticks[info.num_signal_semas - 1];
            timing_pending.push_back(pending);
        }
        timing_unsubmitted.clear();
        GpuTimingCollect();
    }
    const vk::CommandBufferBeginInfo begin_info = {
        .flags = vk::CommandBufferUsageFlagBits::eOneTimeSubmit,
    };
    const vk::CommandBuffer next = primary_pool.Commit();
    Check(next.begin(begin_info));
    GpuTimingBegin(next);
    recording_cmdbuf = next;
}

void Scheduler::GpuTimingBegin(vk::CommandBuffer cmdbuf) {
    static const bool enabled = std::getenv("SOTC_GPU_TIMING") != nullptr;
    if (!enabled) {
        return;
    }
    if (!timing_pool) {
        timing_pool = Check<"create query pool">(instance.GetDevice().createQueryPoolUnique({
            .queryType = vk::QueryType::eTimestamp,
            .queryCount = TimingSlots * 2,
        }));
    }
    const u32 slot = timing_next++ % TimingSlots;
    cmdbuf.resetQueryPool(*timing_pool, slot * 2, 2);
    cmdbuf.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, *timing_pool, slot * 2);
    timing_unsubmitted.push_back({slot, 0});
}

void Scheduler::GpuTimingEnd(vk::CommandBuffer cmdbuf) {
    if (!timing_pool || timing_unsubmitted.empty()) {
        return;
    }
    cmdbuf.writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, *timing_pool,
                          timing_unsubmitted.back().slot * 2 + 1);
}

void Scheduler::GpuTimingCalibrate() {
    if (!instance.HasCalibratedTimestamps()) {
        return;
    }
    const std::array<vk::CalibratedTimestampInfoEXT, 2> infos = {
        vk::CalibratedTimestampInfoEXT{.timeDomain = vk::TimeDomainEXT::eDevice},
        vk::CalibratedTimestampInfoEXT{.timeDomain = vk::TimeDomainEXT::eClockMonotonic},
    };
    std::array<u64, 2> stamps{};
    u64 deviation = 0;
    if (instance.GetDevice().getCalibratedTimestampsEXT(2, infos.data(), stamps.data(),
                                                        &deviation) == vk::Result::eSuccess) {
        timing_gpu_ref = stamps[0];
        timing_cpu_ref = stamps[1];
    }
}

void Scheduler::GpuTimingCollect() {
    if (!timing_pool) {
        return;
    }
    const double period = instance.TimestampPeriod();
    while (!timing_pending.empty() && work_semaphore.IsFree(timing_pending.front().tick)) {
        const u32 slot = timing_pending.front().slot;
        timing_pending.pop_front();
        std::array<u64, 2> stamps{};
        if (instance.GetDevice().getQueryPoolResults(*timing_pool, slot * 2, 2, sizeof(stamps),
                                                     stamps.data(), sizeof(u64),
                                                     vk::QueryResultFlagBits::e64) !=
            vk::Result::eSuccess) {
            continue;
        }
        if (timing_cpu_ref) {
            // On the frame timeline: 'g' the command buffer starts on the GPU, 'G' it ends.
            const auto to_cpu = [&](u64 stamp) {
                return timing_cpu_ref +
                       static_cast<u64>(
                           static_cast<double>(static_cast<s64>(stamp - timing_gpu_ref)) *
                           period);
            };
            perf::MarkAt('g', to_cpu(stamps[0]));
            perf::MarkAt('G', to_cpu(stamps[1]));
        }
        const double busy = (stamps[1] - stamps[0]) * period;
        timing_busy_ns += busy;
        timing_max_ns = std::max(timing_max_ns, busy);
        if (timing_last_end && stamps[0] > timing_last_end) {
            timing_gap_ns += (stamps[0] - timing_last_end) * period;
        }
        timing_last_end = stamps[1];
        ++timing_count;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - timing_report >= std::chrono::seconds{5}) {
        GpuTimingCalibrate();
        const double seconds =
            timing_report.time_since_epoch().count() ? std::chrono::duration<double>(now - timing_report).count() : 5.0;
        LOG_INFO(Render, "GPU timing: busy {:.1f} ms/s, idle between command buffers {:.1f} ms/s, "
                 "{:.0f} command buffers/s, longest {:.2f} ms",
                 timing_busy_ns / 1e6 / seconds, timing_gap_ns / 1e6 / seconds,
                 timing_count / seconds, timing_max_ns / 1e6);
        timing_busy_ns = timing_gap_ns = timing_max_ns = 0;
        timing_count = 0;
        timing_report = now;
    }
}

void Scheduler::PriorityPendingOpsThread(std::stop_token stoken) {
    Common::SetCurrentThreadName("shadPS4:GpuSchedPriorityPendingOpsRunner");

    while (!stoken.stop_requested()) {
        PendingOp op;
        {
            std::unique_lock lk(priority_pending_ops_mutex);
            priority_pending_ops_cv.wait(lk, stoken,
                                         [this] { return !priority_pending_ops.empty(); });
            if (stoken.stop_requested()) {
                break;
            }

            op = std::move(priority_pending_ops.front());
            priority_pending_ops.pop();
        }

        work_semaphore.Wait(op.gpu_tick);
        if (stoken.stop_requested()) {
            break;
        }

        op.callback();
    }
}

void DynamicState::Commit(const Instance& instance, const vk::CommandBuffer& cmdbuf) {
    if (dirty_state.viewports) {
        dirty_state.viewports = false;
        cmdbuf.setViewportWithCount(viewports);
    }
    if (dirty_state.scissors) {
        dirty_state.scissors = false;
        cmdbuf.setScissorWithCount(scissors);
    }
    if (dirty_state.depth_test_enabled) {
        dirty_state.depth_test_enabled = false;
        cmdbuf.setDepthTestEnable(depth_test_enabled);
    }
    if (dirty_state.depth_write_enabled) {
        dirty_state.depth_write_enabled = false;
        // Note that this must be set in a command buffer even if depth test is disabled.
        cmdbuf.setDepthWriteEnable(depth_write_enabled);
    }
    if (depth_test_enabled && dirty_state.depth_compare_op) {
        dirty_state.depth_compare_op = false;
        cmdbuf.setDepthCompareOp(depth_compare_op);
    }
    if (dirty_state.depth_bounds_test_enabled) {
        dirty_state.depth_bounds_test_enabled = false;
        if (instance.IsDepthBoundsSupported()) {
            cmdbuf.setDepthBoundsTestEnable(depth_bounds_test_enabled);
        }
    }
    if (depth_bounds_test_enabled && dirty_state.depth_bounds) {
        dirty_state.depth_bounds = false;
        if (instance.IsDepthBoundsSupported()) {
            cmdbuf.setDepthBounds(depth_bounds_min, depth_bounds_max);
        }
    }
    if (dirty_state.depth_bias_enabled) {
        dirty_state.depth_bias_enabled = false;
        cmdbuf.setDepthBiasEnable(depth_bias_enabled);
    }
    if (depth_bias_enabled && dirty_state.depth_bias) {
        dirty_state.depth_bias = false;
        cmdbuf.setDepthBias(depth_bias_constant, depth_bias_clamp, depth_bias_slope);
    }
    if (dirty_state.stencil_test_enabled) {
        dirty_state.stencil_test_enabled = false;
        cmdbuf.setStencilTestEnable(stencil_test_enabled);
    }
    if (stencil_test_enabled) {
        if (dirty_state.stencil_front_ops && dirty_state.stencil_back_ops &&
            stencil_front_ops == stencil_back_ops) {
            dirty_state.stencil_front_ops = false;
            dirty_state.stencil_back_ops = false;
            cmdbuf.setStencilOp(vk::StencilFaceFlagBits::eFrontAndBack, stencil_front_ops.fail_op,
                                stencil_front_ops.pass_op, stencil_front_ops.depth_fail_op,
                                stencil_front_ops.compare_op);
        } else {
            if (dirty_state.stencil_front_ops) {
                dirty_state.stencil_front_ops = false;
                cmdbuf.setStencilOp(vk::StencilFaceFlagBits::eFront, stencil_front_ops.fail_op,
                                    stencil_front_ops.pass_op, stencil_front_ops.depth_fail_op,
                                    stencil_front_ops.compare_op);
            }
            if (dirty_state.stencil_back_ops) {
                dirty_state.stencil_back_ops = false;
                cmdbuf.setStencilOp(vk::StencilFaceFlagBits::eBack, stencil_back_ops.fail_op,
                                    stencil_back_ops.pass_op, stencil_back_ops.depth_fail_op,
                                    stencil_back_ops.compare_op);
            }
        }
        if (dirty_state.stencil_front_reference && dirty_state.stencil_back_reference &&
            stencil_front_reference == stencil_back_reference) {
            dirty_state.stencil_front_reference = false;
            dirty_state.stencil_back_reference = false;
            cmdbuf.setStencilReference(vk::StencilFaceFlagBits::eFrontAndBack,
                                       stencil_front_reference);
        } else {
            if (dirty_state.stencil_front_reference) {
                dirty_state.stencil_front_reference = false;
                cmdbuf.setStencilReference(vk::StencilFaceFlagBits::eFront,
                                           stencil_front_reference);
            }
            if (dirty_state.stencil_back_reference) {
                dirty_state.stencil_back_reference = false;
                cmdbuf.setStencilReference(vk::StencilFaceFlagBits::eBack, stencil_back_reference);
            }
        }
        if (dirty_state.stencil_front_write_mask && dirty_state.stencil_back_write_mask &&
            stencil_front_write_mask == stencil_back_write_mask) {
            dirty_state.stencil_front_write_mask = false;
            dirty_state.stencil_back_write_mask = false;
            cmdbuf.setStencilWriteMask(vk::StencilFaceFlagBits::eFrontAndBack,
                                       stencil_front_write_mask);
        } else {
            if (dirty_state.stencil_front_write_mask) {
                dirty_state.stencil_front_write_mask = false;
                cmdbuf.setStencilWriteMask(vk::StencilFaceFlagBits::eFront,
                                           stencil_front_write_mask);
            }
            if (dirty_state.stencil_back_write_mask) {
                dirty_state.stencil_back_write_mask = false;
                cmdbuf.setStencilWriteMask(vk::StencilFaceFlagBits::eBack, stencil_back_write_mask);
            }
        }
        if (dirty_state.stencil_front_compare_mask && dirty_state.stencil_back_compare_mask &&
            stencil_front_compare_mask == stencil_back_compare_mask) {
            dirty_state.stencil_front_compare_mask = false;
            dirty_state.stencil_back_compare_mask = false;
            cmdbuf.setStencilCompareMask(vk::StencilFaceFlagBits::eFrontAndBack,
                                         stencil_front_compare_mask);
        } else {
            if (dirty_state.stencil_front_compare_mask) {
                dirty_state.stencil_front_compare_mask = false;
                cmdbuf.setStencilCompareMask(vk::StencilFaceFlagBits::eFront,
                                             stencil_front_compare_mask);
            }
            if (dirty_state.stencil_back_compare_mask) {
                dirty_state.stencil_back_compare_mask = false;
                cmdbuf.setStencilCompareMask(vk::StencilFaceFlagBits::eBack,
                                             stencil_back_compare_mask);
            }
        }
    }
    if (dirty_state.primitive_restart_enable) {
        dirty_state.primitive_restart_enable = false;
        cmdbuf.setPrimitiveRestartEnable(primitive_restart_enable);
    }
    if (dirty_state.rasterizer_discard_enable) {
        dirty_state.rasterizer_discard_enable = false;
        cmdbuf.setRasterizerDiscardEnable(rasterizer_discard_enable);
    }
    if (dirty_state.cull_mode) {
        dirty_state.cull_mode = false;
        cmdbuf.setCullMode(cull_mode);
    }
    if (dirty_state.front_face) {
        dirty_state.front_face = false;
        cmdbuf.setFrontFace(front_face);
    }
    if (dirty_state.blend_constants) {
        dirty_state.blend_constants = false;
        cmdbuf.setBlendConstants(blend_constants.data());
    }
    if (dirty_state.color_write_masks) {
        dirty_state.color_write_masks = false;
        if (instance.IsDynamicColorWriteMaskSupported()) {
            cmdbuf.setColorWriteMaskEXT(0, color_write_masks);
        }
    }
    if (dirty_state.line_width) {
        dirty_state.line_width = false;
        cmdbuf.setLineWidth(line_width);
    }
    if (dirty_state.feedback_loop_enabled && instance.IsAttachmentFeedbackLoopLayoutSupported()) {
        dirty_state.feedback_loop_enabled = false;
        cmdbuf.setAttachmentFeedbackLoopEnableEXT(feedback_loop_enabled
                                                      ? vk::ImageAspectFlagBits::eColor
                                                      : vk::ImageAspectFlagBits::eNone);
    }
}

} // namespace Vulkan

namespace Vulkan {
// TEMP (two-stage draw pipeline): see Scheduler::pipe_busy.
void Scheduler::CheckOwnerSlow() const {
    if (pipe_busy.load(std::memory_order_relaxed) != this || DrawPipe::OnStageB()) {
        return;
    }
    static std::atomic<int> reports{0};
    if (reports.fetch_add(1) >= 5) {
        return;
    }
    const std::string name = Common::GetCurrentThreadName();
    void* frames[24];
    const int count = sotc_host::Backtrace(frames, 24);
    std::string stack;
    for (int i = 0; i < count; i++) {
        const auto base = sotc_host::ModuleBaseOf(frames[i]);
        stack += fmt::format(" {:#x}", reinterpret_cast<uintptr_t>(frames[i]) - base);
    }
    LOG_ERROR(Render_Vulkan, "TEMP scheduler used by [{}] while stage B runs:{}", name, stack);
}
} // namespace Vulkan
