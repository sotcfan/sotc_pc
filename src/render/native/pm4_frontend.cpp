#include "render/native/pm4_frontend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <csetjmp>
#include <csignal>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <map>
#include <mutex>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/log.h"
#include <xxhash.h>

#include "gpu/gpu.h"
#include "loader/crash.h"
#include "hle/kernel/gpu_memory.h"
#include "render/native/executor.h"
#include "render/native/image_cache.h"
#include "render/native/memory_mirror.h"
#include "render/shader_translate.h"
#include "render/vulkan/device.h"

namespace render::native {

namespace {

// PM4 type-3 packet opcodes (AMD GCN command processor).
namespace op {
constexpr u32 ClearState = 0x12;
constexpr u32 IndexBufferSize = 0x13;
constexpr u32 DispatchDirect = 0x15;
constexpr u32 DispatchIndirect = 0x16;
constexpr u32 CondExec = 0x22;
constexpr u32 DrawIndirect = 0x24;
constexpr u32 DrawIndexIndirect = 0x25;
constexpr u32 IndexBase = 0x26;
constexpr u32 DrawIndex2 = 0x27;
constexpr u32 IndexType = 0x2A;
constexpr u32 DrawIndirectMulti = 0x2C;
constexpr u32 DrawIndexAuto = 0x2D;
constexpr u32 NumInstances = 0x2F;
constexpr u32 DrawIndexMultiAuto = 0x30;
constexpr u32 DrawIndexOffset2 = 0x35;
constexpr u32 DrawIndexIndirectMulti = 0x38;
constexpr u32 IndirectBuffer = 0x3F;
constexpr u32 EventWrite = 0x46;
constexpr u32 Rewind = 0x59;
constexpr u32 SetConfigReg = 0x68;
constexpr u32 SetContextReg = 0x69;
constexpr u32 SetShReg = 0x76;
constexpr u32 SetUconfigReg = 0x79;
constexpr u32 DrawIndexIndirectCountMulti = 0x9D;
constexpr u32 WaitRegMem = 0x3C;
constexpr u32 WriteData = 0x37;
constexpr u32 DmaData = 0x50;
constexpr u32 EventWriteEop = 0x47;
constexpr u32 EventWriteEos = 0x48;
constexpr u32 ReleaseMem = 0x49;
constexpr u32 SurfaceSync = 0x43;
constexpr u32 AcquireMem = 0x58;
} // namespace op

constexpr u32 NumRegs = 0xD000;
constexpr u32 ConfigBase = 0x2000;
constexpr u32 ShBase = 0x2C00;
constexpr u32 ContextBase = 0xA000;
constexpr u32 UconfigBase = 0xC000;
constexpr u32 ComputeShOffset = 0x200; // SET_SH_REG offset of COMPUTE_DISPATCH_INITIATOR
constexpr u32 NumQueues = 65;          // the graphics queue and the Gnm compute vqids 1-64
constexpr u32 EventSoVgtStreamoutFlush = 31;

bool IsDraw(u32 opcode) {
    switch (opcode) {
    case op::DrawIndex2:
    case op::DrawIndexOffset2:
    case op::DrawIndexAuto:
    case op::DrawIndirect:
    case op::DrawIndexIndirect:
    case op::DrawIndirectMulti:
    case op::DrawIndexIndirectMulti:
    case op::DrawIndexIndirectCountMulti:
    case op::DrawIndexMultiAuto:
        return true;
    default:
        return false;
    }
}

bool IsDispatch(u32 opcode) {
    return opcode == op::DispatchDirect || opcode == op::DispatchIndirect;
}

// The registers compared at a draw (ranges of the register file; ReadRegister's indices):
// context registers, the graphics SH registers (programs and user data; COMPUTE_* live in the
// queues' compute registers) and the VGT uconfig block, plus where draw packets leave values.
struct Range {
    u32 first, count;
};
constexpr std::array<Range, 3> DrawRanges{{
    {ContextBase, 0x400},
    {ShBase, ComputeShOffset},
    {UconfigBase + 0x200, 0x100},
}};

// What the frontend expects the layer to run next on a queue (validation).
// A WAIT_REG_MEM on memory: the command processor goes on once (*address & mask) compares as
// `function` says with `ref`.
struct Wait {
    u64 id = 0; // per queue, in order (0: none yet)
    u64 address = 0;
    u32 function = 0, ref = 0, mask = 0;
    bool memory = false;
    bool gpu_label = false; // a label command packets write (end of pipe, WRITE_DATA...)
};

using Clock = std::chrono::steady_clock;

struct Expected {
    const u32* packet;
    u32 opcode;
    std::vector<u32> registers; // DrawRanges + the draw values, or the compute registers
    std::array<u64, 7> programs; // program hash by hardware stage (see Programs)
    std::array<std::vector<u32>, 7> flats; // flattened user data by stage (see Flatten)
    bool after_wait = false; // a WAIT_REG_MEM came before it in its submission
    // N2c: the user data registers of each stage, and the last wait before it on its queue.
    // Its memory reads (the SRT walk) are made once that wait is satisfied (Resolve).
    std::array<std::array<u32, 16>, 7> user_data{};
    Wait wait;
    bool resolved = false;
    bool draw = false;
    // N2c statistics: after a wait on a GPU label, also read at submission (speculatively).
    std::array<std::vector<u32>, 7> speculative;
    Clock::time_point submitted, resolved_at;
};

// Hardware stages, as Shader::HwStage numbers them.
enum Stage : u32 { Fragment, Vertex, Geometry, Export, Hull, Local, Compute };
// VGT_SHADER_STAGES_EN values the game's pipelines use (AmdGpu::ShaderStageEnable).
constexpr u32 StagesEsGs = 0xB0;
constexpr u32 StagesLsHs = 0x45;
// COMPUTE_PGM_LO within a queue's compute registers (from COMPUTE_DISPATCH_INITIATOR).
constexpr u32 ComputeProgramWord = 0xC;
constexpr u32 ComputeUserDataWord = 0x40; // COMPUTE_USER_DATA_0
constexpr u32 ColorControl = ContextBase + 0x202;  // CB_COLOR_CONTROL
constexpr u32 PrimitiveType = UconfigBase + 0x242; // VGT_PRIMITIVE_TYPE

// The SRT walk of an item resolved ahead of the GPU can follow a pointer the game has not set
// yet, or one into memory freed since (the GPU layer walks only when the GPU gets there): a fault
// in a guarded walk returns to the walk's caller instead of ending the process.
thread_local sigjmp_buf* t_walk_guard = nullptr;

bool WalkFaultHandler(void*, void*) {
    if (sigjmp_buf* guard = t_walk_guard) {
        t_walk_guard = nullptr;
        crash::LeaveFaultHandler();
        siglongjmp(*guard, 1);
    }
    return false;
}

// Runs `walker` with faults caught; false when it faulted (the flattened data is then partial).
bool GuardedWalk(u64* (*walker)(const u32*, u32*, u64*), const u32* user_data, u32* flat,
                 u64* read_log) {
    sigjmp_buf guard;
    if (sigsetjmp(guard, 1) != 0) {
        return false;
    }
    t_walk_guard = &guard;
    walker(user_data, flat, read_log);
    t_walk_guard = nullptr;
    return true;
}

class Frontend {
public:
    Frontend() : regs(NumRegs), defaults(NumRegs) {
        gpu::ReadDefaultRegisters(defaults.data());
        regs = defaults;
        indices = gpu::GetDrawRegisterIndices();
        compute.assign(NumQueues, std::vector<u32>(indices.compute_words, 0));
        draw_values = {indices.index_base,     indices.index_base + 1, indices.draw_initiator,
                       indices.max_index_size, indices.index_type,     indices.num_indices,
                       indices.num_instances,  indices.strmout_cntl};
        LOG_INFO("Native", "frontend on (shadow): {} compute registers per queue, draw values at "
                           "{:#x} {:#x} {:#x} {:#x} {:#x} {:#x} {:#x}",
                 indices.compute_words, indices.index_base, indices.draw_initiator,
                 indices.max_index_size, indices.index_type, indices.num_indices,
                 indices.num_instances, indices.strmout_cntl);
    }

    // A submission (the submitting thread).
    void Submit(u32 queue, u32 vqid, const u32* dcb, u32 dcb_dwords) {
        const auto start = std::chrono::steady_clock::now();
        std::scoped_lock lock{mutex};
        const u32 qid = queue == 0 ? 0 : vqid;
        if (qid >= NumQueues) {
            ++stats.bad_queue;
            return;
        }
        waited = false;
        Run(qid, dcb, dcb_dwords, 0);
        ++stats.submits;
        stats.decode_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - start)
                               .count();
        if (!validate) {
            Report();
        }
    }

    // A packet the layer is about to execute (the layer's command processor thread).
    void OnLayerPacket(const u32* packet, u32 queue) {
        if (queue == 1) {
            return; // the constant engine
        }
        const u32 header = *packet;
        if (header >> 30 != 3) {
            return;
        }
        const u32 opcode = (header >> 8) & 0xFF;
        const bool draw = IsDraw(opcode);
        if (run_native && executor && !draw && !IsDispatch(opcode)) {
            // Only the packets that write memory take the lock (most are register writes).
            if (opcode == op::DmaData || opcode == op::WriteData || opcode == op::EventWriteEop ||
                opcode == op::ReleaseMem || opcode == op::EventWriteEos) {
                std::scoped_lock lock{mutex};
                RecordMemoryOp(packet, opcode);
            } else if (opcode == op::EventWrite || opcode == op::AcquireMem ||
                       opcode == op::SurfaceSync) {
                // The game flushes or waits for caches here: what the draws before wrote is
                // read after, so their render pass ends (a barrier follows).
                std::scoped_lock lock{mutex};
                executor->EndPass();
                ++stats.pass_breaks;
            }
            return;
        }
        if (!draw && !IsDispatch(opcode)) {
            return;
        }
        const u32 qid = gpu::CurrentQueue();
        std::scoped_lock lock{mutex};
        if (qid >= NumQueues) {
            ++stats.bad_queue;
            return;
        }
        auto& pending = expected[qid];
        // The frontend's next draw or dispatch on this queue should be this packet; skip what
        // the layer did not run (a packet the frontend ran and the layer skipped).
        size_t at = 0;
        while (at < pending.size() && at < 256 && pending[at]->packet != packet) {
            ++at;
        }
        if (at == pending.size() || at == 256) {
            ++stats.layer_only;
            Report();
            return;
        }
        stats.frontend_only += at;
        pending.erase(pending.begin(), pending.begin() + static_cast<ptrdiff_t>(at));
        if (awaiting_pipeline) {
            NoPipeline(); // the layer ran the last one without a pipeline (filtered)
        }
        const std::shared_ptr<Expected> shared = std::move(pending.front());
        pending.pop_front();
        const Expected& item = *shared;
        if (!item.resolved) {
            ++stats.unresolved_at_layer;
            ++(item.wait.gpu_label ? stats.unresolved_gpu_label : stats.unresolved_cpu_label);
        } else if (!run_native || (compare_tick & 63) == 63) {
            // How far ahead of the layer items resolve (sampled while recording natively).
            const auto now = Clock::now();
            stats.lead_us += std::chrono::duration<double, std::micro>(now - item.resolved_at).count();
            stats.resolve_us +=
                std::chrono::duration<double, std::micro>(item.resolved_at - item.submitted).count();
            ++stats.timed;
        }
        // The decode checked against the layer's registers: every item when only validating;
        // one in 64 while recording natively (the check reads ~1500 registers an item).
        if (!run_native || (++compare_tick & 63) == 0) {
            Compare(item, draw);
        }
        awaiting_programs = item.programs;
        awaiting_opcode = item.opcode;
        awaiting_packet = packet;
        if (!draw) {
            // The workgroup counts come with the DISPATCH_DIRECT packet itself (the registers
            // compared are the ones before it).
            if (item.opcode == op::DispatchDirect) {
                awaiting_groups = {packet[1], packet[2], packet[3]};
            }
        }
        // N4b: a dispatch run natively last time is compared now: the layer has posted it.
        if (pending_dispatch) {
            CompareDispatch();
        }
        awaiting_item = shared; // its registers and flats, without copying them
        awaiting_speculative = item.speculative;
        awaiting_after_wait = item.after_wait;
        awaiting_draw = draw;
        // CB_COLOR_CONTROL's mode and VGT_PRIMITIVE_TYPE, from the compared registers.
        awaiting_mode = draw ? (item.registers[ColorControl - ContextBase] >> 4) & 7 : 0;
        awaiting_primitive =
            draw ? item.registers[0x400 + ComputeShOffset + (PrimitiveType - UconfigBase - 0x200)]
                 : 0;
        awaiting_pipeline = true;
        Report();
    }

    void NewModule(u64 hash, u64 permutation) {
        std::vector<u32> spirv;
        if (!gpu::LoadLayerSpirv(hash, permutation, spirv)) {
            ++modules_missing;
            return;
        }
        vk::Device& device = *vk::Device::Get();
        const VkShaderModuleCreateInfo info{
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = spirv.size() * 4,
            .pCode = spirv.data(),
        };
        VkShaderModule module = VK_NULL_HANDLE;
        if (device.api().vkCreateShaderModule(device.handle(), &info, nullptr, &module) !=
            VK_SUCCESS) {
            ++modules_failed;
            return;
        }
        native_modules.emplace(permutation, module);
        modules_bytes += spirv.size() * 4;
    }

    void MeasureState(const u64* permutations, const void* const* infos) {
        translate::TranslatedDraw draw;
        u64 hash = 0;
        if (BuildState(permutations, infos, draw, hash)) {
            frame_pipelines.insert(hash);
            all_pipelines.insert(hash);
        }
    }

    // A draw's state from the layer's live registers (cached by the registers it depends on),
    // and the hash of what a graphics pipeline depends on (the rest is dynamic state or
    // bindings). False when the draw is not one the executor runs.
    bool BuildState(const u64* permutations, const void* const* infos,
                    translate::TranslatedDraw& draw, u64& hash) {
        const bool timed = !run_native; // the clock costs too much per item while recording
        const auto start = timed ? Clock::now() : Clock::time_point{};
        // The layer's live register file (its values are the draw's; TranslateDraw writes the
        // draw packet's values into it again, the same ones).
        u32* live = const_cast<u32*>(gpu::RegisterFile());
        gpu::ReadRenderTargetExtents(state_scratch.cb_extent.data(), state_scratch.db_extent);
        // What the pipeline state depends on: the context registers, the VGT uconfig block, the
        // graphics programs' registers, the permutations and the render target extents.
        u64 key = XXH3_64bits(live + 0xA000, 0x400 * 4);
        key ^= XXH3_64bits(live + 0xC200, 0x100 * 4) * 3;
        // The programs' registers (PGM_LO/HI, RSRC1/2), not their user data (per draw).
        key ^= XXH3_64bits(live + indices.programs[Fragment], 4 * 4) * 5;
        key ^= XXH3_64bits(live + indices.programs[Vertex], 4 * 4) * 19;
        key ^= (permutations[Vertex] * 7) ^ (permutations[Fragment] * 11);
        key ^= XXH3_64bits(state_scratch.cb_extent.data(), sizeof(state_scratch.cb_extent)) * 13;
        key ^= u64{state_scratch.db_extent} * 17;
        state_scratch.indirect = false;
        const u32 opcode = (awaiting_packet[0] >> 8) & 0xFF;
        if (opcode == op::DrawIndirect || opcode == op::DrawIndexIndirect) {
            state_scratch.indirect = true;
            state_scratch.indirect_args = {1, 1, 0, 0, 0}; // the pipeline does not depend on them
        }
        const auto read = timed ? Clock::now() : start;
        std::string error;
        const auto cached = state_cache.find(key);
        const bool hit = cached != state_cache.end();
        stats.state_hits += hit;
        const bool ok = translate::TranslateDraw(state_scratch, awaiting_packet, draw, error,
                                                 infos[Vertex], infos[Fragment], live,
                                                 hit ? &cached->second : nullptr);
        if (ok && !hit && draw.skipped.empty()) {
            if (state_cache.size() > 4096) {
                state_cache.clear();
            }
            state_cache.emplace(key, draw);
        }
        const auto done = timed ? Clock::now() : start;
        stats.state_read_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(read - start).count();
        stats.state_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(done - read).count();
        ++stats.state_draws;
        if (!ok || !draw.skipped.empty()) {
            ++stats.state_skipped;
            return false;
        }
        hash = permutations[Vertex] * 31 + permutations[Fragment];
        const auto mix = [&](u64 value) { hash = (hash ^ value) * 0x100000001B3ull; };
        mix(draw.topology);
        mix(draw.patch_points);
        mix(draw.primitive_restart);
        mix(draw.cull_mode | draw.front_face << 4 | draw.polygon_mode << 8);
        mix(draw.depth_clamp | draw.depth_clip << 1 | draw.negative_one_to_one << 2 |
            draw.provoking_last << 3 | draw.depth_bias << 4 | draw.rasterizer_discard << 5);
        for (const auto& input : draw.vertex_inputs) {
            mix(input.vk_format | u64{input.stride} << 32);
            mix(input.per_instance);
        }
        for (const auto& c : draw.colors) {
            mix(c.used ? c.view_format : 0);
            mix(c.blend | c.src_color << 1 | c.dst_color << 6 | c.color_op << 11 |
                c.src_alpha << 14 | c.dst_alpha << 19 | c.alpha_op << 24);
        }
        mix(draw.depth.used ? draw.depth.image.vk_format : 0);
        mix(draw.depth.test | draw.depth.write << 1 | draw.depth.compare_op << 2 |
            draw.depth.stencil << 5 | draw.depth.bounds << 6);
        mix(draw.depth.front.fail_op | draw.depth.front.pass_op << 3 |
            draw.depth.front.depth_fail_op << 6 | draw.depth.front.compare_op << 9);
        mix(draw.depth.back.fail_op | draw.depth.back.pass_op << 3 |
            draw.depth.back.depth_fail_op << 6 | draw.depth.back.compare_op << 9);
        mix(draw.logic_op_enable | draw.logic_op << 1);
        mix(draw.patch_points ? draw.tcs_spirv.size() : 0); // rect lists' own tessellation shaders
        return true;
    }

    // N4d-3: the command processor's memory writes, in order with the work (the layer runs them
    // on its GPU, so the mirror never sees them): DMA_DATA fills and copies (memory and GDS),
    // WRITE_DATA, and the data end-of-pipe/end-of-shader events and RELEASE_MEM write.
    void RecordMemoryOp(const u32* p, u32 opcode) {
        const u32 count = (p[0] >> 16) & 0x3FFF; // body dwords - 1
        bool recorded = false, known = true;
        switch (opcode) {
        case op::DmaData: {
            if (p[4] == 0x3022C) { // a register write the layer skips too
                return;
            }
            const u32 dst_sel = (p[1] >> 20) & 3, src_sel = (p[1] >> 29) & 3;
            const u64 src = u64{p[2]} | (u64{p[3]} << 32);
            const u64 dst = u64{p[4]} | (u64{p[5]} << 32);
            const u64 bytes = p[6] & 0x1FFFFF;
            const bool dst_gds = dst_sel == 1, src_gds = src_sel == 1;
            if (src_sel == 2) { // data
                recorded = executor->RecordFill(dst_gds ? p[4] : dst, bytes, p[2], dst_gds);
            } else {
                recorded = executor->RecordCopy(dst_gds ? p[4] : dst, dst_gds,
                                                src_gds ? p[2] : src, src_gds, bytes);
            }
            break;
        }
        case op::WriteData: {
            const u64 address = u64{p[2]} | (u64{p[3]} << 32);
            recorded = count >= 3 && executor->RecordWrite(address, p + 4, count - 2);
            break;
        }
        case op::EventWriteEop:
        case op::ReleaseMem: {
            const bool release = opcode == op::ReleaseMem;
            const u32 data_sel = ((release ? p[2] : p[3]) >> 29) & 7;
            const u64 address = release ? (u64{p[3]} | (u64{p[4] & 0xFFFF} << 32))
                                        : (u64{p[2]} | (u64{p[3] & 0xFFFF} << 32));
            const u32* data = release ? p + 5 : p + 4;
            if (data_sel == 1 || data_sel == 2) { // 32 or 64 bits of data
                recorded = executor->RecordWrite(address, data, data_sel);
            } else {
                known = data_sel == 0; // no data; GPU clocks and counters are not written yet
            }
            break;
        }
        case op::EventWriteEos: {
            const u32 command = (p[3] >> 29) & 7;
            const u64 address = u64{p[2]} | (u64{p[3] & 0xFFFF} << 32);
            if (command == 2) { // a fence value
                recorded = executor->RecordWrite(address, p + 4, 1);
            } else if (command == 1) { // GDS dwords into memory
                recorded = executor->RecordCopy(address, false, p[4] & 0xFFFF, true,
                                                u64{p[4] >> 16} * 4);
            }
            break;
        }
        default:
            return; // nothing written to memory
        }
        Tally(recorded ? "memory op recorded"
                               : known ? "memory op not recorded" : "memory op not supported");
    }

    // N4d-3 (SOTC_NATIVE_RUN=1): every draw and dispatch the layer runs is recorded natively
    // too, off-screen, in batches nothing waits for.
    void RecordNative(const u64* layer, const u64* permutations, const void* const* infos) {
        const auto start = Clock::now();
        // The mirror is brought up to date before each batch is submitted (Executor::before_submit).
        std::string result;
        if (!awaiting_draw) {
            if ((awaiting_opcode != op::DispatchDirect && awaiting_opcode != op::DispatchIndirect) ||
                !layer[Compute]) {
                Tally("skip: not a dispatch");
                return;
            }
            if (skip_programs.contains(layer[Compute])) {
                Tally("skip: listed in SOTC_NATIVE_SKIP");
                return;
            }
            // The descriptions go into kept scratch (no allocation per item).
            translate::TranslatedProgram& program = run_scratch.vs;
            translate::DescribeLayerProgram(infos[Compute], program, true);
            Executor::Dispatch dispatch;
            dispatch.stage = {&program, permutations[Compute], {}};
            dispatch.groups = awaiting_groups;
            dispatch.lds_bytes = ((awaiting_item->registers[0x13] >> 15) & 0x1FF) * 128 * 4;
            if (awaiting_opcode == op::DispatchIndirect) {
                // DISPATCH_INDIRECT: on the graphics queue a data offset from the SET_BASE
                // address; on a compute queue the address itself (PM4CmdDispatchIndirect's two
                // layouts).
                dispatch.indirect_args =
                    gpu::CurrentQueue() == 0
                        ? gpu::ReadIndirectArgsAddress() + awaiting_packet[1]
                        : (u64{awaiting_packet[1]} | (u64{awaiting_packet[2] & 0xFFFF} << 32));
            }
            const auto described = Clock::now();
            result = executor->RecordDispatch(dispatch);
            stats.run_describe_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(described - start).count();
        } else {
            if (!layer[Vertex] || layer[Geometry] || layer[Hull] || layer[Local] || layer[Export]) {
                Tally("skip: shader stages");
                return;
            }
            const u32 opcode = (awaiting_packet[0] >> 8) & 0xFF;
            const bool indirect = opcode == op::DrawIndirect || opcode == op::DrawIndexIndirect;
            if (!indirect && opcode != op::DrawIndex2 && opcode != op::DrawIndexOffset2 &&
                opcode != op::DrawIndexAuto) {
                Tally("skip: draw packet");
                return;
            }
            translate::TranslatedDraw& draw = run_scratch.draw;
            u64 hash = 0;
            if (!BuildState(permutations, infos, draw, hash)) {
                Tally("skip: state");
                return;
            }
            translate::TranslatedProgram& vs = run_scratch.vs;
            translate::TranslatedProgram& ps = run_scratch.ps;
            translate::DescribeLayerProgram(infos[Vertex], vs, true);
            Executor::Draw job;
            job.state = &draw;
            job.vertex = {&vs, permutations[Vertex], {}};
            if (infos[Fragment]) {
                translate::DescribeLayerProgram(infos[Fragment], ps, true);
                job.fragment = {&ps, permutations[Fragment], {}};
            }
            const auto described = Clock::now();
            result = executor->RecordDraw(
                job, hash, indirect ? gpu::ReadIndirectArgsAddress() + awaiting_packet[1] : 0);
            stats.run_describe_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(described - start).count();
        }
        Tally(result.empty() ? std::string_view{"recorded"}
                             : std::string_view{result}.substr(0, result.find(" 0x")));
        stats.run_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        ++stats.run_items;
    }

    // Inputs of a stage: what the layer's GPU wrote comes back into game memory (and so the
    // mirror); images it wrote are taken from it (linear).
    void SyncInputs(Executor::Stage& stage) {
        const auto& program = *stage.program;
        for (const auto& b : program.buffers) {
            if ((b.kind == translate::BufferKind::Guest) && b.address && b.size) {
                const u64 size = b.written ? b.size : std::min<u64>(b.size, 64ull << 20);
                if (size > MemoryMirror::MaxRange) {
                    continue;
                }
                gpu::SyncGuestRange(b.address, size);
                mirror->NoteUse(b.address, size);
            }
        }
        stage.layer_images.resize(program.image_bindings.size());
        for (size_t j = 0; j < program.image_bindings.size(); ++j) {
            const auto& b = program.image_bindings[j];
            if (!b.address) {
                continue;
            }
            std::vector<u8> linear(b.guest_size, 0);
            std::string why;
            const u32 levels = gpu::ReadLayerImage(b, true, linear.data(), why);
            if (levels >= b.levels) {
                stage.layer_images[j] = std::move(linear);
            } else {
                mirror->NoteUse(b.address, b.guest_size);
            }
        }
    }

    // N4c: runs the draw the layer is about to post on the native device: its fixed function
    // state from the register file (translate::TranslateDraw), the layer's programs, the targets
    // as the layer holds them right before it; its targets are compared after the layer drew.
    void SampleDraw(const u64* permutations, const void* const* infos) {
        translate::DrawState state;
        state.regs.resize(translate::RegisterCount);
        gpu::ReadRegisterFile(state.regs.data());
        gpu::ReadRenderTargetExtents(state.cb_extent.data(), state.db_extent);
        const u32 opcode = (awaiting_packet[0] >> 8) & 0xFF;
        if (opcode == op::DrawIndirect || opcode == op::DrawIndexIndirect) {
            // The arguments the GPU wrote (culling), at the SET_BASE address + the packet's data
            // offset: brought back into game memory, then read.
            const u64 args = gpu::ReadIndirectArgsAddress() + awaiting_packet[1];
            gpu::SyncGuestRange(args, sizeof(state.indirect_args));
            const u8* data = hle::kernel::BackingAddress(args);
            if (!data) {
                ++draw_results["skip: indirect arguments not mapped"];
                return;
            }
            state.indirect = true;
            std::memcpy(state.indirect_args.data(), data, sizeof(state.indirect_args));
        }
        translate::TranslatedDraw draw;
        std::string error;
        if (!translate::TranslateDraw(state, awaiting_packet, draw, error, infos[Vertex],
                                      infos[Fragment])) {
            ++draw_results["skip: " + error.substr(0, error.find(" 0x"))];
            return;
        }
        if (!draw.skipped.empty()) {
            ++draw_results["skip: " + draw.skipped.substr(0, draw.skipped.find(" 0x"))];
            return;
        }
        translate::TranslatedProgram vs, ps;
        translate::DescribeLayerProgram(infos[Vertex], vs);
        Executor::Draw job;
        job.state = &draw;
        job.vertex = {&vs, permutations[Vertex], {}};
        if (infos[Fragment]) {
            translate::DescribeLayerProgram(infos[Fragment], ps);
            job.fragment = {&ps, permutations[Fragment], {}};
            SyncInputs(job.fragment);
        }
        SyncInputs(job.vertex);
        for (const auto& input : draw.vertex_inputs) {
            if (input.address && input.size) {
                const u64 size = std::min<u64>(input.size, 64ull << 20);
                gpu::SyncGuestRange(input.address, size);
                mirror->NoteUse(input.address, size);
            }
        }
        if (draw.indexed) {
            const u64 size = u64{draw.count} * (draw.index32 ? 4 : 2);
            gpu::SyncGuestRange(draw.index_address, size);
            mirror->NoteUse(draw.index_address, size);
        }
        // The targets as the layer holds them now, and its pending fast clears.
        std::string why;
        job.colors.resize(draw.colors.size());
        job.color_cleared.resize(draw.colors.size());
        for (size_t i = 0; i < draw.colors.size(); ++i) {
            const auto& target = draw.colors[i];
            if (!target.used) {
                continue;
            }
            std::vector<u8> linear(target.image.guest_size, 0);
            if (gpu::ReadLayerImage(target.image, false, linear.data(), why) >= 1) {
                job.colors[i] = std::move(linear);
            } else {
                mirror->NoteUse(target.image.address, target.image.guest_size);
            }
            job.color_cleared[i] =
                gpu::IsFastCleared(target.cmask_address, target.view_layer, target.meta_tracked);
        }
        if (draw.depth.used) {
            std::vector<u8> linear(draw.depth.image.guest_size, 0);
            if (gpu::ReadLayerImage(draw.depth.image, false, linear.data(), why) >= 1) {
                job.depth = std::move(linear);
            } else {
                mirror->NoteUse(draw.depth.image.address, draw.depth.image.guest_size);
            }
            job.depth_cleared = gpu::IsFastCleared(draw.depth.htile_address, draw.depth.view_layer,
                                                   draw.depth.meta_tracked);
            if (draw.depth.stencil) {
                job.stencil.assign(draw.depth.image.StencilBytes(), 0);
                if (!gpu::ReadLayerStencil(draw.depth.image, job.stencil.data(), why)) {
                    job.stencil.clear();
                }
            }
        }
        mirror->Flush();
        std::vector<Executor::Output> outputs;
        const std::string result = executor->RunDraw(job, outputs);
        if (!result.empty()) {
            ++draw_results[result.substr(0, result.find(" 0x"))];
            return;
        }
        pending_dispatch = true;
        pending_is_draw = true;
        pending_order_dependent = false;
        pending_hash = (vs.hash << 32) ^ ps.hash;
        pending_outputs = std::move(outputs);
        pending_before.assign(pending_outputs.size(), {});
        for (size_t k = 0; k < pending_outputs.size(); ++k) {
            const auto& output = pending_outputs[k];
            if (!output.image) {
                auto& before = pending_before[k];
                before.assign(output.size, 0);
                if (const u8* game = hle::kernel::BackingAddress(output.address)) {
                    std::memcpy(before.data(), game,
                                std::min(output.size, hle::kernel::ClampToMapped(output.address,
                                                                                 output.size)));
                }
            }
        }
    }

    // N4b: runs the dispatch the layer is about to post on the native device, with its inputs
    // brought up to date (the layer's GPU writes read back into game memory, then the mirror),
    // and keeps its outputs for CompareDispatch.
    void SampleDispatch(u64 hash, u64 permutation, const void* info) {
        translate::TranslatedProgram program;
        translate::DescribeLayerProgram(info, program);
        const auto& cs = awaiting_item->registers;
        Executor::Dispatch dispatch;
        dispatch.stage.program = &program;
        dispatch.stage.permutation = permutation;
        dispatch.groups = awaiting_groups;
        dispatch.lds_bytes = ((cs[0x13] >> 15) & 0x1FF) * 128 * 4; // COMPUTE_PGM_RSRC2.LDS_SIZE
        if (dispatch.groups[0] * u64{dispatch.groups[1]} * dispatch.groups[2] == 0) {
            ++dispatch_results["skip: no workgroups"];
            return;
        }
        SyncInputs(dispatch.stage);
        mirror->Flush();
        std::vector<Executor::Output> outputs;
        const std::string result = executor->Run(dispatch, outputs);
        if (!result.empty()) {
            ++dispatch_results[result.substr(0, result.find(" 0x"))]; // without addresses
            return;
        }
        if (outputs.empty()) {
            ++dispatch_results["ran, writes no buffer"];
            return;
        }
        // Run again: a result that changes from one run to the next depends on the order the
        // workgroups run in (atomic counters, appends): compared with the layer, it differs
        // without being wrong.
        std::vector<Executor::Output> again;
        pending_order_dependent = false;
        if (executor->Run(dispatch, again).empty() && again.size() == outputs.size()) {
            for (size_t k = 0; k < outputs.size(); ++k) {
                pending_order_dependent |= again[k].bytes != outputs[k].bytes;
            }
        }
        pending_dispatch = true;
        pending_is_draw = false;
        pending_hash = hash;
        pending_outputs = std::move(outputs);
        // What game memory holds before the layer runs it (to count what the run changes).
        pending_before.clear();
        for (const auto& output : pending_outputs) {
            std::vector<u8>& before = pending_before.emplace_back(output.size, 0);
            if (const u8* game = hle::kernel::BackingAddress(output.address)) {
                std::memcpy(before.data(), game,
                            std::min(output.size, hle::kernel::ClampToMapped(output.address,
                                                                             output.size)));
            }
        }
    }

    // N4b: the layer has run the dispatch sampled last: its results into game memory, compared
    // with the native run's.
    void CompareDispatch() {
        pending_dispatch = false;
        u64 different = 0, changed = 0, image_outputs = 0;
        for (size_t k = 0; k < pending_outputs.size(); ++k) {
            const auto& output = pending_outputs[k];
            if (output.stencil) {
                std::vector<u8> layer(output.size, 0);
                std::string why;
                if (gpu::ReadLayerStencil(output.binding, layer.data(), why)) {
                    for (u64 i = 0; i < output.size; ++i) {
                        different += output.bytes[i] != layer[i];
                        changed += layer[i] != output.before[i];
                    }
                }
                ++image_outputs;
                continue;
            }
            if (output.image) {
                // The layer's image after its run, against the native one, row by row.
                std::vector<u8> layer(output.size, 0);
                std::string why;
                const u32 levels = gpu::ReadLayerImage(output.binding, false, layer.data(), why);
                output.binding.ForEachRow(levels, [&](u64 offset, u64 size) {
                    for (u64 i = offset; i < offset + size && i < output.size; ++i) {
                        different += output.bytes[i] != layer[i];
                        changed += layer[i] != output.before[i];
                    }
                });
                ++image_outputs;
                continue;
            }
            gpu::SyncGuestRange(output.address, output.size);
            const u8* game = hle::kernel::BackingAddress(output.address);
            const u64 size = game ? std::min(output.size, hle::kernel::ClampToMapped(
                                                              output.address, output.size))
                                  : 0;
            for (u64 i = 0; i < size; ++i) {
                different += output.bytes[i] != game[i];
                changed += game[i] != pending_before[k][i];
            }
        }
        if (changed == 0) {
            ++dispatch_results[different ? "different (the layer's run changed nothing)"
                                          : "same, but the layer's run changed nothing"];
            return;
        }
        if (pending_is_draw) {
            // Draws are deterministic (primitive order): any difference is a difference.
            ++draw_results[different ? "different" : changed ? "same" : "same, but the layer's draw changed nothing"];
            if (different) {
                auto& diff = draw_different_programs[pending_hash];
                ++diff.first;
                diff.second = std::max(diff.second, different);
            } else if (changed) {
                ++draw_same_programs[pending_hash];
            }
            return;
        }
        if (image_outputs) {
            if (different && pending_order_dependent) {
                ++dispatch_results["with images: different, order-dependent"];
                ++dispatch_order_programs[pending_hash];
                return;
            }
            ++dispatch_results[different ? "with images: different" : "with images: same"];
            if (different) {
                ++dispatch_image_different_programs[pending_hash];
            }
            if (different || !changed) {
                return;
            }
        }
        if (different && pending_order_dependent) {
            ++dispatch_results["different, order-dependent (two native runs differ too)"];
            ++dispatch_order_programs[pending_hash];
            return;
        }
        if (different == 0) {
            ++dispatch_results["same"];
            ++dispatch_same_programs[pending_hash];
        } else {
            ++dispatch_results["different"];
            auto& diff = dispatch_different_programs[pending_hash];
            ++diff.first;
            diff.second = std::max(diff.second, different);
        }
    }

    // A draw or dispatch the layer ran without choosing a pipeline: what kind (draws: CB mode and
    // primitive type; dispatches: the program).
    void NoPipeline() {
        ++stats.no_pipeline;
        const u64 key = awaiting_draw ? (u64{1} << 63) | (u64{awaiting_mode} << 32) | awaiting_primitive
                                      : awaiting_programs[Compute];
        ++stats.no_pipeline_kinds[key];
    }

    // The layer chose the pipeline of the draw or dispatch compared last.
    void OnLayerPipeline(const u64* layer, const u32* const* layer_flats,
                         const u32* layer_flat_dwords, const u64* permutations,
                         const void* const* infos) {
        std::scoped_lock lock{mutex};
        // N4a: each new program permutation: its SPIR-V from the layer's shader cache, made into
        // a module on the native device (the native renderer runs the layer's own shaders).
        if (images_cache) {
            for (u32 stage = 0; stage < 7; ++stage) {
                if (layer[stage] && modules_seen.insert(permutations[stage]).second) {
                    NewModule(layer[stage], permutations[stage]);
                }
            }
        }
        if (!awaiting_pipeline) {
            return;
        }
        // N4b: now and then, the dispatch whose pipeline the layer just chose runs natively.
        if (executor && !run_native && !awaiting_draw && awaiting_opcode == op::DispatchDirect &&
            layer[Compute] && ++dispatches_since_sample >= 499 &&
            Clock::now() - last_sample > std::chrono::milliseconds(50)) {
            dispatches_since_sample = 0;
            last_sample = Clock::now();
            SampleDispatch(layer[Compute], permutations[Compute], infos[Compute]);
        }
        if (run_native) {
            RecordNative(layer, permutations, infos);
            awaiting_pipeline = false;
            return;
        }
        // N4d (SOTC_NATIVE_STATE=1): the fixed function state of every draw, as the executor
        // will need it, timed, and the distinct pipelines it makes.
        if (measure_state && awaiting_draw && layer[Vertex] && !layer[Geometry] && !layer[Hull] &&
            !layer[Local] && !layer[Export]) {
            MeasureState(permutations, infos);
        }
        // N4c: and now and then a direct draw of a vertex + pixel shader pipeline.
        const bool direct_draw = awaiting_opcode == op::DrawIndex2 ||
                                 awaiting_opcode == op::DrawIndexOffset2 ||
                                 awaiting_opcode == op::DrawIndexAuto ||
                                 awaiting_opcode == op::DrawIndirect ||
                                 awaiting_opcode == op::DrawIndexIndirect;
        if (executor && awaiting_draw && direct_draw && layer[Vertex] && !layer[Geometry] &&
            !layer[Hull] && !layer[Local] && !layer[Export] && ++draws_since_sample >= 997 &&
            Clock::now() - last_sample > std::chrono::milliseconds(50)) {
            draws_since_sample = 0;
            last_sample = Clock::now();
            SampleDraw(permutations, infos);
        }
        awaiting_pipeline = false;
        // The flattened user data: what the frontend read at submission against what the layer
        // read when it got to the draw.
        for (u32 stage = 0; stage < 7; ++stage) {
            if (!layer[stage] || layer[stage] != awaiting_programs[stage]) {
                continue;
            }
            if (const auto& guess = awaiting_speculative[stage]; !guess.empty()) {
                const u32 n = std::min<u32>(static_cast<u32>(guess.size()), layer_flat_dwords[stage]);
                ++(std::equal(guess.begin(), guess.begin() + n, layer_flats[stage])
                       ? stats.speculative_same
                       : stats.speculative_different);
            }
            const auto& mine = awaiting_item->flats[stage];
            if (mine.empty()) {
                ++stats.flats_unknown; // not resolved yet (or the program was not registered)
                continue;
            }
            const u32 count = std::min<u32>(static_cast<u32>(mine.size()), layer_flat_dwords[stage]);
            if (mine.size() != layer_flat_dwords[stage]) {
                ++stats.flats_size_different;
            }
            u32 first = count;
            for (u32 i = 0; i < count; ++i) {
                if (mine[i] != layer_flats[stage][i]) {
                    first = i;
                    break;
                }
            }
            if (first == count) {
                ++stats.flats_same;
                continue;
            }
            ++stats.flats_different;
            // Read again now, with the same user data: the same as the layer means game memory
            // changed after the submission; still different, the layer's value is not what
            // memory holds (GPU-written data the layer patches in on the GPU).
            if (const auto it = walkers.find(layer[stage]); it != walkers.end()) {
                std::vector<u32> now(mine.size(), 0);
                std::memcpy(now.data(), mine.data(), 16 * sizeof(u32));
                if (it->second.walker &&
                    !GuardedWalk(it->second.walker, mine.data(), now.data(), read_log.data())) {
                    ++stats.walk_faults;
                }
                ++(now[first] == layer_flats[stage][first] ? stats.flats_changed_after
                                                           : stats.flats_not_memory);
                ++(awaiting_after_wait ? stats.flats_different_after_wait
                                       : stats.flats_different_no_wait);
            }
            auto& diff = stats.flat_differences[layer[stage]];
            if (diff.count++ == 0) {
                diff.opcode = first; // the first dword that differed
                diff.mine = mine[first];
                diff.layer = layer_flats[stage][first];
            }
        }
        bool same = true;
        for (u32 stage = 0; stage < 7; ++stage) {
            if (awaiting_programs[stage] != layer[stage]) {
                same = false;
                auto& diff = stats.program_differences[stage];
                if (diff.count++ == 0) {
                    diff.mine = awaiting_programs[stage];
                    diff.layer = layer[stage];
                }
            }
        }
        ++(same ? stats.programs_same : stats.programs_different);
    }

private:
    // Reads one command buffer (and the indirect buffers it calls) as the layer's command
    // processor does (AmdGpu::Liverpool::ProcessGraphics / ProcessCompute).
    void Run(u32 qid, const u32* data, u32 dwords, u32 depth) {
        if (depth > 4) {
            ++stats.deep_ib;
            return;
        }
        const u32* at = data;
        const u32* const end = data + dwords;
        while (at < end) {
            const u32 header = *at;
            const u32 type = header >> 30;
            if (type == 2) { // padding
                ++at;
                continue;
            }
            if (type != 3) {
                ++stats.bad_type;
                return;
            }
            const u32 body_words = ((header >> 16) & 0x3FFF) + 1;
            const u32 opcode = (header >> 8) & 0xFF;
            const u32* body = at + 1;
            ++stats.packets;
            ++stats.opcodes[opcode];
            const u32 payload = body_words - 1; // after a SET_*'s register offset
            switch (opcode) {
            case op::SetContextReg:
                SetRegs(ContextBase + (body[0] & 0xFFFF), body + 1, payload);
                break;
            case op::SetConfigReg:
                SetRegs(ConfigBase + (body[0] & 0xFFFF), body + 1, payload);
                break;
            case op::SetUconfigReg:
                SetRegs(UconfigBase + (body[0] & 0xFFFF), body + 1, payload);
                break;
            case op::SetShReg: {
                const u32 offset = body[0] & 0xFFFF;
                if (offset >= ComputeShOffset &&
                    offset <= ComputeShOffset + indices.compute_words) {
                    // The queue's compute registers (the layer: mapped_queues[qid].cs_state).
                    auto& cs = compute[qid];
                    const u32 first = offset - ComputeShOffset;
                    const u32 count = std::min<u32>(payload, cs.size() - std::min<u32>(first, cs.size()));
                    std::memcpy(cs.data() + first, body + 1, count * sizeof(u32));
                } else {
                    SetRegs(ShBase + offset, body + 1, payload);
                }
                break;
            }
            case op::ClearState:
                if (qid == 0) {
                    regs = defaults;
                }
                break;
            case op::IndexType:
                regs[indices.index_type] = body[0];
                break;
            case op::IndexBase:
                SetIndexBase(body[0], body[1]);
                break;
            case op::IndexBufferSize:
                regs[indices.num_indices] = body[0];
                break;
            case op::NumInstances:
                regs[indices.num_instances] = body[0];
                break;
            case op::EventWrite:
                if (qid == 0 && (body[0] & 0x3F) == EventSoVgtStreamoutFlush) {
                    regs[indices.strmout_cntl] |= 1; // offset_update_done
                }
                break;
            case op::IndirectBuffer: {
                const u64 address = u64{body[0]} | (u64{body[1] & 0xFFFF} << 32);
                const u32 size = body[2] & 0xFFFFF;
                ++stats.indirect_buffers;
                Run(qid, reinterpret_cast<const u32*>(address), size, depth + 1);
                break;
            }
            case op::CondExec: {
                // Read now, at submission; the layer reads it when it gets there. Counted: a
                // condition written after the submission is not seen here.
                ++stats.cond_execs;
                const u64 address =
                    (u64{body[0] >> 2} << 2) | (u64{body[1] & 0xFFFF} << 32);
                if (*reinterpret_cast<const bool*>(address) == false) {
                    ++stats.cond_skips;
                    at += body_words + 1 + (body[2] & 0x3FFF);
                    continue;
                }
                break;
            }
            case op::Rewind:
                ++stats.rewinds; // the layer waits for the packet to become valid
                break;
            case op::WaitRegMem: {
                waited = true;
                Wait& wait = waits[qid];
                ++wait.id;
                wait.function = body[0] & 7;
                wait.memory = ((body[0] >> 4) & 1) != 0;
                wait.address = (u64{body[2]} << 32) | (body[1] & ~3u);
                wait.ref = body[3];
                wait.mask = body[4];
                wait.gpu_label = gpu_labels.contains(wait.address);
                break;
            }
            // Labels the command processor writes (N2c statistics: waits on them depend on the
            // GPU's progress, not the CPU's).
            case op::EventWriteEop:
                gpu_labels.insert((u64{body[2] & 0xFFFF} << 32) | (body[1] & ~3u));
                break;
            case op::EventWriteEos:
                gpu_labels.insert((u64{body[2] & 0xFFFF} << 32) | (body[1] & ~3u));
                break;
            case op::ReleaseMem:
                gpu_labels.insert((u64{body[3] & 0xFFFF} << 32) | (body[2] & ~3u));
                break;
            case op::WriteData:
                gpu_labels.insert((u64{body[2]} << 32) | (body[1] & ~3u));
                break;
            case op::DispatchDirect:
                Expect(qid, at, opcode, false);
                if (compute[qid].size() >= 4) {
                    compute[qid][0] = body[3]; // dispatch_initiator
                    compute[qid][1] = body[0]; // dim_x
                    compute[qid][2] = body[1];
                    compute[qid][3] = body[2];
                }
                break;
            case op::DispatchIndirect:
                Expect(qid, at, opcode, false);
                break;
            case op::DrawIndex2:
                Expect(qid, at, opcode, true);
                regs[indices.max_index_size] = body[0];
                SetIndexBase(body[1], body[2]);
                regs[indices.num_indices] = body[3];
                regs[indices.draw_initiator] = body[4];
                break;
            case op::DrawIndexOffset2:
                Expect(qid, at, opcode, true);
                regs[indices.max_index_size] = body[0];
                regs[indices.num_indices] = body[2];
                regs[indices.draw_initiator] = body[3];
                break;
            case op::DrawIndexAuto:
                Expect(qid, at, opcode, true);
                regs[indices.num_indices] = body[0];
                regs[indices.draw_initiator] = body[1];
                break;
            default:
                if (IsDraw(opcode)) {
                    Expect(qid, at, opcode, true);
                }
                break;
            }
            at += body_words + 1;
        }
    }

public:
    // N2c: the resolver thread. Per queue, in order: an item whose wait is not known to be
    // satisfied waits for it (its label in game memory, read through the backing mapping), then
    // its memory reads are made.
    void StartResolver() {
        resolver_on = true;
        resolver = std::jthread([this](std::stop_token stop) {
            std::unique_lock lock{mutex};
            while (!stop.stop_requested()) {
                bool progress = false, blocked = false;
                for (u32 qid = 0; qid < NumQueues; ++qid) {
                    auto& queue = resolve_queues[qid];
                    while (!queue.empty()) {
                        Expected& item = *queue.front();
                        if (item.wait.id > satisfied[qid]) {
                            if (!WaitSatisfied(item.wait)) {
                                blocked = true;
                                break;
                            }
                            satisfied[qid] = item.wait.id;
                        }
                        Flatten(item);
                        item.resolved = true;
                        item.resolved_at = Clock::now();
                        ++stats.resolved_later;
                        queue.pop_front();
                        progress = true;
                    }
                }
                if (!progress) {
                    // Labels are polled (the GPU layer or the game writes them).
                    if (blocked) {
                        lock.unlock();
                        std::this_thread::sleep_for(std::chrono::microseconds(20));
                        lock.lock();
                    } else {
                        resolver_cv.wait(lock, stop, [&] {
                            return std::ranges::any_of(resolve_queues,
                                                       [](const auto& q) { return !q.empty(); });
                        });
                    }
                }
            }
        });
    }

    bool WaitSatisfied(const Wait& wait) {
        if (!wait.memory) {
            ++stats.waits_on_registers;
            return true;
        }
        const u8* label = hle::kernel::BackingAddress(wait.address);
        if (!label) {
            return true;
        }
        u32 value;
        std::memcpy(&value, label, sizeof(value));
        value &= wait.mask;
        switch (wait.function) {
        case 0:
            return true;
        case 1:
            return value < wait.ref;
        case 2:
            return value <= wait.ref;
        case 3:
            return value == wait.ref;
        case 4:
            return value != wait.ref;
        case 5:
            return value >= wait.ref;
        case 6:
            return value > wait.ref;
        default:
            return true;
        }
    }

    // A program the layer compiled or loaded (its thread): its SRT walker.
    void OnLayerProgram(u64 hash, const void* walker, u32 flat_dwords, const void* info) {
        std::scoped_lock lock{mutex};
        walkers[hash] = {reinterpret_cast<Walker>(const_cast<void*>(walker)), flat_dwords, info};
    }

private:
    // The flattened user data of each stage, now (at submission): the 16 user data registers,
    // then what the program's SRT walker reads from game memory (through the mirror).
    void Flatten(Expected& item) {
        for (u32 stage = 0; stage < 7; ++stage) {
            const u64 hash = item.programs[stage];
            if (!hash) {
                continue;
            }
            const auto it = walkers.find(hash);
            if (it == walkers.end()) {
                continue;
            }
            const u32* user_data = item.user_data[stage].data();
            auto& flat = item.flats[stage];
            flat.assign(std::max<u32>(it->second.flat_dwords, 16), 0);
            std::memcpy(flat.data(), user_data, 16 * sizeof(u32));
            if (it->second.walker &&
                !GuardedWalk(it->second.walker, user_data, flat.data(), read_log.data())) {
                ++stats.walk_faults;
                flat.clear(); // unknown: compared as not resolved
                continue;
            }
            flat.resize(it->second.flat_dwords);
            // N3a: the game memory the item's buffers cover (its working set).
            if (it->second.info) {
                buffers.clear();
                gpu::ListProgramBuffers(it->second.info, flat.data(),
                                        static_cast<u32>(flat.size()), buffers);
                for (const auto& range : buffers) {
                    NoteBuffer(range);
                }
                // N3c: the images (T#s).
                images.clear();
                translate::ListProgramImages(it->second.info, flat.data(),
                                             static_cast<u32>(flat.size()), images);
                for (const auto& ref : images) {
                    NoteImage(ref);
                }
            }
        }
    }

    // N3c-2: makes the images seen for the first time since the last report on the native
    // device, filled from the (flushed) mirror, and compares each with the GPU layer's own copy.
    // Images that hold GPU writes in the layer are skipped (the mirror has game memory only).
    // Packet observer context (gpu::ReadLayerImage); waits for both GPUs.
    void CheckNewImages() {
        mirror->Flush();
        vk::Device& device = *vk::Device::Get();
        std::vector<u8> layer;
        for (const auto& binding : pending_images) {
            ImageCache::Entry* entry = images_cache->Get(binding);
            vk::HostBuffer readback;
            if (!entry || !device.CreateHostBuffer(binding.guest_size, readback)) {
                ++images_failed;
                ++image_failures[entry ? "no readback buffer" : "not created"];
                continue;
            }
            // The image's memory, like a buffer's: copied again until the layer tracks it.
            mirror->NoteUse(binding.address, binding.guest_size);
            mirror->Flush();
            // Made from the mirror, then compared with the layer's copy; when they differ, once
            // more (flush, upload, read both again): an image the CPU rewrites all the time
            // (video frames) changes between the two reads.
            u32 outcome = 0; // 0 same, 1 different, 2 GPU-written, 3 not in the layer, 4 failed
            u64 rows = 0, rows_different = 0;
            for (u32 attempt = 0; attempt < 2; ++attempt) {
                if (attempt) {
                    mirror->Flush();
                }
                std::memset(readback.data, 0, binding.guest_size);
                bool recorded = false;
                device.Run([&](VkCommandBuffer cmd) {
                    recorded = images_cache->RecordUpload(cmd, *entry);
                    if (recorded) {
                        images_cache->RecordReadback(cmd, *entry, readback);
                    }
                });
                images_cache->Release();
                if (!recorded) {
                    ++image_failures[images_cache->last_failure];
                    outcome = 4;
                    break;
                }
                layer.assign(binding.guest_size, 0);
                std::string why;
                if (gpu::ReadLayerImage(binding, true, layer.data(), why) > 0) {
                    outcome = 2;
                    break;
                }
                const u32 levels = gpu::ReadLayerImage(binding, false, layer.data(), why);
                if (levels == 0) {
                    outcome = 3;
                    break;
                }
                rows = rows_different = 0;
                binding.ForEachRow(levels, [&](u64 offset, u64 size) {
                    ++rows;
                    rows_different +=
                        std::memcmp(readback.data + offset, layer.data() + offset, size) != 0;
                });
                outcome = rows_different ? 1 : 0;
                if (outcome == 0) {
                    images_changing += attempt; // same on the second try
                    break;
                }
            }
            device.Destroy(readback);
            switch (outcome) {
            case 0:
                ++images_same;
                break;
            case 1:
                if (images_different++ == 0) {
                    images_first_different = binding.address;
                }
                {
                    // Is the mirror (what the native image was made from) game memory? Then the
                    // native image is right and the layer's copy is behind.
                    std::vector<u64> pages;
                    for (u64 page = binding.address & ~u64{0xFFF};
                         page < binding.address + binding.guest_size; page += 0x1000) {
                        pages.push_back(page);
                    }
                    const auto check = mirror->Verify(pages);
                    ++(check.different ? images_mirror_stale : images_layer_behind);
                }
                if (images_different <= 8) {
                    LOG_INFO("Native", "images: different twice: {:#x} {}x{}x{} format {} tile {} "
                                       "levels {} layers {}: {}/{} rows; layer: {}",
                             binding.address, binding.extent[0], binding.extent[1],
                             binding.extent[2], binding.vk_format, binding.tile_mode,
                             binding.levels, binding.layers, rows_different, rows,
                             gpu::DescribeLayerImages(binding));
                }
                break;
            case 2:
                ++images_gpu_written;
                break;
            case 3:
                ++images_no_layer;
                break;
            default:
                ++images_failed;
                break;
            }
        }
        pending_images.clear();
    }

    // N3c statistics: image bindings and the distinct images they are (address, size, format),
    // described once per T# (DescribeImage builds the layout and detiling parameters).
    void NoteImage(const translate::ImageRef& ref) {
        ++stats.image_bindings;
        ImageKey key{ref.sharp, ref.resource};
        auto it = described.find(key);
        if (it == described.end()) {
            ++stats.images_described;
            translate::ImageBinding binding;
            translate::DescribeImage(ref, binding);
            it = described.emplace(key, std::move(binding)).first;
        }
        const auto& image = it->second;
        const u64 identity = image.address ^ (u64{image.guest_size} << 40) ^ (u64{image.vk_format} << 20);
        if (seen_images.insert(identity).second) {
            ++stats.distinct_images;
            stats.distinct_image_bytes += image.guest_size;
            stats.distinct_tiled += image.tiled;
            stats.distinct_no_detiler += image.tiled && !image.tiling_spirv;
            stats.distinct_storage += image.storage;
            stats.distinct_block += image.block;
            stats.distinct_depth += image.depth_image;
            // N3c-2: new images are made on the native device and checked at the next report.
            if (images_cache && pending_images.size() < 64) {
                pending_images.push_back(image);
            }
        }
        if (mirror) {
            // The image's memory is used: copied again until the layer tracks it (as buffers).
            // Once per T# description (NoteUse is per page: too slow for every binding).
            if (it->second.guest_size && !noted_images.contains(&it->second)) {
                noted_images.insert(&it->second);
                mirror->NoteUse(image.address, image.guest_size);
            }
        }
    }

    // N3a statistics: buffer bindings, bytes, and the distinct 64 KiB pages they cover (the
    // native memory mirror's granularity), read and written.
    void NoteBuffer(const gpu::BufferRange& range) {
        ++stats.buffer_bindings;
        stats.buffer_bytes += range.size;
        if (range.size == 0) {
            return;
        }
        const u64 first = range.address >> 16;
        const u64 last = (range.address + range.size - 1) >> 16;
        if (mirror && last - first <= 4096) {
            mirror->NoteUse(range.address, range.size);
            // At use: every 2048th binding, the mirror is flushed (as the native renderer will
            // before the work runs) and the binding's first page compared with game memory.
            if ((stats.buffer_bindings & 2047) == 0) {
                mirror->Flush();
                const u64 page = range.address & ~u64{0xFFF};
                const auto check = mirror->Verify({&page, 1});
                stats.use_checked += check.checked;
                stats.use_different += check.different;
                stats.use_layer_gpu += check.layer_gpu;
                if (check.different && !stats.use_first_different) {
                    stats.use_first_different = page;
                }
            }
        }
        if (last - first > 4096) {
            ++stats.huge_buffers; // > 256 MiB: counted, not walked
            if (range.size > stats.largest_size) {
                stats.largest_size = range.size;
                stats.largest_address = range.address;
            }
            return;
        }
        for (u64 page = first; page <= last; ++page) {
            stats.pages_read.insert(page);
            if (range.written) {
                stats.pages_written.insert(page);
            }
        }
    }

    // The programs a draw or dispatch runs, by hardware stage, chosen as the GPU layer chooses
    // them (PipelineCache::RefreshGraphicsStages): the pixel shader, then the stages
    // VGT_SHADER_STAGES_EN turns on.
    std::array<u64, 7> Programs(u32 qid, bool draw) {
        std::array<u64, 7> hashes{};
        if (!draw) {
            const auto& cs = compute[qid];
            if (cs.size() > ComputeProgramWord + 1) {
                hashes[Compute] = ProgramHash(cs[ComputeProgramWord], cs[ComputeProgramWord + 1]);
            }
            return hashes;
        }
        auto program = [&](Stage stage) {
            const u32 index = indices.programs[stage];
            hashes[stage] = ProgramHash(regs[index], regs[index + 1]);
        };
        program(Fragment);
        switch (regs[indices.stage_enable]) {
        case StagesEsGs:
            program(Export);
            program(Geometry);
            break;
        case StagesLsHs:
            program(Hull);
            program(Vertex);
            program(Local);
            break;
        default:
            program(Vertex);
            break;
        }
        return hashes;
    }

    // The program hash (the OrbShdr footer's shader_hash) of the code SPI_SHADER_PGM_LO/HI point
    // to, read through the backing mapping as the GPU layer reads it (AmdGpu::GetParams). The
    // footer's place is kept per address and checked again on each use (code can be replaced).
    u64 ProgramHash(u32 lo, u32 hi) {
        const u64 address = (u64{lo} | (u64{hi & 0xFF} << 32)) << 8;
        if (address == 0) {
            return 0;
        }
        const u8* code = hle::kernel::BackingAddress(address);
        if (!code) {
            ++stats.bad_program;
            return 0;
        }
        static constexpr char Signature[] = {'O', 'r', 'b', 'S', 'h', 'd', 'r'};
        auto hash_at = [&](u32 word) -> u64 {
            const u8* footer = code + u64{word} * 4;
            if (std::memcmp(footer, Signature, sizeof(Signature)) != 0) {
                return 0;
            }
            u64 hash;
            std::memcpy(&hash, footer + 16, sizeof(hash)); // BinaryInfo::shader_hash
            return hash;
        };
        if (const auto it = footers.find(address); it != footers.end()) {
            if (const u64 hash = hash_at(it->second)) {
                return hash;
            }
        }
        ++stats.program_scans;
        const u64 limit = hle::kernel::ClampToMapped(address, 0x4000 * 4) / 4;
        for (u32 word = 0; word + 8 <= limit; ++word) {
            if (code[u64{word} * 4] == 'O') {
                if (const u64 hash = hash_at(word)) {
                    footers[address] = word;
                    return hash;
                }
            }
        }
        ++stats.bad_program;
        return 0;
    }

    void SetRegs(u32 first, const u32* values, u32 count) {
        if (first >= NumRegs) {
            ++stats.bad_register;
            return;
        }
        count = std::min(count, NumRegs - first);
        std::memcpy(regs.data() + first, values, count * sizeof(u32));
    }

    // The layer keeps the index buffer base as {base_addr_hi : 8, base_addr_lo} (two words).
    void SetIndexBase(u32 lo, u32 hi) {
        u32& hi_word = regs[indices.index_base];
        hi_word = (hi_word & ~0xFFu) | (hi & 0xFF);
        regs[indices.index_base + 1] = lo;
    }

    // Records the registers a draw or dispatch sees, for the comparison with the layer.
    void Expect(u32 qid, const u32* packet, u32 opcode, bool draw) {
        if (!validate) {
            ++(draw ? stats.draws : stats.dispatches);
            return;
        }
        auto shared = std::make_shared<Expected>();
        Expected& item = *shared;
        item.packet = packet;
        item.opcode = opcode;
        item.programs = Programs(qid, draw);
        item.after_wait = waited;
        item.draw = draw;
        item.submitted = Clock::now();
        for (u32 stage = 0; stage < 7; ++stage) {
            if (item.programs[stage]) {
                const u32* user_data = draw ? regs.data() + indices.programs[stage] + 4
                                            : compute[qid].data() + ComputeUserDataWord;
                std::memcpy(item.user_data[stage].data(), user_data, 16 * sizeof(u32));
            }
        }
        item.wait = waits[qid];
        // Resolved now unless a wait before it is not known to be satisfied yet (or items
        // before it on the queue still wait): then the resolver thread does it, in order.
        if (resolve_queues[qid].empty() &&
            (item.wait.id == 0 || item.wait.id <= satisfied[qid] || !resolver_on)) {
            Flatten(item);
            item.resolved = true;
            item.resolved_at = item.submitted;
            ++stats.resolved_at_submission;
        } else {
            if (item.wait.gpu_label) {
                Expected copy;
                copy.programs = item.programs;
                copy.user_data = item.user_data;
                Flatten(copy);
                item.speculative = std::move(copy.flats);
            }
            resolve_queues[qid].push_back(shared);
            resolver_cv.notify_one();
        }
        if (draw) {
            item.registers.reserve(0x700);
            for (const auto& range : DrawRanges) {
                item.registers.insert(item.registers.end(), regs.begin() + range.first,
                                      regs.begin() + range.first + range.count);
            }
            for (const u32 index : draw_values) {
                item.registers.push_back(regs[index]);
            }
            ++stats.draws;
        } else {
            item.registers = compute[qid];
            ++stats.dispatches;
        }
        auto& pending = expected[qid];
        pending.push_back(std::move(shared));
        if (pending.size() > 200000) { // the layer stopped consuming: keep memory bounded
            pending.pop_front();
            ++stats.dropped;
        }
    }

    void Compare(const Expected& item, bool draw) {
        bool same = true;
        auto note = [&](u32 index, u32 mine, u32 layer) {
            same = false;
            auto& diff = stats.differences[index];
            if (diff.count++ == 0) {
                diff.mine = mine;
                diff.layer = layer;
                diff.opcode = item.opcode;
            }
        };
        if (draw) {
            const u32* layer = gpu::RegisterFile();
            size_t at = 0;
            for (const auto& range : DrawRanges) {
                for (u32 i = 0; i < range.count; ++i, ++at) {
                    const u32 index = range.first + i;
                    if (item.registers[at] != layer[index]) {
                        note(index, item.registers[at], layer[index]);
                    }
                }
            }
            for (const u32 index : draw_values) {
                if (item.registers[at] != layer[index]) {
                    note(index, item.registers[at], layer[index]);
                }
                ++at;
            }
            ++(same ? stats.draws_same : stats.draws_different);
        } else {
            for (u32 i = 0; i < item.registers.size(); ++i) {
                const u32 index = ShBase + ComputeShOffset + i;
                const u32 layer = gpu::ReadComputeRegister(index);
                if (item.registers[i] != layer) {
                    note(index, item.registers[i], layer);
                }
            }
            ++(same ? stats.dispatches_same : stats.dispatches_different);
        }
    }

    void Report() {
        // Called for every item: the clock is read once every 64 calls.
        if ((++report_tick & 63) != 0) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now - stats.last_report < std::chrono::seconds(5)) {
            return;
        }
        const double seconds = std::chrono::duration<double>(now - stats.last_report).count();
        stats.last_report = now;
        LOG_INFO("Native",
                 "frontend: {} submits, {} packets, decode {:.2f} ms/s; draws {} (layer: {} same, "
                 "{} different), dispatches {} ({} same, {} different); frontend only {}, layer "
                 "only {}; ib {}, cond_exec {} ({} skipped), rewind {}, dropped {}, bad {}/{}/{}",
                 stats.submits, stats.packets, stats.decode_ns / 1e6 / seconds, stats.draws,
                 stats.draws_same, stats.draws_different, stats.dispatches, stats.dispatches_same,
                 stats.dispatches_different, stats.frontend_only, stats.layer_only,
                 stats.indirect_buffers, stats.cond_execs, stats.cond_skips, stats.rewinds,
                 stats.dropped, stats.bad_type, stats.bad_queue, stats.bad_register);
        LOG_INFO("Native",
                 "frontend: programs {} same, {} different, {} without a pipeline in the layer; "
                 "{} footer scans, {} not found",
                 stats.programs_same, stats.programs_different, stats.no_pipeline,
                 stats.program_scans, stats.bad_program);
        LOG_INFO("Native", "frontend: flattened user data {} same, {} different ({} memory changed "
                           "after the submission, {} the layer's is not memory's), {} not known "
                           "yet, {} of another size",
                 stats.flats_same, stats.flats_different, stats.flats_changed_after,
                 stats.flats_not_memory, stats.flats_unknown, stats.flats_size_different);
        LOG_INFO("Native", "frontend:   different after a WAIT_REG_MEM in the submission: {}, "
                           "without: {}; waits {}",
                 stats.flats_different_after_wait, stats.flats_different_no_wait,
                 stats.opcodes[op::WaitRegMem]);
        LOG_INFO("Native",
                 "frontend: resolved at submission {}, after a wait {}, not yet when the layer got "
                 "there {} ({} on labels the GPU writes, {} on others); resolved {:.0f} us after "
                 "submission and {:.0f} us before the layer on average; register waits {}",
                 stats.resolved_at_submission, stats.resolved_later, stats.unresolved_at_layer,
                 stats.unresolved_gpu_label, stats.unresolved_cpu_label,
                 stats.timed ? stats.resolve_us / stats.timed : 0.0,
                 stats.timed ? stats.lead_us / stats.timed : 0.0, stats.waits_on_registers);
        LOG_INFO("Native", "frontend: after GPU label waits, read at submission anyway: {} same as "
                           "the layer, {} different; SRT walks that faulted {}",
                 stats.speculative_same, stats.speculative_different, stats.walk_faults);
        LOG_INFO("Native", "frontend: buffers: {} bindings, {:.1f} GB bound; {} distinct 64 KiB pages "
                           "({} MiB), {} written ({} MiB); {} over 256 MiB",
                 stats.buffer_bindings, stats.buffer_bytes / 1e9, stats.pages_read.size(),
                 stats.pages_read.size() / 16, stats.pages_written.size(),
                 stats.pages_written.size() / 16, stats.huge_buffers);
        {
            u64 mapped = 0, gpu_types = 0;
            for (const auto& [start, end] : hle::kernel::MappedRanges()) {
                mapped += end - start;
            }
            (void)gpu_types;
            // The largest V# ranges seen (huge buffers: what do they cover?).
            LOG_INFO("Native", "frontend: game memory mapped {:.2f} GiB; largest buffer {:#x}+{:#x}",
                     mapped / double(1ull << 30), stats.largest_address, stats.largest_size);
        }
        {
            std::vector<std::pair<u64, Difference>> flat_top(stats.flat_differences.begin(),
                                                             stats.flat_differences.end());
            std::ranges::sort(flat_top, [](const auto& a, const auto& b) {
                return a.second.count > b.second.count;
            });
            for (size_t i = 0; i < flat_top.size() && i < 10; ++i) {
                const auto& [hash, diff] = flat_top[i];
                LOG_INFO("Native", "frontend:   program {:#018x}: {} different (first at dword {}: "
                                   "frontend {:#010x}, layer {:#010x})",
                         hash, diff.count, diff.opcode, diff.mine, diff.layer);
            }
        }
        for (const auto& [key, count] : stats.no_pipeline_kinds) {
            if (key >> 63) {
                LOG_INFO("Native", "frontend:   no pipeline: {} draws, CB mode {}, primitive {:#x}",
                         count, (key >> 32) & 7, key & 0xFFFFFFFF);
            } else {
                LOG_INFO("Native", "frontend:   no pipeline: {} dispatches of {:#018x}", count, key);
            }
        }
        for (u32 stage = 0; stage < 7; ++stage) {
            const auto& diff = stats.program_differences[stage];
            if (diff.count) {
                LOG_INFO("Native", "frontend:   stage {}: {} different (first: frontend {:#018x}, "
                                   "layer {:#018x})",
                         stage, diff.count, diff.mine, diff.layer);
            }
        }
        LOG_INFO("Native",
                 "frontend: images: {} bindings, {} T#s described; {} distinct images ({:.0f} MiB) "
                 "since start: {} tiled ({} without a detiler), {} block-compressed, {} storage, "
                 "{} depth",
                 stats.image_bindings, stats.images_described, seen_images.size(),
                 (total_image_bytes += stats.distinct_image_bytes) / double(1 << 20), total_tiled += stats.distinct_tiled,
                 total_no_detiler += stats.distinct_no_detiler, total_block += stats.distinct_block,
                 total_storage += stats.distinct_storage, total_depth += stats.distinct_depth);
        if (mirror && images_cache && !pending_images.empty() && !run_native) {
            CheckNewImages(); // validation: not while recording continuously (it frees uploads)
        }
        if (executor) {
            u64 runs = 0;
            for (const auto& [what, count] : dispatch_results) {
                runs += count;
            }
            LOG_INFO("Native", "dispatches run natively: {} sampled, {} programs the same as the "
                               "layer, {} programs different, {} order-dependent",
                     runs, dispatch_same_programs.size(), dispatch_different_programs.size(),
                     dispatch_order_programs.size());
            for (const auto& [what, count] : dispatch_results) {
                LOG_INFO("Native", "dispatches:   {} {}", count, what);
            }
            for (const auto& [hash, count] : dispatch_image_different_programs) {
                LOG_INFO("Native", "dispatches:   image output different: {:#018x} ({} times)",
                         hash, count);
            }
            u32 shown = 0;
            for (const auto& [hash, diff] : dispatch_different_programs) {
                if (shown++ < 8) {
                    LOG_INFO("Native", "dispatches:   different: {:#018x} ({} times, up to {} bytes)",
                             hash, diff.first, diff.second);
                }
            }
        }
        if (run_native && executor) {
            executor->SubmitBatch();
            const auto& c = executor->counters;
            LOG_INFO("Native",
                     "run: {} items recorded natively, {:.2f} us an item ({:.2f} us of it "
                     "describing), {:.1f} ms/s; {} batches, {} pipelines made, {} uploads, {} "
                     "waits for the GPU; {} render passes in all, {} ended by cache syncs",
                     stats.run_items,
                     stats.run_items ? stats.run_ns / 1e3 / stats.run_items : 0.0,
                     stats.run_items ? stats.run_describe_ns / 1e3 / stats.run_items : 0.0,
                     stats.run_ns / 1e6 / seconds, c.batches, c.pipelines_made, c.uploads,
                     c.waits, c.passes, stats.pass_breaks);
            for (const auto& [what, count] : run_results) {
                LOG_INFO("Native", "run:   {} {}", count, what);
            }
            run_results.clear();
        }
        if (measure_state && stats.state_draws) {
            LOG_INFO("Native",
                     "state: {} draws ({} from the cache), {} skipped; key {:.2f} us, state {:.2f} "
                     "us a draw ({:.1f} ms/s); {} distinct pipelines in 5 s, {} since start",
                     stats.state_draws, stats.state_hits, stats.state_skipped,
                     stats.state_read_ns / 1e3 / stats.state_draws,
                     stats.state_ns / 1e3 / stats.state_draws,
                     (stats.state_ns + stats.state_read_ns) / 1e6 / seconds,
                     frame_pipelines.size(), all_pipelines.size());
            frame_pipelines.clear();
        }
        if (executor) {
            u64 runs = 0;
            for (const auto& [what, count] : draw_results) {
                runs += count;
            }
            LOG_INFO("Native", "draws run natively: {} sampled, {} shader pairs the same as the "
                               "layer, {} different",
                     runs, draw_same_programs.size(), draw_different_programs.size());
            for (const auto& [what, count] : draw_results) {
                LOG_INFO("Native", "draws:   {} {}", count, what);
            }
            u32 shown = 0;
            for (const auto& [hash, diff] : draw_different_programs) {
                if (shown++ < 8) {
                    LOG_INFO("Native", "draws:   different: vs {:#010x} ps {:#010x} ({} times, up "
                                       "to {} bytes)",
                             hash >> 32, hash & 0xFFFFFFFF, diff.first, diff.second);
                }
            }
        }
        if (images_cache) {
            LOG_INFO("Native", "modules: {} on the native device ({:.1f} MiB of SPIR-V), {} not in "
                               "the layer's shader cache, {} failed",
                     native_modules.size(), modules_bytes / double(1 << 20), modules_missing,
                     modules_failed);
            LOG_INFO("Native",
                     "images: {} on the native device ({:.0f} MiB); checked against the layer: {} "
                     "same ({} only on the second try), {} different (first {:#x}), {} hold GPU "
                     "writes (skipped), {} not in the layer, {} not made",
                     images_cache->Images(), images_cache->Bytes() / double(1 << 20), images_same,
                     images_changing,
                     images_different, images_first_different, images_gpu_written,
                     images_no_layer, images_failed);
            LOG_INFO("Native", "images:   of the different: mirror = game memory (the layer's copy "
                               "is behind) {}, mirror stale {}",
                     images_layer_behind, images_mirror_stale);
            for (const auto& [why, count] : image_failures) {
                LOG_INFO("Native", "images:   not made: {} ({})", count, why);
            }
        }
        if (mirror) {
            LOG_INFO("Native", "mirror at use: {} pages compared, {} different (first {:#x}), {} "
                               "written by the layer's GPU",
                     stats.use_checked, stats.use_different, stats.use_first_different,
                     stats.use_layer_gpu);
        }
        if (mirror) {
            // N3b: bring the mirror up to date, then compare a sample of the pages the items
            // used with game memory.
            const auto flush_start = Clock::now();
            const u64 flushed = mirror->Flush();
            const double flush_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - flush_start).count();
            LOG_INFO("Native", "mirror: {:.2f} GiB, flushed {:.1f} MiB in {:.1f} ms",
                     mirror->Size() / double(1ull << 30), flushed / double(1 << 20), flush_ms);
        }
        // The registers that differed most since the last report.
        std::vector<std::pair<u32, Difference>> top(stats.differences.begin(),
                                                    stats.differences.end());
        std::ranges::sort(top, [](const auto& a, const auto& b) { return a.second.count > b.second.count; });
        for (size_t i = 0; i < top.size() && i < 12; ++i) {
            const auto& [index, diff] = top[i];
            LOG_INFO("Native", "frontend:   register {:#06x}: {} different (first at opcode {:#x}: "
                               "frontend {:#010x}, layer {:#010x})",
                     index, diff.count, diff.opcode, diff.mine, diff.layer);
        }
        stats = Stats{};
        stats.last_report = now;
    }

    struct Difference {
        u64 count = 0;
        u64 mine = 0, layer = 0;
        u32 opcode = 0;
    };
    struct Stats {
        u64 submits = 0, packets = 0, decode_ns = 0;
        u64 draws = 0, dispatches = 0, draws_same = 0, draws_different = 0;
        u64 dispatches_same = 0, dispatches_different = 0;
        u64 frontend_only = 0, layer_only = 0, dropped = 0;
        u64 indirect_buffers = 0, cond_execs = 0, cond_skips = 0, rewinds = 0, deep_ib = 0;
        u64 bad_type = 0, bad_queue = 0, bad_register = 0, bad_program = 0, program_scans = 0;
        u64 programs_same = 0, programs_different = 0, no_pipeline = 0;
        std::array<Difference, 7> program_differences{};
        std::map<u64, u64> no_pipeline_kinds;
        u64 flats_same = 0, flats_different = 0, flats_unknown = 0, flats_size_different = 0;
        u64 flats_changed_after = 0, flats_not_memory = 0;
        u64 flats_different_after_wait = 0, flats_different_no_wait = 0;
        u64 resolved_at_submission = 0, resolved_later = 0, unresolved_at_layer = 0, timed = 0;
        u64 waits_on_registers = 0, unresolved_gpu_label = 0, unresolved_cpu_label = 0;
        u64 speculative_same = 0, speculative_different = 0, walk_faults = 0;
        u64 state_draws = 0, state_skipped = 0, state_ns = 0, state_read_ns = 0, state_hits = 0;
        u64 run_items = 0, run_ns = 0, run_describe_ns = 0;
        u64 pass_breaks = 0; // render passes ended by the game's cache syncs
        double lead_us = 0, resolve_us = 0;
        u64 buffer_bindings = 0, buffer_bytes = 0, huge_buffers = 0;
        u64 largest_size = 0, largest_address = 0;
        u64 use_checked = 0, use_different = 0, use_layer_gpu = 0, use_first_different = 0;
        u64 image_bindings = 0, images_described = 0;
        u64 distinct_images = 0, distinct_image_bytes = 0, distinct_tiled = 0, distinct_no_detiler = 0,
            distinct_storage = 0, distinct_block = 0, distinct_depth = 0;
        std::unordered_set<u64> pages_read, pages_written;
        std::map<u64, Difference> flat_differences; // by program
        std::array<u64, 256> opcodes{};
        std::map<u32, Difference> differences;
        std::chrono::steady_clock::time_point last_report = std::chrono::steady_clock::now();
    };

public:
    bool validate = true; // SOTC_NATIVE=shadow (else decode only: SOTC_NATIVE=frontend)
    MemoryMirror* mirror = nullptr; // N3b (shadow)
    Executor* executor = nullptr;   // N4b (shadow)
    bool measure_state = false;     // N4d (SOTC_NATIVE_STATE=1)
    bool run_native = false;        // N4d-3 (SOTC_NATIVE_RUN=1)
    ImageCache* images_cache = nullptr; // N3c (shadow)

private:
    std::mutex mutex;
    std::vector<u32> regs;                 // the graphics register file
    std::vector<u32> defaults;             // as CLEAR_STATE leaves it
    std::vector<std::vector<u32>> compute; // per queue: COMPUTE_* from 0x2E00
    gpu::DrawRegisterIndices indices{};
    std::array<u32, 8> draw_values{};
    std::array<std::deque<std::shared_ptr<Expected>>, NumQueues> expected;
    // N2c: per queue, the last wait read, the last wait known satisfied, and the items waiting
    // for the resolver (in order).
    std::array<Wait, NumQueues> waits{};
    std::unordered_set<u64> gpu_labels; // addresses command packets write
    std::array<u64, NumQueues> satisfied{};
    std::array<std::deque<std::shared_ptr<Expected>>, NumQueues> resolve_queues;
    std::condition_variable_any resolver_cv;
    bool resolver_on = false;
    std::jthread resolver;
    std::unordered_map<u64, u32> footers; // program address -> OrbShdr footer (words)
    // The layer's SRT walkers (Shader::PFN_SrtWalker), by program hash.
    using Walker = u64* (*)(const u32* user_data, u32* flat, u64* read_log);
    struct ProgramWalker {
        Walker walker;
        u32 flat_dwords;
        const void* info; // the layer's Shader::Info (gpu::ListProgramBuffers)
    };
    std::unordered_map<u64, ProgramWalker> walkers;
    std::vector<u64> read_log = std::vector<u64>(1 << 16); // the walker's (unused here)
    std::vector<gpu::BufferRange> buffers; // ListProgramBuffers' output (scratch)
    std::vector<translate::ImageRef> images; // ListProgramImages' output (scratch)
    // N3c: descriptions by T# (and resource: the view depends on how the shader uses it).
    struct ImageKey {
        std::array<u32, 8> sharp;
        const void* resource;
        bool operator==(const ImageKey&) const = default;
    };
    struct ImageKeyHash {
        size_t operator()(const ImageKey& key) const {
            u64 hash = reinterpret_cast<u64>(key.resource);
            for (const u32 word : key.sharp) {
                hash = (hash ^ word) * 0x100000001B3ull;
            }
            return hash;
        }
    };
    std::unordered_map<ImageKey, translate::ImageBinding, ImageKeyHash> described;
    std::unordered_set<u64> seen_images; // identities of the distinct images (since start)
    std::vector<translate::ImageBinding> pending_images; // N3c-2: new, to make and check
    std::unordered_set<const translate::ImageBinding*> noted_images; // NoteUse'd descriptions
    // N4a: the layer's shader modules made on the native device, by permutation hash.
    std::unordered_set<u64> modules_seen;
    // N4b: sampled dispatches run natively and compared with the layer's.
    u32 awaiting_opcode = 0;
    // The item the layer is about to run (its registers: the compute ones for a dispatch).
    std::shared_ptr<const Expected> awaiting_item;
    u64 compare_tick = 0, report_tick = 0;
    std::array<u32, 3> awaiting_groups{};
    u32 dispatches_since_sample = 0;
    Clock::time_point last_sample{};
    bool pending_dispatch = false;
    u64 pending_hash = 0;
    std::vector<Executor::Output> pending_outputs;
    std::vector<std::vector<u8>> pending_before;
    std::map<std::string, u64> dispatch_results;
    std::map<u64, u64> dispatch_same_programs;
    std::map<u64, u64> dispatch_order_programs;
    std::map<u64, u64> dispatch_image_different_programs;
    // N4c: sampled draws.
    const u32* awaiting_packet = nullptr;
    bool pending_is_draw = false;
    u32 draws_since_sample = 0;
    // N4d: the state measurement.
    translate::DrawState state_scratch;
    std::unordered_set<u64> frame_pipelines, all_pipelines;
    std::unordered_map<u64, translate::TranslatedDraw> state_cache; // by register key
public:
    // SOTC_NATIVE_SKIP=<hash,hash...>: programs the continuous recording leaves out (diagnostics:
    // shaders that wait on the GPU for values the native renderer does not write yet).
    std::unordered_set<u64> skip_programs;
private:
    // Transparent: counted by string_view, no string made per item (Tally).
    std::map<std::string, u64, std::less<>> run_results;
    // RecordNative's descriptions, kept from item to item (their vectors keep their storage).
    struct {
        translate::TranslatedProgram vs, ps;
        translate::TranslatedDraw draw;
    } run_scratch;
    void Tally(std::string_view what) {
        auto it = run_results.find(what);
        if (it == run_results.end()) {
            it = run_results.emplace(std::string{what}, 0).first;
        }
        ++it->second;
    }
    std::map<std::string, u64> draw_results;
    std::map<u64, u64> draw_same_programs;
    std::map<u64, std::pair<u64, u64>> draw_different_programs;
    bool pending_order_dependent = false;
    std::map<u64, std::pair<u64, u64>> dispatch_different_programs; // count, most bytes differing
    std::unordered_map<u64, VkShaderModule> native_modules;
    u64 modules_missing = 0, modules_failed = 0, modules_bytes = 0;
    u64 images_same = 0, images_different = 0, images_gpu_written = 0, images_no_layer = 0,
        images_failed = 0, images_first_different = 0, images_changing = 0;
    u64 images_mirror_stale = 0, images_layer_behind = 0; // of the different ones
    std::map<std::string, u64> image_failures;
    u64 total_image_bytes = 0, total_tiled = 0, total_no_detiler = 0, total_block = 0,
        total_storage = 0, total_depth = 0;
    std::array<std::vector<u32>, 7> awaiting_speculative;
    bool awaiting_pipeline = false;       // OnLayerPipeline compares awaiting_programs
    bool awaiting_draw = false;
    bool awaiting_after_wait = false;
    bool waited = false; // the submission being read had a WAIT_REG_MEM so far
    u32 awaiting_mode = 0, awaiting_primitive = 0;
    std::array<u64, 7> awaiting_programs{};
    Stats stats;
};

Frontend* g_frontend = nullptr;


} // namespace

void InstallFrontend() {
    // SOTC_NATIVE=shadow: decode and compare with the layer; SOTC_NATIVE=frontend: decode only
    // (its cost, reported from the submitting threads).
    const char* mode = std::getenv("SOTC_NATIVE");
    const std::string name = mode ? mode : "";
    if (name != "shadow" && name != "frontend") {
        return;
    }
    g_frontend = new Frontend{};
    g_frontend->validate = name == "shadow";
    g_frontend->measure_state = std::getenv("SOTC_NATIVE_STATE") != nullptr;
    g_frontend->run_native = std::getenv("SOTC_NATIVE_RUN") != nullptr;
    if (const char* list = std::getenv("SOTC_NATIVE_SKIP")) {
        for (char* end = nullptr;; list = end + (*end == ',')) {
            const u64 hash = std::strtoull(list, &end, 16);
            if (end == list) {
                break;
            }
            g_frontend->skip_programs.insert(hash);
        }
    }
    crash::AddAccessFaultHandler(WalkFaultHandler, 1000); // after the GPU layer's own
    if (g_frontend->validate) {
        g_frontend->StartResolver();
        // N3b: the memory mirror, kept up to date by the layer's write tracking.
        if (vk::Device* device = vk::Device::Get()) {
            g_frontend->mirror = MemoryMirror::Create(*device);
            if (g_frontend->mirror) {
                g_frontend->images_cache = new ImageCache{*device, *g_frontend->mirror};
                g_frontend->executor =
                    new Executor{*device, *g_frontend->mirror, *g_frontend->images_cache};
                g_frontend->executor->before_submit = [] { g_frontend->mirror->Flush(); };
                const char* run = std::getenv("SOTC_NATIVE_RUN");
                g_frontend->executor->record_only = run && std::string{run} == "record";
                g_frontend->executor->synchronous = run && std::string{run} == "sync";
                if (const char* passes = std::getenv("SOTC_NATIVE_PASSES")) {
                    g_frontend->executor->merge_passes = std::string{passes} != "0";
                }
                gpu::SetCpuWriteObserver([](std::uint64_t address, std::uint64_t size) {
                    g_frontend->mirror->NoteCpuWrite(address, size);
                });
                // What the layer writes into game memory itself (readbacks, labels): in the
                // native renderer the GPU writes the mirror directly; here it is copied in.
                gpu::SetLayerWriteObserver([](std::uint64_t address, std::uint64_t size) {
                    g_frontend->mirror->NoteCpuWrite(address, size);
                });
            }
        }
    }
    gpu::SetSubmitObserver([](u32 queue, u32 vqid, const u32* dcb, u32 dcb_dwords, const u32*,
                              u32) { g_frontend->Submit(queue, vqid, dcb, dcb_dwords); });
    if (g_frontend->validate) {
        gpu::SetPacketObserver([](const u32* packet, u32, u32 queue) {
            g_frontend->OnLayerPacket(packet, queue);
        });
        gpu::SetPipelineObserver([](const std::uint64_t* hashes, const std::uint32_t* const* flats,
                                    const std::uint32_t* flat_dwords,
                                    const std::uint64_t* permutations, const void* const* infos) {
            g_frontend->OnLayerPipeline(hashes, flats, flat_dwords, permutations, infos);
        });
        gpu::SetProgramObserver([](std::uint64_t hash, const void* walker, std::uint32_t dwords,
                                   const void* info) {
            g_frontend->OnLayerProgram(hash, walker, dwords, info);
        });
    }
}

} // namespace render::native
