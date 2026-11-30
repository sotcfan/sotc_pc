// SPDX-FileCopyrightText: Copyright 2026 sotcport
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include "common/types.h"

namespace AmdGpu {

// sotcport: diagnostic hook called for every PM4 packet the command processor executes,
// with the packet's address in game memory and its size in dwords (header included). Used by
// the game's renderer recorder (src/diag/gnm_recorder.cpp) to check that every command the GPU
// runs was written by a known function. Set once before the GPU starts; null = off.
enum class PacketQueue : u32 { Graphics, Constant, Compute };
using PacketObserver = void (*)(const u32* packet, u32 dwords, PacketQueue queue);
inline PacketObserver g_packet_observer = nullptr;

// sotcport: called for every submission on the submitting thread, before the command processor
// gets it: the graphics queue (`dcb` + the constant engine's `ccb`, vqid 0) or a compute queue
// (`dcb` only, the Gnm virtual queue id). The native renderer's frontend (src/render/native).
using SubmitObserver = void (*)(PacketQueue queue, u32 vqid, const u32* dcb, u32 dcb_dwords,
                                const u32* ccb, u32 ccb_dwords);
inline SubmitObserver g_submit_observer = nullptr;

// sotcport: called when the command processor has chosen the pipeline of the draw or dispatch
// whose packet the packet observer saw last (same thread): the program hash (the OrbShdr
// footer's) of each hardware stage it uses (by Shader::HwStage: Fragment, Vertex, Geometry,
// Export, Hull, Local, Compute; 0 = not used). Validation of the native renderer.
// Also each stage's flattened user data as the command processor computed it for this draw
// (Shader::Info::FlatUserData: the user data registers, then what the SRT walk read).
// `permutations`: each stage's permutation hash (what LoadLayerSpirv takes).
// `infos`: each stage's Shader::Info (render::translate::DescribeLayerProgram).
using PipelineObserver = void (*)(const u64* program_hashes, const u32* const* flats,
                                  const u32* flat_dwords, const u64* permutations,
                                  const void* const* infos);
inline PipelineObserver g_pipeline_observer = nullptr;

// sotcport: called when the command processor gets a program it did not have (its thread): the
// program's SRT walker (Shader::PFN_SrtWalker, null when it reads no SRT), the size of its
// flattened user data in dwords and its Shader::Info (kept as long as the layer runs).
// Validation of the native renderer.
using ProgramObserver = void (*)(u64 hash, const void* walker, u32 flat_dwords,
                                 const void* info);
inline ProgramObserver g_program_observer = nullptr;

// sotcport: called when the GPU layer learns that the CPU wrote [address, address + size) of
// memory it tracks (a write fault or a write tracking scan), before it invalidates its copies.
// The native renderer's memory mirror (shadow mode).
using CpuWriteObserver = void (*)(u64 address, u64 size);
inline CpuWriteObserver g_cpu_write_observer = nullptr;
// sotcport: called when the GPU layer itself writes game memory through the backing mapping
// (readbacks of GPU data, labels, results computed on the CPU), which write tracking never sees.
inline CpuWriteObserver g_backing_write_observer = nullptr;

} // namespace AmdGpu
