//===- ThrustRewrite.h - Rewrite Thrust cuda_cub wrappers for non-GPU -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef ENZYMEXLA_PASSES_THRUST_REWRITE_H
#define ENZYMEXLA_PASSES_THRUST_REWRITE_H

namespace llvm {
class Module;
} // namespace llvm

namespace mlir {
namespace enzyme {

// Rewrites Thrust `cuda_cub` host-side algorithm wrappers in `module` (the
// combined host+device LLVM IR module) before MLIR raising when targeting
// non-CUDA/ROCm backends (CPU, XLA, TPU).
//
// Thrust's `cuda_cub` implementations invoke CUB device kernels using raw CUDA
// driver/runtime primitives (e.g. dynamic shared memory, occupancy queries,
// temporary device allocations, and multi-pass CUB kernels) that do not raise
// cleanly to non-GPU targets. This pass demangles `thrust::...::cuda_cub`
// functions in `module` and replaces the following wrappers:
//   - `reduce_n_impl`: when the demangled binary op is `plus` (`std::plus`,
//     `cuda::std::plus`, or `thrust::plus`), parameter 1 is a non-byval
//     pointer to a recognized scalar type, parameter 2 is an integer count
//     (`<= 64` bits), and the return/init type is a byte-sized scalar integer
//     (`i8`/`i16`/`i32`/`i64`) or `float`/`double`, replaces the CUB reduction
//     wrapper with a portable 1D synthetic reduction kernel
//     (`reactant$__thrust_reduce_kernel_<id>`) using atomic add/fadd launched
//     via `__mlir_cuda_caller_phase3`, plus standard
//     `cudaMalloc`/`cudaMemcpy`/`cudaFree` for the scalar output (returning
//     `init` directly when `num_items <= 0` and trapping on grid overflow).
//     Unsupported `reduce_n_impl` instantiations are replaced with a trap stub.
//   - `count`, `smart_sort`, `inplace_partition`: replaced with a trap stub
//     (`llvm.trap` + `unreachable`) so unreachable CUB kernels in the same
//     translation unit (e.g. non-default benchmark variants) can be stripped by
//     GlobalDCE before MLIR import while any reachable call fails loudly at
//     runtime instead of silently producing wrong results.
//
// When any Thrust wrapper is rewritten, runs LLVM's `GlobalDCEPass` on `module`
// to strip now-unreachable CUB device kernels before MLIR import.
void rewriteThrustForNonGpuBackends(llvm::Module &module);

} // namespace enzyme
} // namespace mlir

#endif // ENZYMEXLA_PASSES_THRUST_REWRITE_H
