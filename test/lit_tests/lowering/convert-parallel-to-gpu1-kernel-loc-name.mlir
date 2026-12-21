// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-parallel-to-gpu1,gpu-kernel-outlining)" | FileCheck %s

// A kernel is named after the kernel the location of its wrapper marks, as a
// PTX identifier, and its adjoint after it with "/adjoint" appended. Kernels
// of the same name are in modules of their own. A kernel without one is named
// after the function it is outlined from.

module {
  func.func @f(%out: memref<?xf64>, %v: f64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
      scf.parallel (%i) = (%c0) to (%c32) step (%c1) {
        memref.store %v, %out[%i] : memref<?xf64>
        scf.reduce
      }
      "enzymexla.polygeist_yield"() : () -> ()
    }) : (index, index, index, index, index, index) -> index loc("other.jl":1:0)
    "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
      scf.parallel (%i) = (%c0) to (%c32) step (%c1) {
        memref.store %v, %out[%i] : memref<?xf64>
        scf.reduce
      }
      "enzymexla.polygeist_yield"() : () -> ()
    }) : (index, index, index, index, index, index) -> index loc(fused<"enzymexla.kernel">["gpu__fill!"("fill.jl":1:0)])
    "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
      scf.parallel (%i) = (%c0) to (%c32) step (%c1) {
        memref.store %v, %out[%i] : memref<?xf64>
        scf.reduce
      }
      "enzymexla.polygeist_yield"() : () -> ()
    }) : (index, index, index, index, index, index) -> index loc("gpu__fill!/adjoint"(fused<"enzymexla.kernel">["gpu__fill!"("fill.jl":1:0)]))
    "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
      scf.parallel (%i) = (%c0) to (%c32) step (%c1) {
        memref.store %v, %out[%i] : memref<?xf64>
        scf.reduce
      }
      "enzymexla.polygeist_yield"() : () -> ()
    }) : (index, index, index, index, index, index) -> index loc(callsite(fused<"enzymexla.kernel">["gpu__fill!"("fill.jl":1:0)] at "main.jl":2:0))
    return
  }
}

// CHECK-LABEL: func.func @f
// CHECK: gpu.launch_func @f_kernel::@f_kernel
// CHECK: gpu.launch_func @gpu__fill_::@gpu__fill_
// CHECK: gpu.launch_func @gpu__fill__adjoint::@gpu__fill__adjoint
// CHECK: gpu.launch_func @{{gpu__fill__[0-9]+}}::@gpu__fill_
// CHECK-DAG: gpu.func @f_kernel(
// CHECK-DAG: gpu.func @gpu__fill_(
// CHECK-DAG: gpu.func @gpu__fill__adjoint(
