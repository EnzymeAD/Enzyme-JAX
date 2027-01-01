// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(libdevice-funcs-raise,lower-kernel{backend=cpu},canonicalize,lower-enzymexla-math{backend=cpu},lower-affine,convert-scf-to-cf,convert-polygeist-to-llvm{backend=cpu preserve-xla-funcs=true})" | FileCheck %s --check-prefixes=CHECK,CPU
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(libdevice-funcs-raise,lower-kernel,canonicalize,lower-enzymexla-math{backend=cuda},convert-polygeist-to-llvm{backend=cuda preserve-xla-funcs=true})" | FileCheck %s --check-prefixes=CHECK,CUDA
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(libdevice-funcs-raise,lower-kernel,canonicalize,lower-enzymexla-math{backend=rocm},convert-polygeist-to-llvm{backend=rocm preserve-xla-funcs=true})" | FileCheck %s --check-prefixes=CHECK,ROCM

// A kernel that calls hypot and is not raised to StableHLO lowers to LLVM.

module {
  llvm.func @__nv_hypot(f64, f64) -> f64
  llvm.func internal ptx_kernelcc @kern(%arg0: !llvm.ptr<1>) {
    %tid = nvvm.read.ptx.sreg.tid.x : i32
    %i = llvm.zext %tid : i32 to i64
    %p = llvm.getelementptr inbounds %arg0[%i] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f64
    %x = llvm.load %p : !llvm.ptr<1> -> f64
    %y = llvm.mlir.constant(4.0 : f64) : f64
    %r = llvm.call @__nv_hypot(%x, %y) : (f64, f64) -> f64
    llvm.store %r, %p : f64, !llvm.ptr<1>
    llvm.return
  }
  func.func @main(%arg0: tensor<64xf64>) -> tensor<64xf64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c64 = stablehlo.constant dense<64> : tensor<i64>
    %0 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c64, %c1, %c1) shmem=%c0 (%arg0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xf64>) -> tensor<64xf64>
    return %0 : tensor<64xf64>
  }
}

// CHECK-NOT: enzymexla.math.hypot
// CPU:       llvm.func @kern$par0
// CPU:       llvm.intr.sqrt(%{{.+}}) : (f64) -> f64
// CUDA:      gpu.module
// CUDA:      llvm.call @__nv_sqrt(%{{.+}}) : (f64) -> f64
// ROCM:      gpu.module
// ROCM:      llvm.intr.sqrt(%{{.+}}) : (f64) -> f64
// CHECK-NOT: enzymexla.math.hypot
