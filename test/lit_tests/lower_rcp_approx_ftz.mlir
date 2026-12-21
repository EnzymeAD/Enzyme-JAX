// RUN: enzymexlamlir-opt %s --convert-polygeist-to-llvm='backend=cuda' --split-input-file | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt %s --convert-polygeist-to-llvm='backend=cpu' --split-input-file | FileCheck %s --check-prefix=CPU

// In a CUDA GPU module, enzymexla.math.rcp_approx_ftz lowers back to the
// intrinsic it was raised from. Elsewhere, and for types without such an
// intrinsic, the flushing of subnormals is spelled out around a division.

module attributes {gpu.container_module} {
  gpu.module @kernels {
    // CUDA-LABEL: llvm.func @rcp_f32
    // CUDA: nvvm.rcp.approx.ftz.f %arg0 : f32
    // CUDA-NOT: llvm.fdiv
    // CPU-LABEL: llvm.func @rcp_f32
    // CPU-NOT: nvvm.rcp.approx.ftz.f
    // CPU: llvm.fdiv
    func.func @rcp_f32(%x: f32) -> f32 {
      %r = enzymexla.math.rcp_approx_ftz %x : f32
      return %r : f32
    }

    // The NVVM dialect has no op for the f64 form of the intrinsic.
    // CUDA-LABEL: llvm.func @rcp_f64
    // CUDA: llvm.call_intrinsic "llvm.nvvm.rcp.approx.ftz.d"(%arg0) : (f64) -> f64
    // CUDA-NOT: llvm.fdiv
    // CPU-LABEL: llvm.func @rcp_f64
    // CPU-NOT: llvm.nvvm.rcp.approx.ftz.d
    // CPU: llvm.fdiv
    func.func @rcp_f64(%x: f64) -> f64 {
      %r = enzymexla.math.rcp_approx_ftz %x : f64
      return %r : f64
    }

    // CUDA-LABEL: llvm.func @rcp_f16
    // CUDA-NOT: nvvm.rcp
    // CUDA: llvm.fdiv
    func.func @rcp_f16(%x: f16) -> f16 {
      %r = enzymexla.math.rcp_approx_ftz %x : f16
      return %r : f16
    }
  }
}

// -----

// CPU-LABEL: llvm.func @rcp_host
// CPU-DAG:     %[[ZERO:.+]] = llvm.mlir.constant(0.000000e+00 : f32) : f32
// CPU-DAG:     %[[MIN:.+]] = llvm.mlir.constant(1.17549435E-38 : f32) : f32
// CPU-DAG:     %[[ONE:.+]] = llvm.mlir.constant(1.000000e+00 : f32) : f32
// CPU:         %[[ABS:.+]] = llvm.intr.fabs(%arg0) : (f32) -> f32
// CPU-NEXT:    %[[SMALL:.+]] = llvm.fcmp "olt" %[[ABS]], %[[MIN]] : f32
// CPU-NEXT:    %[[SZ:.+]] = llvm.intr.copysign(%[[ZERO]], %arg0) : (f32, f32) -> f32
// CPU-NEXT:    %[[IN:.+]] = llvm.select %[[SMALL]], %[[SZ]], %arg0 : i1, f32
// CPU-NEXT:    %[[DIV:.+]] = llvm.fdiv %[[ONE]], %[[IN]] fastmath<afn> : f32
// CPU-NEXT:    %[[ABS2:.+]] = llvm.intr.fabs(%[[DIV]]) : (f32) -> f32
// CPU-NEXT:    %[[SMALL2:.+]] = llvm.fcmp "olt" %[[ABS2]], %[[MIN]] : f32
// CPU-NEXT:    %[[SZ2:.+]] = llvm.intr.copysign(%[[ZERO]], %[[DIV]]) : (f32, f32) -> f32
// CPU-NEXT:    %[[OUT:.+]] = llvm.select %[[SMALL2]], %[[SZ2]], %[[DIV]] : i1, f32
// CPU-NEXT:    llvm.return %[[OUT]] : f32
func.func @rcp_host(%x: f32) -> f32 {
  %r = enzymexla.math.rcp_approx_ftz %x : f32
  return %r : f32
}
