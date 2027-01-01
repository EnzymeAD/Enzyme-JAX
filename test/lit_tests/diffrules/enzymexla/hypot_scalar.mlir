// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops | FileCheck %s --check-prefix=AD
// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --convert-polygeist-to-llvm="backend=cpu" | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --convert-polygeist-to-llvm="backend=cuda" | FileCheck %s --check-prefix=CUDA

// Scalar enzymexla.math.hypot differentiates with arith ops (not StableHLO)
// and lowers cleanly to LLVM on CPU and libdevice on CUDA.

module attributes {gpu.container_module} {
  gpu.module @kernels {
    func.func @hypot_f64(%x: f64, %y: f64) -> f64 {
      %r = enzymexla.math.hypot %x, %y : (f64, f64) -> f64
      return %r : f64
    }

    func.func @rev_f64(%x: f64, %y: f64, %dr: f64) -> (f64, f64, f64) {
      %0:3 = enzyme.autodiff @hypot_f64(%x, %y, %dr) <{
        activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>],
        ret_activity = [#enzyme.activity<enzyme_active>]
      }> : (f64, f64, f64) -> (f64, f64, f64)
      return %0#0, %0#1, %0#2 : f64, f64, f64
    }

    func.func @fwd_f64(%x: f64, %dx: f64, %y: f64, %dy: f64) -> (f64, f64) {
      %0:2 = enzyme.fwddiff @hypot_f64(%x, %dx, %y, %dy) <{
        activity = [#enzyme.activity<enzyme_dup>, #enzyme.activity<enzyme_dup>],
        ret_activity = [#enzyme.activity<enzyme_dup>]
      }> : (f64, f64, f64, f64) -> (f64, f64)
      return %0#0, %0#1 : f64, f64
    }
  }
}

// AD-LABEL: func.func private @diffehypot_f64(%arg0: f64, %arg1: f64, %arg2: f64) -> (f64, f64, f64)
// AD-NOT:     stablehlo.
// AD:         %[[P:.+]] = enzymexla.math.hypot %arg0, %arg1 : (f64, f64) -> f64
// AD:         %[[H0:.+]] = enzymexla.math.hypot %arg0, %arg1 : (f64, f64) -> f64
// AD:         %[[DX0:.+]] = arith.divf %arg0, %[[H0]] {{.*}}: f64
// AD:         %[[DX:.+]] = arith.mulf %arg2, %[[DX0]] {{.*}}: f64
// AD:         %[[H1:.+]] = enzymexla.math.hypot %arg0, %arg1 : (f64, f64) -> f64
// AD:         %[[DY0:.+]] = arith.divf %arg1, %[[H1]] {{.*}}: f64
// AD:         %[[DY:.+]] = arith.mulf %arg2, %[[DY0]] {{.*}}: f64
// AD:         return %[[P]], %[[DX]], %[[DY]] : f64, f64, f64

// AD-LABEL: func.func private @fwddiffehypot_f64(%arg0: f64, %arg1: f64, %arg2: f64, %arg3: f64) -> (f64, f64)
// AD-NOT:     stablehlo.
// AD:         %[[H0:.+]] = enzymexla.math.hypot %arg0, %arg2 : (f64, f64) -> f64
// AD:         %[[DX0:.+]] = arith.divf %arg0, %[[H0]] {{.*}}: f64
// AD:         %[[DX:.+]] = arith.mulf %arg1, %[[DX0]] {{.*}}: f64
// AD:         %[[H1:.+]] = enzymexla.math.hypot %arg0, %arg2 : (f64, f64) -> f64
// AD:         %[[DY0:.+]] = arith.divf %arg2, %[[H1]] {{.*}}: f64
// AD:         %[[DY:.+]] = arith.mulf %arg3, %[[DY0]] {{.*}}: f64
// AD:         %[[DT:.+]] = arith.addf %[[DX]], %[[DY]] {{.*}}: f64
// AD:         %[[P:.+]] = enzymexla.math.hypot %arg0, %arg2 : (f64, f64) -> f64
// AD:         return %[[P]], %[[DT]] : f64, f64

// CPU-LABEL: llvm.func @diffehypot_f64
// CPU-NOT:     enzymexla.math.hypot
// CPU:         llvm.intr.fmuladd
// CPU-NEXT:    llvm.intr.sqrt
// CPU:         llvm.fdiv
// CPU-LABEL: llvm.func @fwddiffehypot_f64
// CPU-NOT:     enzymexla.math.hypot
// CPU:         llvm.intr.fmuladd
// CPU-NEXT:    llvm.intr.sqrt
// CPU:         llvm.fdiv

// CUDA-LABEL: gpu.module @kernels
// CUDA:         llvm.func @__nv_hypot(f64, f64) -> f64
// CUDA-LABEL:   llvm.func @diffehypot_f64
// CUDA-NOT:       enzymexla.math.hypot
// CUDA:           llvm.call @__nv_hypot(%arg0, %arg1) : (f64, f64) -> f64
// CUDA:           llvm.fdiv
// CUDA-LABEL:   llvm.func @fwddiffehypot_f64
// CUDA-NOT:       enzymexla.math.hypot
// CUDA:           llvm.call @__nv_hypot(%arg0, %arg2) : (f64, f64) -> f64
// CUDA:           llvm.fdiv
