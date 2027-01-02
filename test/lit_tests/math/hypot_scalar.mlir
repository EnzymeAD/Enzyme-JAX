// RUN: enzymexlamlir-opt %s --lower-enzymexla-math | FileCheck %s --check-prefix=MATH
// RUN: enzymexlamlir-opt %s --convert-polygeist-to-llvm="backend=cpu" | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt %s --convert-polygeist-to-llvm="backend=cuda" | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt %s --convert-polygeist-to-llvm="backend=rocm" | FileCheck %s --check-prefix=ROCM

// Scalar and vector enzymexla.math.hypot are left untouched by
// --lower-enzymexla-math (which only lowers tensor operands to StableHLO) and
// lowered in --convert-polygeist-to-llvm:
// - Host / CPU / vectors: branchless 3-regime power-of-two scaling in LLVM.
// - CUDA gpu.module: libdevice __nv_hypotf / __nv_hypot.
// - ROCm gpu.module: OCML __ocml_hypot_f{16,32,64}.

module attributes {gpu.container_module} {
  func.func @host_hypot_f32(%x: f32, %y: f32) -> f32 {
    %r = enzymexla.math.hypot %x, %y : (f32, f32) -> f32
    return %r : f32
  }

  func.func @host_hypot_f64(%x: f64, %y: f64) -> f64 {
    %r = enzymexla.math.hypot %x, %y : (f64, f64) -> f64
    return %r : f64
  }

  func.func @host_hypot_vec(%x: vector<4xf32>, %y: vector<4xf32>) -> vector<4xf32> {
    %r = enzymexla.math.hypot %x, %y : (vector<4xf32>, vector<4xf32>) -> vector<4xf32>
    return %r : vector<4xf32>
  }

  gpu.module @kernels {
    func.func @dev_hypot_f64(%x: f64, %y: f64) -> (f64, f64) {
      %r0 = enzymexla.math.hypot %x, %y : (f64, f64) -> f64
      %r1 = enzymexla.math.hypot %y, %x : (f64, f64) -> f64
      return %r0, %r1 : f64, f64
    }

    func.func @dev_hypot_f32(%x: f32, %y: f32) -> f32 {
      %r = enzymexla.math.hypot %x, %y : (f32, f32) -> f32
      return %r : f32
    }

    func.func @dev_hypot_f16(%x: f16, %y: f16) -> f16 {
      %r = enzymexla.math.hypot %x, %y : (f16, f16) -> f16
      return %r : f16
    }

    func.func @dev_hypot_bf16(%x: bf16, %y: bf16) -> bf16 {
      %r = enzymexla.math.hypot %x, %y : (bf16, bf16) -> bf16
      return %r : bf16
    }

    func.func @dev_hypot_vec(%x: vector<4xf32>, %y: vector<4xf32>) -> vector<4xf32> {
      %r = enzymexla.math.hypot %x, %y : (vector<4xf32>, vector<4xf32>) -> vector<4xf32>
      return %r : vector<4xf32>
    }
  }
}

// --lower-enzymexla-math leaves scalar and vector hypot intact.
// MATH-LABEL: func.func @host_hypot_f32
// MATH:         enzymexla.math.hypot %{{.+}}, %{{.+}} : (f32, f32) -> f32
// MATH-LABEL: func.func @host_hypot_f64
// MATH:         enzymexla.math.hypot %{{.+}}, %{{.+}} : (f64, f64) -> f64
// MATH-LABEL: func.func @host_hypot_vec
// MATH:         enzymexla.math.hypot %{{.+}}, %{{.+}} : (vector<4xf32>, vector<4xf32>) -> vector<4xf32>
// MATH-LABEL: gpu.module @kernels
// MATH-LABEL: func.func @dev_hypot_f64
// MATH:         enzymexla.math.hypot %{{.+}}, %{{.+}} : (f64, f64) -> f64

// CPU lowering: branchless 3-regime pow2 scaling with fmuladd + sqrt, no fdiv or maximum.
// CPU-LABEL: llvm.func @host_hypot_f32(%arg0: f32, %arg1: f32) -> f32
// CPU-DAG:     %[[INF:.+]] = llvm.mlir.constant(0x7F800000 : f32) : f32
// CPU-DAG:     %[[ONE:.+]] = llvm.mlir.constant(1.000000e+00 : f32) : f32
// CPU-DAG:     %[[HI:.+]] = llvm.mlir.constant(9.22337203E+18 : f32) : f32
// CPU-DAG:     %[[LO:.+]] = llvm.mlir.constant(1.1920929E-7 : f32) : f32
// CPU-DAG:     %[[INVSCALE:.+]] = llvm.mlir.constant(1.29246971E-26 : f32) : f32
// CPU-DAG:     %[[SCALE:.+]] = llvm.mlir.constant(7.73712524E+25 : f32) : f32
// CPU-NOT:     enzymexla.math.hypot
// CPU-NOT:     llvm.fdiv
// CPU-NOT:     llvm.intr.maximum
// CPU:         %[[AX:.+]] = llvm.intr.fabs(%arg0) : (f32) -> f32
// CPU-NEXT:    %[[AY:.+]] = llvm.intr.fabs(%arg1) : (f32) -> f32
// CPU-NEXT:    %[[GT:.+]] = llvm.fcmp "ogt" %[[AX]], %[[AY]] : f32
// CPU-NEXT:    %[[MAX:.+]] = llvm.select %[[GT]], %[[AX]], %[[AY]] : i1, f32
// CPU-NEXT:    %[[ISBIG:.+]] = llvm.fcmp "oge" %[[MAX]], %[[HI]] : f32
// CPU-NEXT:    %[[ISSMALL:.+]] = llvm.fcmp "ole" %[[MAX]], %[[LO]] : f32
// CPU-NEXT:    %[[S0:.+]] = llvm.select %[[ISSMALL]], %[[SCALE]], %[[ONE]] : i1, f32
// CPU-NEXT:    %[[S:.+]] = llvm.select %[[ISBIG]], %[[INVSCALE]], %[[S0]] : i1, f32
// CPU-NEXT:    %[[INVS0:.+]] = llvm.select %[[ISSMALL]], %[[INVSCALE]], %[[ONE]] : i1, f32
// CPU-NEXT:    %[[INVS:.+]] = llvm.select %[[ISBIG]], %[[SCALE]], %[[INVS0]] : i1, f32
// CPU-NEXT:    %[[SX:.+]] = llvm.fmul %[[AX]], %[[S]] : f32
// CPU-NEXT:    %[[SY:.+]] = llvm.fmul %[[AY]], %[[S]] : f32
// CPU-NEXT:    %[[SY2:.+]] = llvm.fmul %[[SY]], %[[SY]] : f32
// CPU-NEXT:    %[[SUMSQ:.+]] = llvm.intr.fmuladd(%[[SX]], %[[SX]], %[[SY2]]) : (f32, f32, f32) -> f32
// CPU-NEXT:    %[[SQRT:.+]] = llvm.intr.sqrt(%[[SUMSQ]]) : (f32) -> f32
// CPU-NEXT:    %[[SCALED:.+]] = llvm.fmul %[[SQRT]], %[[INVS]] : f32
// CPU-NEXT:    %[[XINF:.+]] = llvm.fcmp "oeq" %[[AX]], %[[INF]] : f32
// CPU-NEXT:    %[[YINF:.+]] = llvm.fcmp "oeq" %[[AY]], %[[INF]] : f32
// CPU-NEXT:    %[[ISINF:.+]] = llvm.or %[[XINF]], %[[YINF]] : i1
// CPU-NEXT:    %[[RES:.+]] = llvm.select %[[ISINF]], %[[INF]], %[[SCALED]] : i1, f32
// CPU-NEXT:    llvm.return %[[RES]] : f32

// CPU-LABEL: llvm.func @host_hypot_f64(%arg0: f64, %arg1: f64) -> f64
// CPU-NOT:     llvm.fdiv
// CPU-NOT:     llvm.intr.maximum
// CPU:         llvm.intr.fmuladd(%{{.+}}, %{{.+}}, %{{.+}}) : (f64, f64, f64) -> f64
// CPU-NEXT:    llvm.intr.sqrt(%{{.+}}) : (f64) -> f64

// CPU-LABEL: llvm.func @host_hypot_vec(%arg0: vector<4xf32>, %arg1: vector<4xf32>) -> vector<4xf32>
// CPU-NOT:     llvm.fdiv
// CPU-NOT:     llvm.intr.maximum
// CPU:         llvm.intr.fmuladd(%{{.+}}, %{{.+}}, %{{.+}}) : (vector<4xf32>, vector<4xf32>, vector<4xf32>) -> vector<4xf32>
// CPU-NEXT:    llvm.intr.sqrt(%{{.+}}) : (vector<4xf32>) -> vector<4xf32>

// CUDA lowering: host stays inline; gpu.module calls libdevice __nv_hypot / __nv_hypotf.
// CUDA-LABEL: llvm.func @host_hypot_f32(%arg0: f32, %arg1: f32) -> f32
// CUDA-NOT:     __nv_hypot
// CUDA:         llvm.intr.fmuladd
// CUDA-NEXT:    llvm.intr.sqrt
// CUDA-LABEL: gpu.module @kernels
// CUDA-DAG:     llvm.func @__nv_hypot(f64, f64) -> f64
// CUDA-DAG:     llvm.func @__nv_hypotf(f32, f32) -> f32
// CUDA-LABEL:   llvm.func @dev_hypot_f64(%arg0: f64, %arg1: f64)
// CUDA:           llvm.call @__nv_hypot(%arg0, %arg1) : (f64, f64) -> f64
// CUDA:           llvm.call @__nv_hypot(%arg1, %arg0) : (f64, f64) -> f64
// CUDA-LABEL:   llvm.func @dev_hypot_f32(%arg0: f32, %arg1: f32) -> f32
// CUDA:           %[[R:.+]] = llvm.call @__nv_hypotf(%arg0, %arg1) : (f32, f32) -> f32
// CUDA-NEXT:      llvm.return %[[R]] : f32
// CUDA-LABEL:   llvm.func @dev_hypot_f16(%arg0: f16, %arg1: f16) -> f16
// CUDA:           %[[A:.+]] = llvm.fpext %arg0 : f16 to f32
// CUDA-NEXT:      %[[B:.+]] = llvm.fpext %arg1 : f16 to f32
// CUDA-NEXT:      %[[C:.+]] = llvm.call @__nv_hypotf(%[[A]], %[[B]]) : (f32, f32) -> f32
// CUDA-NEXT:      %[[R:.+]] = llvm.fptrunc %[[C]] : f32 to f16
// CUDA-NEXT:      llvm.return %[[R]] : f16
// CUDA-LABEL:   llvm.func @dev_hypot_bf16(%arg0: bf16, %arg1: bf16) -> bf16
// CUDA:           %[[A:.+]] = llvm.fpext %arg0 : bf16 to f32
// CUDA-NEXT:      %[[B:.+]] = llvm.fpext %arg1 : bf16 to f32
// CUDA-NEXT:      %[[C:.+]] = llvm.call @__nv_hypotf(%[[A]], %[[B]]) : (f32, f32) -> f32
// CUDA-NEXT:      %[[R:.+]] = llvm.fptrunc %[[C]] : f32 to bf16
// CUDA-NEXT:      llvm.return %[[R]] : bf16
// CUDA-LABEL:   llvm.func @dev_hypot_vec(%arg0: vector<4xf32>, %arg1: vector<4xf32>) -> vector<4xf32>
// CUDA-NOT:       __nv_hypot
// CUDA:           llvm.intr.fmuladd(%{{.+}}, %{{.+}}, %{{.+}}) : (vector<4xf32>, vector<4xf32>, vector<4xf32>) -> vector<4xf32>
// CUDA-NEXT:      llvm.intr.sqrt(%{{.+}}) : (vector<4xf32>) -> vector<4xf32>

// ROCm lowering: host stays inline; gpu.module calls OCML __ocml_hypot_f{16,32,64}.
// ROCM-LABEL: llvm.func @host_hypot_f32(%arg0: f32, %arg1: f32) -> f32
// ROCM-NOT:     __ocml_hypot
// ROCM:         llvm.intr.fmuladd
// ROCM-NEXT:    llvm.intr.sqrt
// ROCM-LABEL: gpu.module @kernels
// ROCM-DAG:     llvm.func @__ocml_hypot_f16(f16, f16) -> f16
// ROCM-DAG:     llvm.func @__ocml_hypot_f32(f32, f32) -> f32
// ROCM-DAG:     llvm.func @__ocml_hypot_f64(f64, f64) -> f64
// ROCM-LABEL:   llvm.func @dev_hypot_f64(%arg0: f64, %arg1: f64)
// ROCM:           llvm.call @__ocml_hypot_f64(%arg0, %arg1) : (f64, f64) -> f64
// ROCM:           llvm.call @__ocml_hypot_f64(%arg1, %arg0) : (f64, f64) -> f64
// ROCM-LABEL:   llvm.func @dev_hypot_f32(%arg0: f32, %arg1: f32) -> f32
// ROCM:           %[[R:.+]] = llvm.call @__ocml_hypot_f32(%arg0, %arg1) : (f32, f32) -> f32
// ROCM-NEXT:      llvm.return %[[R]] : f32
// ROCM-LABEL:   llvm.func @dev_hypot_f16(%arg0: f16, %arg1: f16) -> f16
// ROCM:           %[[R:.+]] = llvm.call @__ocml_hypot_f16(%arg0, %arg1) : (f16, f16) -> f16
// ROCM-NEXT:      llvm.return %[[R]] : f16
// ROCM-LABEL:   llvm.func @dev_hypot_bf16(%arg0: bf16, %arg1: bf16) -> bf16
// ROCM:           %[[A:.+]] = llvm.fpext %arg0 : bf16 to f32
// ROCM-NEXT:      %[[B:.+]] = llvm.fpext %arg1 : bf16 to f32
// ROCM-NEXT:      %[[C:.+]] = llvm.call @__ocml_hypot_f32(%[[A]], %[[B]]) : (f32, f32) -> f32
// ROCM-NEXT:      %[[R:.+]] = llvm.fptrunc %[[C]] : f32 to bf16
// ROCM-NEXT:      llvm.return %[[R]] : bf16
// ROCM-LABEL:   llvm.func @dev_hypot_vec(%arg0: vector<4xf32>, %arg1: vector<4xf32>) -> vector<4xf32>
// ROCM-NOT:       __ocml_hypot
// ROCM:           llvm.intr.fmuladd(%{{.+}}, %{{.+}}, %{{.+}}) : (vector<4xf32>, vector<4xf32>, vector<4xf32>) -> vector<4xf32>
// ROCM-NEXT:      llvm.intr.sqrt(%{{.+}}) : (vector<4xf32>) -> vector<4xf32>
