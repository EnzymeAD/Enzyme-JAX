// RUN: enzymexlamlir-opt --split-input-file --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cpu blas_int_width=64},enzyme-hlo-opt,lower-affine,convert-scf-to-cf,convert-polygeist-to-llvm{backend=cpu preserve-xla-funcs=true},lower-jit{jit=false},sdy-propagation-pipeline,sdy-close-shardings,symbol-dce)" %s | FileCheck %s --check-prefix=CPU
// RUN: enzymexlamlir-opt --split-input-file --pass-pipeline="builtin.module(lower-enzymexla-lapack{backend=cuda},enzyme-hlo-opt,sdy-propagation-pipeline,sdy-close-shardings)" %s | FileCheck %s --check-prefix=CUDA

// 1D batch sharding (issue #3984): batch dimension sharded across 4 devices.
module {
  sdy.mesh @mesh = <["batch"=4]>
  func.func @main(
      %arg0: tensor<8x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}, {}, {}]>})
      -> (tensor<8x5x5xf64>, tensor<8x5xi32>, tensor<8x5xi32>, tensor<8xi32>) {
    %0:4 = enzymexla.lapack.getrf %arg0
        : (tensor<8x5x5xf64>) -> (tensor<8x5x5xf64>, tensor<8x5xi32>, tensor<8x5xi32>, tensor<8xi32>)
    return %0#0, %0#1, %0#2, %0#3
        : tensor<8x5x5xf64>, tensor<8x5xi32>, tensor<8x5xi32>, tensor<8xi32>
  }
}

// CPU-LABEL: func.func @main
// CPU-SAME: (%arg0: tensor<8x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}, {}, {}]>})
// CPU-SAME: -> (tensor<8x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}, {}, {}]>},
// CPU-SAME: tensor<8x5xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}, {}]>},
// CPU-SAME: tensor<8x5xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}, {}]>},
// CPU-SAME: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}]>})
// CPU-NOT: sdy.reshard
// CPU: stablehlo.custom_call @enzymexla_compile_cpu
// CPU-SAME: mhlo.frontend_attributes = {enzymexla.batched_operands = "2,4,5", enzymexla.num_batch_dims = "1"}
// CPU-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"batch"}, {}, {}]>, <@mesh, [{"batch"}, {}]>, <@mesh, [{"batch"}]>]>
// CPU-NOT: sdy.reshard
// CPU: return

// CUDA-LABEL: func.func @main
// CUDA-SAME: (%arg0: tensor<8x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}, {}, {}]>})
// CUDA-SAME: -> (tensor<8x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}, {}, {}]>},
// CUDA-SAME: tensor<8x5xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}, {}]>},
// CUDA-SAME: tensor<8x5xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}, {}]>},
// CUDA-SAME: tensor<8xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}]>})
// CUDA-NOT: sdy.reshard
// CUDA: stablehlo.custom_call @cusolver_getrf_ffi
// CUDA-SAME: mhlo.frontend_attributes = {num_batch_dims = "1"}
// CUDA-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"batch"}, {}, {}]>, <@mesh, [{"batch"}, {}]>, <@mesh, [{"batch"}]>]>
// CUDA: stablehlo.custom_call @cu_lu_pivots_to_permutation
// CUDA-SAME: mhlo.frontend_attributes = {num_batch_dims = "1"}
// CUDA-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"batch"}, {}]>]>
// CUDA-NOT: sdy.reshard
// CUDA: return

// -----

// Non-batch matrix dimension sharded: must NOT propagate "m" across LAPACK.
module {
  sdy.mesh @mesh = <["m"=4]>
  func.func @main(
      %arg0: tensor<8x8x8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"m"}, {}]>})
      -> (tensor<8x8x8xf64>, tensor<8x8xi32>, tensor<8x8xi32>, tensor<8xi32>) {
    %0:4 = enzymexla.lapack.getrf %arg0
        : (tensor<8x8x8xf64>) -> (tensor<8x8x8xf64>, tensor<8x8xi32>, tensor<8x8xi32>, tensor<8xi32>)
    return %0#0, %0#1, %0#2, %0#3
        : tensor<8x8x8xf64>, tensor<8x8xi32>, tensor<8x8xi32>, tensor<8xi32>
  }
}

// CPU-LABEL: func.func @main
// CPU-SAME: (%arg0: tensor<8x8x8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"m"}, {}]>})
// CPU-SAME: -> (tensor<8x8x8xf64>, tensor<8x8xi32>, tensor<8x8xi32>, tensor<8xi32>)
// CPU-NOT: "m"
// CPU: return
// CPU-LABEL: func.func private @batched_enzymexla_lapack_dgetrf_
// CPU-SAME: (%arg0: tensor<8x8x8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"m"}, {}]>})
// CPU-SAME: -> (tensor<8x8x8xf64>, tensor<8x8xi64>, tensor<8xi64>)
// CPU-NOT: "m"
// CPU: stablehlo.custom_call @enzymexla_compile_cpu
// CPU-SAME: mhlo.frontend_attributes = {enzymexla.batched_operands = "2,4,5", enzymexla.num_batch_dims = "1"}
// CPU-NOT: "m"
// CPU: return

// CUDA-LABEL: func.func @main
// CUDA-SAME: (%arg0: tensor<8x8x8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"m"}, {}]>})
// CUDA-SAME: -> (tensor<8x8x8xf64>, tensor<8x8xi32>, tensor<8x8xi32>, tensor<8xi32>)
// CUDA-NOT: "m"
// CUDA: stablehlo.custom_call @cusolver_getrf_ffi
// CUDA-NOT: "m"

// -----

// 2D batch sharding across a 2x2 device mesh.
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<4x6x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}, {}]>})
      -> (tensor<4x6x5x5xf64>, tensor<4x6x5xi32>, tensor<4x6x5xi32>, tensor<4x6xi32>) {
    %0:4 = enzymexla.lapack.getrf %arg0
        : (tensor<4x6x5x5xf64>) -> (tensor<4x6x5x5xf64>, tensor<4x6x5xi32>, tensor<4x6x5xi32>, tensor<4x6xi32>)
    return %0#0, %0#1, %0#2, %0#3
        : tensor<4x6x5x5xf64>, tensor<4x6x5xi32>, tensor<4x6x5xi32>, tensor<4x6xi32>
  }
}

// CPU-LABEL: func.func @main
// CPU-SAME: (%arg0: tensor<4x6x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}, {}]>})
// CPU-SAME: -> (tensor<4x6x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}, {}]>},
// CPU-SAME: tensor<4x6x5xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}]>},
// CPU-SAME: tensor<4x6x5xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}]>},
// CPU-SAME: tensor<4x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>})
// CPU-NOT: sdy.reshard
// CPU: stablehlo.custom_call @enzymexla_compile_cpu
// CPU-SAME: mhlo.frontend_attributes = {enzymexla.batched_operands = "2,4,5", enzymexla.num_batch_dims = "2"}
// CPU-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}, {}, {}]>, <@mesh, [{"x"}, {"y"}, {}]>, <@mesh, [{"x"}, {"y"}]>]>
// CPU-NOT: sdy.reshard
// CPU: return

// CUDA-LABEL: func.func @main
// CUDA-SAME: (%arg0: tensor<4x6x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}, {}]>})
// CUDA-SAME: -> (tensor<4x6x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}, {}]>},
// CUDA-SAME: tensor<4x6x5xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}]>},
// CUDA-SAME: tensor<4x6x5xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}]>},
// CUDA-SAME: tensor<4x6xi32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>})
// CUDA-NOT: sdy.reshard
// CUDA: stablehlo.custom_call @cusolver_getrf_ffi
// CUDA-SAME: mhlo.frontend_attributes = {num_batch_dims = "2"}
// CUDA-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}, {}, {}]>, <@mesh, [{"x"}, {"y"}, {}]>, <@mesh, [{"x"}, {"y"}]>]>
// CUDA: stablehlo.custom_call @cu_lu_pivots_to_permutation
// CUDA-SAME: mhlo.frontend_attributes = {num_batch_dims = "2"}
// CUDA-SAME: sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}, {}]>]>
// CUDA-NOT: sdy.reshard
// CUDA: return
