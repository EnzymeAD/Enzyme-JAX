// RUN: enzymexlamlir-opt --split-input-file --distributed-import-operators --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=10 search-seed=0" --distributed-search-lowering-pipeline %s 2>/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-import-operators --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=10 search-seed=0" --distributed-search-lowering-pipeline %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DIAG --implicit-check-not=error:

// Tridiagonal solves along two dimensions of one program, imported and run
// through the search and lowering pipeline. Whichever plan the search picks,
// each solve's system dimension stays whole on a device: the lowered
// program holds the solves' while loops on tiles whose dimension 0 is the
// whole system, no term is left, and nothing errors. Each case's entry is
// named @main, the name whole-program mode looks the entry up by.
// DIAG: remark: op has local operator axes

// ADI: a solve along dimension 0, then one along dimension 1, each written
// in the op's interface order with one column.
// CHECK-LABEL: module
// CHECK-NOT: distributed.Term
// CHECK-NOT: enzymexla.linalg.tridiagonal_solve
// CHECK: stablehlo.while{{.*}} : tensor<i64>, tensor<1x{{.*}}xf32>, tensor<1x{{.*}}xf32>, tensor<16x{{.*}}xf32>, tensor<16x{{.*}}xf32>
// CHECK: stablehlo.while{{.*}} : tensor<i64>, tensor<1x{{.*}}xf32>, tensor<16x{{.*}}xf32>
// CHECK: stablehlo.while{{.*}} : tensor<i64>, tensor<1x{{.*}}xf32>, tensor<1x{{.*}}xf32>, tensor<16x{{.*}}xf32>, tensor<16x{{.*}}xf32>
// CHECK: stablehlo.while{{.*}} : tensor<i64>, tensor<1x{{.*}}xf32>, tensor<16x{{.*}}xf32>
func.func @main(%x: tensor<16x16xf32>, %dl: tensor<16x16xf32>, %d: tensor<16x16xf32>, %du: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %b0 = stablehlo.broadcast_in_dim %x, dims = [1, 0] : (tensor<16x16xf32>) -> tensor<16x16x1xf32>
  %y0, %info0 = enzymexla.linalg.tridiagonal_solve %dl, %d, %du, %b0 : (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16x1xf32>) -> (tensor<16x16x1xf32>, tensor<16xi32>)
  %t0 = stablehlo.transpose %y0, dims = [1, 0, 2] : (tensor<16x16x1xf32>) -> tensor<16x16x1xf32>
  %y = stablehlo.reshape %t0 : (tensor<16x16x1xf32>) -> tensor<16x16xf32>
  %s = stablehlo.sine %y : tensor<16x16xf32>
  %b1 = stablehlo.reshape %s : (tensor<16x16xf32>) -> tensor<16x16x1xf32>
  %z, %info1 = enzymexla.linalg.tridiagonal_solve %dl, %d, %du, %b1 : (tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16xf32>, tensor<16x16x1xf32>) -> (tensor<16x16x1xf32>, tensor<16xi32>)
  %r = stablehlo.reshape %z : (tensor<16x16x1xf32>) -> tensor<16x16xf32>
  return %r : tensor<16x16xf32>
}

// -----

// An FFT over the last two dimensions, which are its batch's complement,
// then a solve along dimension 0, as Reactant writes Oceananigans' Poisson
// solve: the FFT wants dimension 0 split and the solve wants it whole.
// CHECK-LABEL: // {{-{5}$}}
// CHECK-NOT: distributed.Term
// CHECK-NOT: enzymexla.linalg.tridiagonal_solve
// CHECK: stablehlo.while{{.*}} : tensor<i64>, tensor<1x{{.*}}xcomplex<f32>>, tensor<1x{{.*}}xcomplex<f32>>, tensor<16x{{.*}}xcomplex<f32>>, tensor<16x{{.*}}xcomplex<f32>>
// CHECK: stablehlo.while{{.*}} : tensor<i64>, tensor<1x{{.*}}xcomplex<f32>>, tensor<16x{{.*}}xcomplex<f32>>
func.func @main(%x: tensor<16x8x8xcomplex<f32>>, %dl: tensor<8x8x16xcomplex<f32>>, %d: tensor<8x8x16xcomplex<f32>>, %du: tensor<8x8x16xcomplex<f32>>) -> tensor<16x8x8xcomplex<f32>> {
  %f = stablehlo.fft %x, type = FFT, length = [8, 8] : (tensor<16x8x8xcomplex<f32>>) -> tensor<16x8x8xcomplex<f32>>
  %b = stablehlo.broadcast_in_dim %f, dims = [2, 1, 0] : (tensor<16x8x8xcomplex<f32>>) -> tensor<8x8x16x1xcomplex<f32>>
  %y, %info = enzymexla.linalg.tridiagonal_solve %dl, %d, %du, %b : (tensor<8x8x16xcomplex<f32>>, tensor<8x8x16xcomplex<f32>>, tensor<8x8x16xcomplex<f32>>, tensor<8x8x16x1xcomplex<f32>>) -> (tensor<8x8x16x1xcomplex<f32>>, tensor<8x8xi32>)
  %t = stablehlo.transpose %y, dims = [3, 2, 1, 0] : (tensor<8x8x16x1xcomplex<f32>>) -> tensor<1x16x8x8xcomplex<f32>>
  %r = stablehlo.reshape %t : (tensor<1x16x8x8xcomplex<f32>>) -> tensor<16x8x8xcomplex<f32>>
  return %r : tensor<16x8x8xcomplex<f32>>
}
