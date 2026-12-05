// One-layer slices of a stacked weight feeding dots, searched on a 2x2 mesh
// where the stack's layers may be held, so plans include slices that reduce
// over held layers, which their base case lowers. check-parts=all compares
// every evaluated plan's parts with its lowered IR. The second RUN lowers the
// search's winner through the whole pipeline and verifies it.

// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="check-parts=all search-rollouts=20 search-seed=1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PARTS --implicit-check-not=mismatch --implicit-check-not=error
// PARTS: remark: distributed-search-strategies: check-parts lowered sums for search candidate uid={{[0-9]+}}

// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=20 search-seed=1" --distributed-search-lowering-pipeline %s | FileCheck %s --check-prefix=LOWER
// LOWER: stablehlo.dot_general
// LOWER: stablehlo.dot_general

func.func public @main(%stack: tensor<8x64x64xf32>, %x: tensor<16x64xf32>) -> tensor<16x64xf32> {
  %s0 = stablehlo.slice %stack [2:3, 0:64, 0:64] : (tensor<8x64x64xf32>) -> tensor<1x64x64xf32>
  %w0 = stablehlo.reshape %s0 : (tensor<1x64x64xf32>) -> tensor<64x64xf32>
  %y0 = stablehlo.dot_general %x, %w0, contracting_dims = [1] x [0] : (tensor<16x64xf32>, tensor<64x64xf32>) -> tensor<16x64xf32>
  %s1 = stablehlo.slice %stack [5:6, 0:64, 0:64] : (tensor<8x64x64xf32>) -> tensor<1x64x64xf32>
  %w1 = stablehlo.reshape %s1 : (tensor<1x64x64xf32>) -> tensor<64x64xf32>
  %y1 = stablehlo.dot_general %y0, %w1, contracting_dims = [1] x [0] : (tensor<16x64xf32>, tensor<64x64xf32>) -> tensor<16x64xf32>
  return %y1 : tensor<16x64xf32>
}
