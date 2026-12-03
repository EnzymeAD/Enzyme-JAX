// A reversed dimension searched on a 2x2 mesh, through a reshape, a transpose
// and a reshape to a second reverse. Shardy's rule makes each reversed
// dimension a permutation factor, which the import keeps device-local, so the
// search never prices a plan placing a mesh digit on it, which the reverse's
// per-device lowering can't lower. The search completes and its winner lowers
// through the whole pipeline.

// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="search-rollouts=20 search-seed=1" --distributed-search-lowering-pipeline %s 2>&1 | FileCheck %s --implicit-check-not=error
// CHECK: stablehlo.reverse
// CHECK: stablehlo.reverse

func.func @main(%a: tensor<16xf32>) -> tensor<16xf32> {
  %0 = stablehlo.reverse %a, dims = [0] : tensor<16xf32>
  %1 = stablehlo.reshape %0 : (tensor<16xf32>) -> tensor<4x4xf32>
  %2 = stablehlo.transpose %1, dims = [1, 0] : (tensor<4x4xf32>) -> tensor<4x4xf32>
  %3 = stablehlo.reshape %2 : (tensor<4x4xf32>) -> tensor<16xf32>
  %4 = stablehlo.reverse %3, dims = [0] : tensor<16xf32>
  return %4 : tensor<16xf32>
}
