// Regression test: a stablehlo.slice whose window is more than half of a
// dimension (here two of three stacked layers) keeps Shardy's sharding rule,
// with a "permutation" factor for the sliced dimension. Such a factor would
// need a collective-permute if it were ever actually sharded, which isn't
// implemented here, so the axis analysis instead marks that dimension
// unshardable: it still unifies normally with whatever it would otherwise
// merge with, but never gets anchored to a real logical/physical sharding
// axis. This should compile cleanly instead of asserting or, in a release
// build with asserts compiled out, silently computing a 0-extent local
// dimension. (A debug build also emits an informational remark here, but
// that's suppressed in release builds along with the rest of this analysis's
// per-op diagnostics, so it isn't checked below.)
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function --materialize-distributed-collectives %s | FileCheck %s

// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --shardy-to-distributed-pipeline %s | FileCheck %s --check-prefix=FULL --implicit-check-not="DeviceLocalAxis 1 :"

// The unshardable dimension is materialized as a device-local axis of the
// slice operand's size, 3.
// CHECK-NOT: distributed.LogicalMeshAxes 3
// CHECK: distributed.DeviceLocalAxis 3
// CHECK: distributed.DistributedYield
// FULL: distributed.DeviceLocalAxis 3

module @permutation_factor_slice {
  func.func @main(
      %arg0: tensor<3x8x8xf32>,
      %arg1: tensor<8xf32>)
      -> (tensor<16xf32>) {
    // The first two of the 3 stacked layers; Shardy tags this slice's dim-0
    // factor (extent 3) as a permutation factor.
    %w0 = stablehlo.slice %arg0 [0:2, 0:8, 0:8] : (tensor<3x8x8xf32>) -> tensor<2x8x8xf32>
    %w = stablehlo.reshape %w0 : (tensor<2x8x8xf32>) -> tensor<16x8xf32>
    %out = stablehlo.dot_general %w, %arg1, contracting_dims = [1] x [0], precision = [DEFAULT, DEFAULT] :
      (tensor<16x8xf32>, tensor<8xf32>) -> tensor<16xf32>
    return %out : tensor<16xf32>
  }
}
