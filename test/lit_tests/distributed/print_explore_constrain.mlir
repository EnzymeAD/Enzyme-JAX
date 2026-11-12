// RUN: enzymexlamlir-opt --verify-each --distributed-print-explore="opinion=true chains=true constrain=true" %s 2>&1 >/dev/null | FileCheck %s

// Each anchored factor is assigned the sub-digits of the key axis it covers,
// and the factors that no key edge anchors (the middle and the fresh digit)
// stay unset, since constrain never carries an assignment across a link.
// CHECK-LABEL: {{.*}}i=16, j=16
// CHECK: chains of block(array<i64: 4>)
// CHECK: chain [[[INPUT_BOTTOM:d[0-9]+]]:4 [[FRESH:d[0-9]+]]:4]
// CHECK: anchor [[INPUT_BOTTOM]] in axis 0 [[[PIECES:.*]]]
// CHECK-NEXT: free
// CHECK-NEXT: assign [[INPUT_BOTTOM]] [[[PIECES]]]
// CHECK-NEXT: assign [[FRESH]] unset
// CHECK: chain [[[OUTPUT_BOTTOM:d[0-9]+]]:4 [[MIDDLE:d[0-9]+]]:4]
// CHECK: anchor [[OUTPUT_BOTTOM]] out axis 1 [[[OUT_PIECES:.*]]]
// CHECK: assign [[OUTPUT_BOTTOM]] [[[OUT_PIECES]]]
// CHECK-NEXT: assign [[MIDDLE]] unset

!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!p0]
func.func @anchored_factors_hold_their_positions(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !p0
  %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l2 = distributed.DeviceLocalAxis 16 : <16>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<16><16, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<16>, 16, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 0]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<16>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
