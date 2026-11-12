// RUN: enzymexlamlir-opt --verify-each --split-input-file --distributed-print-explore="opinion=true chains=true" %s 2>&1 >/dev/null | FileCheck %s

// A dft's block step (4 * 4) has two links, each pairing a digit of the input
// with a digit of the output:
//   - the middle digit, which block 1 produces, with the output's bottom digit;
//   - the input's bottom digit with the fresh digit, which block 2 reads.
// Each link is one chain. The input's and output's top digits are chains of
// their own. The digits that no key edge holds (the middle and the fresh digit)
// are free.
// CHECK-LABEL: {{.*}}i=16, j=16
// CHECK: chains of block(array<i64: 4>)
// CHECK-NEXT: link {{[0-9]+}}: [[[MIDDLE:d[0-9]+]]:4] <-> [[[OUTPUT_BOTTOM:d[0-9]+]]:4]
// CHECK-NEXT: link {{[0-9]+}}: [[[INPUT_BOTTOM:d[0-9]+]]:4] <-> [[[FRESH:d[0-9]+]]:4]
// CHECK: chain [[[INPUT_TOP:d[0-9]+]]:4]
// CHECK-NEXT: anchor [[INPUT_TOP]] in axis 0
// CHECK-NEXT: free []
// CHECK-NEXT: chain [[[INPUT_BOTTOM]]:4 [[FRESH]]:4]
// CHECK-NEXT: link {{[0-9]+}}: [[[INPUT_BOTTOM]]:4] <-> [[[FRESH]]:4]
// CHECK-NEXT: anchor [[INPUT_BOTTOM]] in axis 0
// CHECK-NEXT: free [[[FRESH]]:4]
// CHECK-NEXT: chain [[[OUTPUT_TOP:d[0-9]+]]:4]
// CHECK-NEXT: anchor [[OUTPUT_TOP]] out axis 1
// CHECK-NEXT: free []
// CHECK-NEXT: chain [[[OUTPUT_BOTTOM]]:4 [[MIDDLE]]:4]
// CHECK-NEXT: link {{[0-9]+}}: [[[MIDDLE]]:4] <-> [[[OUTPUT_BOTTOM]]:4]
// CHECK-NEXT: anchor [[OUTPUT_BOTTOM]] out axis 1
// CHECK-NEXT: free [[[MIDDLE]]:4]

!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!p0]
func.func @block_links_relayout_dimensions(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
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

// -----

// The 3 that the input holds and the 3 that the output holds are in different
// chains: the input's is linked to nothing, the output's to another 3.
// CHECK-LABEL: {{.*}}i=12, j=12
// CHECK: chains of block(array<i64: 3>)
// CHECK: chain [[[INPUT_THREE:d[0-9]+]]:3]
// CHECK-NEXT: anchor [[INPUT_THREE]] in axis 0 [0:3@4]
// CHECK: chain [[[OUTPUT_THREE:d[0-9]+]]:3 {{d[0-9]+}}:3]
// CHECK-NEXT: link {{[0-9]+}}: [{{d[0-9]+}}:3] <-> [[[OUTPUT_THREE]]:3]
// CHECK-NEXT: anchor [[OUTPUT_THREE]] out axis 1 [1:3@1]

!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!p0]
func.func @input_and_output_digits_in_different_chains(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh = distributed.GetPhysicalMeshAxes @mesh2 : !p0
  %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 3 : <3>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<3><3, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 12 : <12>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<12><12, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<12>, 12, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 2, 0]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<3>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<12>) {
  ^bb0(%arg: tensor<12xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [12] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 2, 0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3]] : unreduced_axes = []>]>} : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<12xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
