// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-explore %s

// distributed-print-explore rejects assignments that don't read as explore
// keys.

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]

// An operator with two inputs has no explore key.
func.func @two_inputs(%a: tensor<8xf32>, %b: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error@+1 {{explore keys cover operators with one input and one output, found 2 and 1}}
  %0 = stablehlo.add %a, %b {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}, {dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}],
    outputs = [{dims = [array<i64: 2, 4>], layout = [array<i64: 0, 0>, array<i64>]}]}} : tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]

// A mesh digit that holds the batch dimension at the input and a digit of the
// transformed dimension at the output.
func.func @batch_held_then_key_digit(%a: tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>> {
  // expected-error@+1 {{mesh digit 0 holds a batch digit at one end that it does not hold at the other}}
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2>, array<i64: 16>], layout = [array<i64: 0, 0>, array<i64>]}],
    outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 8>], layout = [array<i64: 1, 0>, array<i64>]}]}} : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
  return %0 : tensor<4x16xcomplex<f32>>
}

// -----

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]

// A reshape of 6x4 to 24 whose output holds, on mesh digit 0, the digit (2, at
// weight 6) that is neither inside the minor axis (4) nor aligned to the major
// one (6).
func.func @straddling_digit(%a: tensor<6x4xf32>) -> tensor<24xf32> {
  // expected-error@+1 {{straddles two axes of its dimension}}
  %0 = stablehlo.reshape %a {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 6>, array<i64: 4>], layout = [array<i64>, array<i64>]}],
    outputs = [{dims = [array<i64: 2, 2, 3, 2>], layout = [array<i64: 0, 1>, array<i64>]}]}} : (tensor<6x4xf32>) -> tensor<24xf32>
  return %0 : tensor<24xf32>
}

// -----

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]

// The batch is held by mesh digit 0 at the input and gathered at the output.
func.func @batch_gathered(%a: tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>> {
  // expected-error@+1 {{mesh digit 0 holds a batch digit at one end that it does not hold at the other}}
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2>, array<i64: 16>], layout = [array<i64: 0, 0>, array<i64>]}],
    outputs = [{dims = [array<i64: 2, 2>, array<i64: 16>], layout = [array<i64>, array<i64>]}]}} : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
  return %0 : tensor<4x16xcomplex<f32>>
}

// -----

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]

// The batch is held by mesh digit 0 at the input and by mesh digit 1 at the
// output.
func.func @batch_moved(%a: tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>> {
  // expected-error@+1 {{mesh digit 0 holds a batch digit at one end that it does not hold at the other}}
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2>, array<i64: 16>], layout = [array<i64: 0, 0>, array<i64>]}],
    outputs = [{dims = [array<i64: 2, 2>, array<i64: 16>], layout = [array<i64>, array<i64: 0, 0>]}]}} : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
  return %0 : tensor<4x16xcomplex<f32>>
}

// -----

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]

// A derivation unit whose 4x8 fft batch is held by mesh digit 1 at the input
// and by mesh digit 0 at the output.
func.func @fft_batch_gather_derived_string(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p1, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 8 : <8>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %fm0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%fm0 : !axis.axis_factor<!p0, 2, 1>, %f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 8 : <8>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<8><8, 1>
  %s3 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    // expected-error@+1 {{holds a batch digit at one end that it does not hold at the other}}
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}
