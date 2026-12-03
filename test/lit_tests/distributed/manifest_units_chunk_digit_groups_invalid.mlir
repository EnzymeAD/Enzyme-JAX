// RUN: enzymexlamlir-opt %s --split-input-file --verify-diagnostics --mlir-print-op-on-diagnostic=false "--distributed-manifest-units=segment-plan=block,base,base,base,block,base,base,base,base|-,-;-,-;4,5" -o /dev/null

// distributed-manifest-units refuses a unit's term chunked along several chunk
// digits it can't expand. The segment plan splits the fft's dimensions into
// digits of 2, as in per_device_lowering_chunks_unit_digit_groups.mlir.

// Three digits that follow one another on the dft's output, but which its input splits across two dimensions with another digit between them.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @negative_digits_split_on_input(%g: tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 8 : <8>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<8><8, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f5 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %f6 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
  %in1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %out1 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%s0 : !axis.factor_group<8>, %in1 : !axis.factor_group<8>) : tensor<8x8xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
  // expected-error@+1 {{'distributed.chunk': term 0: the `dft` term isn't an independent chunk along the digit: input 0 doesn't hold the chunk digits one after another in its tile, as the first output does}}
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<8>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<8x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<8x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 3, digit = 0, extents = array<i64: 2, 2, 2>, stage = 0, position = 0}]}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<8>, %out1 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<8x8xcomplex<f32>>
  return %r : tensor<8x8xcomplex<f32>>
}


// -----

// The output's last digit, after which no digits are left to make 4 chunks.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @negative_too_few_digits(%g: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f5 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %f6 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
  %in1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %out1 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%s0 : !axis.factor_group<4>, %in1 : !axis.factor_group<8>) : tensor<4x8xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
  // expected-error@+1 {{'distributed.chunk': term 0: digit 0 of dimension 4 of the first output doesn't start 4 chunks: the digits give only 2 of 4 chunks}}
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 4, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 0}]}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<4>, %out1 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<4x8xcomplex<f32>>
  return %r : tensor<4x8xcomplex<f32>>
}


// -----

// Two digits the first of which the dft transforms.
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @negative_transform_digit(%g: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f5 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %f6 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
  %in1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %out1 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%s0 : !axis.factor_group<4>, %in1 : !axis.factor_group<8>) : tensor<4x8xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
  // expected-error@+1 {{'distributed.chunk': term 0: the `dft` term isn't an independent chunk along the digit: the chunk digit of output 0 lies on operator axis 1}}
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 0, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 0}]}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<4>, %out1 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<4x8xcomplex<f32>>
  return %r : tensor<4x8xcomplex<f32>>
}

