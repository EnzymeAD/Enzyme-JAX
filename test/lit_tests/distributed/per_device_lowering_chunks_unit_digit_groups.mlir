// RUN: enzymexlamlir-opt --split-input-file --verify-each "--distributed-manifest-units=segment-plan=block,base,base,base,block,base,base,base,base|-,-;-,-;4,5" --refine-partitioning-slots --distributed-per-device-lowering %s | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --verify-each "--distributed-search-lowering-pipeline=segment-plan=block,base,base,base,block,base,base,base,base|-,-;-,-;4,5 check-lowered-units=true" --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECKED --implicit-check-not=error

// distributed-per-device-lowering chunks a unit's term along several chunk
// digits. The segment plan splits the fft's dimensions into digits of 2 (a
// batch of 3 stays one digit), so the first dft's output holds the chunk
// digits as several local digits one after another; each chunk slices one
// contiguous range of the dft's input tile and the join concatenates the
// output's merged chunk dimension.
//
// check-lowered-units (the CHECKED run) finds the chunked term's copies
// lowered as its sub-events and the unit's other terms as priced.

// The first dft of a batch of 4 in 4 chunks of its output's two minor fft
// digits, which its input holds as the minor 4 of its second dimension.
// CHECKED: remark: check-lowered-units: unit 0: {{[1-9][0-9]*}} terms compared with their priced plan
// CHECKED: (S) 1 chunk-items-checked
// CHECK-LABEL: func.func @dft_group_4(
// CHECK: stablehlo.slice %{{.*}} [0:4, 0:2, 0:1] : (tensor<4x2x4xcomplex<f32>>) -> tensor<4x2x1xcomplex<f32>>
// CHECK: } {distributed.derivation_term = array<i64: 0, 0>}
// CHECK: stablehlo.slice %{{.*}} [0:4, 0:2, 1:2] : (tensor<4x2x4xcomplex<f32>>) -> tensor<4x2x1xcomplex<f32>>
// CHECK: } {distributed.derivation_term = array<i64: 0, 0>}
// CHECK: stablehlo.slice %{{.*}} [0:4, 0:2, 2:3] : (tensor<4x2x4xcomplex<f32>>) -> tensor<4x2x1xcomplex<f32>>
// CHECK: } {distributed.derivation_term = array<i64: 0, 0>}
// CHECK: stablehlo.slice %{{.*}} [0:4, 0:2, 3:4] : (tensor<4x2x4xcomplex<f32>>) -> tensor<4x2x1xcomplex<f32>>
// CHECK: } {distributed.derivation_term = array<i64: 0, 0>}
// CHECK: stablehlo.concatenate %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, dim = 3 : {{.*}} -> tensor<2x2x2x4xcomplex<f32>>
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @dft_group_4(%g: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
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
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 3, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 0}]}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<4>, %out1 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<4x8xcomplex<f32>>
  return %r : tensor<4x8xcomplex<f32>>
}


// -----

// The first dft of a batch of 8 in 8 chunks of its three batch digits, which
// its input holds as its whole first dimension.
// CHECKED: remark: check-lowered-units: unit 0: {{[1-9][0-9]*}} terms compared with their priced plan
// CHECKED: (S) 1 chunk-items-checked
// CHECK-LABEL: func.func @dft_group_8(
// CHECK-COUNT-8: stablehlo.slice %{{.*}} : (tensor<8x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
// CHECK: stablehlo.concatenate {{.*}} dim = 1 : {{.*}} -> tensor<2x8x2x2xcomplex<f32>>
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @dft_group_8(%g: tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>> {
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
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<8>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<8x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<8x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 2, 2>, stage = 0, position = 0}]}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<8>, %out1 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<8x8xcomplex<f32>>
  return %r : tensor<8x8xcomplex<f32>>
}


// -----

// The first dft of a batch of 3 in 3 chunks of its one batch digit of 3.
// CHECKED: remark: check-lowered-units: unit 0: {{[1-9][0-9]*}} terms compared with their priced plan
// CHECKED: (S) 1 chunk-items-checked
// CHECK-LABEL: func.func @dft_count_3(
// CHECK: stablehlo.slice %{{.*}} [0:1, 0:8] : (tensor<3x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
// CHECK: stablehlo.slice %{{.*}} [1:2, 0:8] : (tensor<3x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
// CHECK: stablehlo.slice %{{.*}} [2:3, 0:8] : (tensor<3x8xcomplex<f32>>) -> tensor<1x8xcomplex<f32>>
// CHECK: stablehlo.concatenate {{.*}} dim = 1 : {{.*}} -> tensor<2x3x2x2xcomplex<f32>>
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @dft_count_3(%g: tensor<3x8xcomplex<f32>>) -> tensor<3x8xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 3 : <3>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<3><3, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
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
  %x = distributed.CastGlobalToLocal %g axes (%s0 : !axis.factor_group<3>, %in1 : !axis.factor_group<8>) : tensor<3x8xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<3x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<3x8xcomplex<f32>>) -> tensor<3x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<3x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 1, digit = 0, extents = array<i64: 3>, stage = 0, position = 0}]}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<3>, %out1 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<3x8xcomplex<f32>>
  return %r : tensor<3x8xcomplex<f32>>
}


// -----

// The last dft of a batch of 4 in 4 chunks of its output's two batch digits,
// which the term's own view places at (3, 0) and its output glue moves to
// (0, 0) of the unit's output: the chunks slice the minor 4 of the dft's
// input tile and are joined along dimension 0 of the output tile.
// CHECKED: remark: check-lowered-units: unit 0: {{[1-9][0-9]*}} terms compared with their priced plan
// CHECKED: (S) 1 chunk-items-checked
// CHECK-LABEL: func.func @dft_last_term_group_4(
// CHECK: stablehlo.slice %{{.*}} [0:1, 0:2, 0:1, 0:1] : (tensor<1x2x1x4xcomplex<f32>>) -> tensor<1x2x1x1xcomplex<f32>>
// CHECK: } {distributed.derivation_term = array<i64: 0, 6>}
// CHECK: stablehlo.slice %{{.*}} [0:1, 0:2, 0:1, 1:2] : (tensor<1x2x1x4xcomplex<f32>>) -> tensor<1x2x1x1xcomplex<f32>>
// CHECK: } {distributed.derivation_term = array<i64: 0, 6>}
// CHECK: stablehlo.slice %{{.*}} [0:1, 0:2, 0:1, 2:3] : (tensor<1x2x1x4xcomplex<f32>>) -> tensor<1x2x1x1xcomplex<f32>>
// CHECK: } {distributed.derivation_term = array<i64: 0, 6>}
// CHECK: stablehlo.slice %{{.*}} [0:1, 0:2, 0:1, 3:4] : (tensor<1x2x1x4xcomplex<f32>>) -> tensor<1x2x1x1xcomplex<f32>>
// CHECK: } {distributed.derivation_term = array<i64: 0, 6>}
// CHECK: stablehlo.concatenate %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, dim = 0 : {{.*}} -> tensor<4x2xcomplex<f32>>
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @dft_last_term_group_4(%g: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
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
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 6, run = 0, dimension = 3, digit = 0, extents = array<i64: 2, 2>, stage = 0, position = 0}]}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<4>, %out1 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<4x8xcomplex<f32>>
  return %r : tensor<4x8xcomplex<f32>>
}


