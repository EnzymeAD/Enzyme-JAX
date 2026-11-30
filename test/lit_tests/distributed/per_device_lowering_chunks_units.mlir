// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-manifest-units=unit-plans=fixed --refine-partitioning-slots --distributed-per-device-lowering %s | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-kernel-costs=unit-plans=fixed "--distributed-manifest-units=record-unit-entries=true unit-plans=fixed" --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECKED --implicit-check-not=error

// distributed-per-device-lowering expands the term kernels and edges a unit's
// chunked terms become. The manifest builds them, so the cases run it first:
// a manifested term kernel holds glue (reshapes and transposes) around its
// term and gives one plan digit different slots on the term's input and
// output, which the expansion follows to each tensor's own place.
//
// The unit is the 4x8 fft of per_device_lowering_check_units.mlir, its input
// local and its output held by both mesh digits (dft, twiddle, dft, twiddle,
// relayout, dft). Each term's output carries the fft's batch of 4 as one
// local digit, dimension 3 of the dfts' outputs; the chunks take 2 of it, the
// digit's major part.
//
// check-lowered-units (the CHECKED run, after the units are priced and their
// entries kept) finds each chunked term's copies lowered as its sub-events,
// the term lowered on the chunk mesh, and the unit's other terms as priced.
// CHECKED: remark: check-lowered-units: unit 0: {{[1-9][0-9]*}} terms compared with their priced plan
// CHECKED-COUNT-3: (S) {{[1-9][0-9]*}} chunk-items-checked

// The first dft alone in 2 chunks of its batch, which its input and output tiles hold in different dimensions.
// The split slices the input's rows and the join concatenates the output's dimension 3.
// CHECK-LABEL: func.func @dft_split(
// CHECK: stablehlo.slice %{{.*}} [0:2, 0:8] : (tensor<4x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
// CHECK: %[[ID0:.*]] = stablehlo.add %{{.*}}, %{{.*}} : tensor<ui32>
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<2x8xcomplex<f32>>, %[[ID0]] : tensor<ui32>)
// CHECK: stablehlo.fft
// CHECK: stablehlo.slice %{{.*}} [2:4, 0:8] : (tensor<4x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
// CHECK: %[[ID1:.*]] = stablehlo.add %{{.*}}, %{{.*}} : tensor<ui32>
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<2x8xcomplex<f32>>, %[[ID1]] : tensor<ui32>)
// CHECK: stablehlo.fft
// CHECK: %[[JOIN:.*]] = distributed.DistributedKernel
// CHECK: stablehlo.concatenate %{{.*}}, %{{.*}}, dim = 3 : (tensor<2x2x2x2xcomplex<f32>>, tensor<2x2x2x2xcomplex<f32>>) -> tensor<2x2x2x4xcomplex<f32>>
// CHECK: distributed.DistributedKernel (%[[JOIN]] : tensor<2x2x2x4xcomplex<f32>>)
// CHECK: } {distributed.derivation_term = array<i64: 0, 1>}
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @dft_split(%g: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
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
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 3, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}]}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<4>, %out1 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<4x8xcomplex<f32>>
  return %r : tensor<4x8xcomplex<f32>>
}

// -----

// The first dft and the twiddle in one stage, chunk-major, with one join after the second twiddle.
// CHECK-LABEL: func.func @dft_twiddle(
// CHECK: stablehlo.fft
// CHECK: } {distributed.derivation_term = array<i64: 0, 0>}
// CHECK: } {distributed.derivation_term = array<i64: 0, 1>}
// CHECK-NOT: stablehlo.concatenate
// CHECK: stablehlo.fft
// CHECK: } {distributed.derivation_term = array<i64: 0, 0>}
// CHECK: } {distributed.derivation_term = array<i64: 0, 1>}
// CHECK: stablehlo.concatenate
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @dft_twiddle(%g: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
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
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 3, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}, {term = 1, run = 0, dimension = 2, digit = 0, extents = array<i64: 2>, stage = 0, position = 1}]}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<4>, %out1 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<4x8xcomplex<f32>>
  return %r : tensor<4x8xcomplex<f32>>
}

// -----

// The second dft, the twiddle and the relayout edge: each chunk's all-to-all follows its twiddle.
// CHECK-LABEL: func.func @through_unit(
// CHECK: } {distributed.derivation_term = array<i64: 0, 3>}
// CHECK: } {distributed.derivation_term = array<i64: 0, 4>}
// CHECK: distributed.Collective %{{.*}} : tensor<2x2x2x2xcomplex<f32>>
// CHECK: } {distributed.derivation_term = array<i64: 0, 3>}
// CHECK: } {distributed.derivation_term = array<i64: 0, 4>}
// CHECK: distributed.Collective %{{.*}} : tensor<2x2x2x2xcomplex<f32>>
// CHECK: stablehlo.concatenate {{.*}} -> tensor<1x2x1x4xcomplex<f32>>
// CHECK: } {distributed.derivation_term = array<i64: 0, 6>}
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @through_unit(%g: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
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
  } {distributed.derivation_unit, distributed.chunk = [{term = 3, run = 0, dimension = 3, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}, {term = 4, run = 0, dimension = 3, digit = 0, extents = array<i64: 2>, stage = 0, position = 1}, {term = 5, run = 0, dimension = 3, digit = 0, extents = array<i64: 2>, stage = 0, position = 2}]}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<4>, %out1 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<4x8xcomplex<f32>>
  return %r : tensor<4x8xcomplex<f32>>
}
