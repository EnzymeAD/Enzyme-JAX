// Units distributed-manifest-units refuses under unit-plans=sparse, each an
// error at the unit or its body op, and options it refuses before any unit is
// looked at. The splits are a 16-point fft on a 2x2 mesh, an add scan of 16
// held on a mesh of one two-way axis, and a 12-point fft on a 3x2 mesh that
// cuts its transformed dimension in an order segment plans don't implement.

// derive: at a budget of one unreplicated tile, the held scan's every plan
// keeps the scanned dimension cut, so it goes through a derivation whose
// combine reads two terms, which the manifest can't lower yet. The 12-point
// fft refuses its contract (as in print_kernel_costs_sparse_refused.mlir).
// RUN: not enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --distributed-manifest-units="unit-plans=sparse unit-budget-doublings=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DERIVE
// DERIVE-NOT: error
// DERIVE: error: not yet implemented: lowering a segment plan whose derivation {{.*}} isn't a chain of one-input, one-output terms: term {{[0-9]+}} (scan_combine) has 2 inputs and 1 outputs
// DERIVE-NOT: error
// DERIVE: error: distributed-manifest-units: not yet implemented: a segment plan whose input 0 dimension 0 cuts its contract digits and its plan digits in different orders{{$}}
// DERIVE-NOT: error

// below_tile: a budget below the unit's tile refuses it, an error at the
// unit, also through distributed-search-lowering-pipeline, which forwards
// unit-budget-doublings.
// RUN: not enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --distributed-manifest-units="unit-plans=sparse unit-budget-doublings=-1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BELOW_TILE
// RUN: not enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --distributed-search-lowering-pipeline="unit-plans=sparse unit-budget-doublings=-1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BELOW_TILE
// BELOW_TILE: error: distributed-manifest-units: the unit's budget of 2^-1 times its unreplicated tile fits no layout (unit-budget-doublings=-1)

// Out-of-range budget doublings are an error before any unit is looked at.
// RUN: not enzymexlamlir-opt --split-input-file --distributed-manifest-units="unit-plans=sparse unit-budget-doublings=63" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DOUBLINGS
// DOUBLINGS: error: distributed-manifest-units: unit-budget-doublings 63 is outside -62 to 62

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @b16(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 5, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 5, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}

// -----

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @scan_held(%x: tensor<1xf32>) -> tensor<1xf32> {
  %mesh = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %r = distributed.DistributedKernel (%x : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<16xf32>):
    %t = distributed.Term "scan"(%arg0) roles <([i])->([i]) {i=16}> params {monoid = "add"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<16xf32>) -> tensor<16xf32>
    distributed.DistributedYield (%t : tensor<16xf32>)
  } {distributed.derivation_unit}
  return %r : tensor<1xf32>
}

// -----

!p0 = !distributed.physical_comm_axis<3, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @unimplemented_cut_order(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<3, 2><3, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<3, 2>, 3, 1>)
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>, %s1 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<12xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [12] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<12xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
