// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-manifest-units="unit-plans=sparse record-unit-entries=true" --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error

// Units whose contracts cut a dimension's unheld digits in another order than
// their plans, so each skeleton reads the boundaries recut to its plan digits,
// lower as they were priced while their kernels keep the contract's binding.

// A scan of 15 bound 5*3 on device-local axes.
// CHECK: remark: check-lowered-units: unit 0: {{[1-9][0-9]*}} terms compared with their priced plan

module {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %la = distributed.DeviceLocalAxis 5 : !distributed.device_local_axis<5>
  %fa = axis.factor %la : !distributed.device_local_axis<5> <5, 1>
  %lb = distributed.DeviceLocalAxis 3 : !distributed.device_local_axis<3>
  %fb = axis.factor %lb : !distributed.device_local_axis<3> <3, 1>
  %lc = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %fc = axis.factor %lc : !distributed.device_local_axis<2> <2, 1>
  %g0 = axis.product (%fa : !axis.axis_factor<!distributed.device_local_axis<5>, 5, 1>, %fb : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %g1 = axis.product (%fc : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  "distributed.DistributedFunction"(%g0, %g1) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, function_type = (tensor<15x2xf32>) -> tensor<15x2xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, sym_name = "scan_unheld_digits_recut"}> ({
  ^bb0(%arg0: tensor<15x2xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%g0 : !axis.factor_group<15>, %g1 : !axis.factor_group<2>) : tensor<15x2xf32> -> tensor<1x1xf32>
    %1 = distributed.DistributedKernel (%0 : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%g0 : !axis.factor_group<15>, %g1 : !axis.factor_group<2>) {
    ^bb0(%arg1: tensor<15x2xf32>):
      %t = distributed.Term "scan"(%arg1) roles <([i, j])->([i, j]) {i=15, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<15x2xf32>) -> tensor<15x2xf32>
      distributed.DistributedYield (%t : tensor<15x2xf32>)
    } {distributed.derivation_unit}
    %2 = distributed.CastLocalToGlobal %1 axes (%g0 : !axis.factor_group<15>, %g1 : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<15x2xf32>
    distributed.DistributedYield (%2 : tensor<15x2xf32>)
  }) : (!axis.factor_group<15>, !axis.factor_group<2>) -> ()
}

// -----

// A dft of 15 that reads 3*5 and writes 5*3, both on device-local axes.
// CHECK: remark: check-lowered-units: unit 0: {{[1-9][0-9]*}} terms compared with their priced plan

module {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %la = distributed.DeviceLocalAxis 3 : !distributed.device_local_axis<3>
  %fa = axis.factor %la : !distributed.device_local_axis<3> <3, 1>
  %lb = distributed.DeviceLocalAxis 5 : !distributed.device_local_axis<5>
  %fb = axis.factor %lb : !distributed.device_local_axis<5> <5, 1>
  %lc = distributed.DeviceLocalAxis 5 : !distributed.device_local_axis<5>
  %fc = axis.factor %lc : !distributed.device_local_axis<5> <5, 1>
  %ld = distributed.DeviceLocalAxis 3 : !distributed.device_local_axis<3>
  %fd = axis.factor %ld : !distributed.device_local_axis<3> <3, 1>
  %gin = axis.product (%fa : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>, %fb : !axis.axis_factor<!distributed.device_local_axis<5>, 5, 1>)
  %gout = axis.product (%fc : !axis.axis_factor<!distributed.device_local_axis<5>, 5, 1>, %fd : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  "distributed.DistributedFunction"(%gin, %gout) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<15xcomplex<f32>>) -> tensor<15xcomplex<f32>>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>, sym_name = "dft_unheld_digits_recut"}> ({
  ^bb0(%arg0: tensor<15xcomplex<f32>>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%gin : !axis.factor_group<15>) : tensor<15xcomplex<f32>> -> tensor<1xcomplex<f32>>
    %1 = distributed.DistributedKernel (%0 : tensor<1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>
      axes (%gin : !axis.factor_group<15>, %gout : !axis.factor_group<15>) {
    ^bb0(%arg1: tensor<15xcomplex<f32>>):
      %f = stablehlo.fft %arg1, type = FFT, length = [15] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>} : (tensor<15xcomplex<f32>>) -> tensor<15xcomplex<f32>>
      distributed.DistributedYield (%f : tensor<15xcomplex<f32>>)
    } {distributed.derivation_unit}
    %2 = distributed.CastLocalToGlobal %1 axes (%gout : !axis.factor_group<15>) : tensor<1xcomplex<f32>> -> tensor<15xcomplex<f32>>
    distributed.DistributedYield (%2 : tensor<15xcomplex<f32>>)
  }) : (!axis.factor_group<15>, !axis.factor_group<15>) -> ()
}

// -----

// A dft of 30 bound with its major 2 held and its local 5*3 beside it, which
// the plan digits cut 3*5: the held digit stays in place next to the recut
// stretch.
// CHECK: remark: check-lowered-units: unit 0: {{[1-9][0-9]*}} terms compared with their priced plan

!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @dft_held_digit_beside_recut(%g: tensor<30xcomplex<f32>>) -> tensor<30xcomplex<f32>> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 5 : <5>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<5><5, 1>
  %five = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<5>, 5, 1>)
  %l2 = distributed.DeviceLocalAxis 3 : <3>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<3><3, 1>
  %three = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %whole = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<5>, 5, 1>, %f2 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%whole : !axis.factor_group<30>) : tensor<30xcomplex<f32>> -> tensor<1xcomplex<f32>>
  %r = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %five : !axis.factor_group<5>, %three : !axis.factor_group<3>) {
  ^bb0(%arg0: tensor<30xcomplex<f32>>):
    %f = stablehlo.fft %arg0, type = FFT, length = [30] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : (tensor<30xcomplex<f32>>) -> tensor<30xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<30xcomplex<f32>>)
  } {distributed.derivation_unit}
  %y = distributed.CastLocalToGlobal %r axes (%whole : !axis.factor_group<30>) : tensor<1xcomplex<f32>> -> tensor<30xcomplex<f32>>
  return %y : tensor<30xcomplex<f32>>
}
