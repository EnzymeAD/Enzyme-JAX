// RUN: enzymexlamlir-opt --verify-each --distributed-manifest-units="segment-plan=base|- record-unit-entries=true" --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error
// RUN: enzymexlamlir-opt --verify-each --distributed-manifest-units="segment-plan=block,base,base,base,base|-;- record-unit-entries=true" --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error
// RUN: enzymexlamlir-opt --verify-each --distributed-manifest-units="segment-plan=block:1,base,base,base,base|-;- record-unit-entries=true" --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true %s -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=error

// A dft of 15 that reads 3*5 and writes 5*3 on device-local axes lowers as
// priced under the one-term plan and both Cooley-Tukey splits, each of which
// reads one of the two boundaries recut to its plan digits.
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
