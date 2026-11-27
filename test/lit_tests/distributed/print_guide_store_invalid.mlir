// RUN: enzymexlamlir-opt --distributed-print-guide-store="stage=lower" --verify-diagnostics %s
// RUN: not enzymexlamlir-opt --distributed-print-guide-store="prune=sometimes" %s 2>&1 | FileCheck --check-prefix=UNKNOWN-PRUNE %s
// RUN: not enzymexlamlir-opt --distributed-print-guide-store="relayout-key=sometimes" %s 2>&1 | FileCheck --check-prefix=UNKNOWN-RELAYOUT-KEY %s
// RUN: not enzymexlamlir-opt --distributed-print-guide-store="tables=sometimes" %s 2>&1 | FileCheck --check-prefix=UNKNOWN-TABLES %s
// RUN: not enzymexlamlir-opt --distributed-print-guide-store="term-key=sometimes" %s 2>&1 | FileCheck --check-prefix=UNKNOWN-TERM-KEY %s
// RUN: not enzymexlamlir-opt --distributed-print-guide-store="stage=charges" %s 2>&1 | FileCheck --check-prefix=CHARGES %s

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>

// A unit flat plans don't cover fails `stage=charges` as it fails the other
// stages.
// CHARGES: error: flat plans are only for dft units, not sdy.stablehlo.negate
// CHARGES-NOT: remark: guide store: charges

// A stage the pass doesn't print is an option error, reported before any unit
// is read.
// expected-error @+1 {{unknown `stage` 'lower': expected `family`, `pool`, `degrees`, `alphabet`, `price`, `frontier` or `charges`}}
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @e3(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f4 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f5 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l7 = distributed.DeviceLocalAxis 2 : <2>
  %f7 = axis.factor %l7 : !distributed.device_local_axis<2><2, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 2 : <2>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<2><2, 1>
  %s8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l9 = distributed.DeviceLocalAxis 2 : <2>
  %f9 = axis.factor %l9 : !distributed.device_local_axis<2><2, 1>
  %s9 = axis.product (%f9 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 7, 8, 9, 4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 7, 8, 9, 4, 5]] : unreduced_axes = []>]>} : tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}

// A prune mode other than on, off and check is an option error too.
// UNKNOWN-PRUNE: error: unknown `prune` 'sometimes': expected `on`, `off` or `check`

// So is a relayout-key mode other than on, off and check.
// UNKNOWN-RELAYOUT-KEY: error: unknown `relayout-key` 'sometimes': expected `on`, `off` or `check`

// So is a tables mode other than on, off and check.
// UNKNOWN-TABLES: error: unknown `tables` 'sometimes': expected `on`, `off` or `check`

// So is a term-key mode other than on, off and check.
// UNKNOWN-TERM-KEY: error: unknown `term-key` 'sometimes': expected `on`, `off` or `check`
