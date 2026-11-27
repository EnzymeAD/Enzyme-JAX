// distributed-print-kernel-costs under unit-plans=sparse prices each
// derivation unit in solve mode: the first answer of a sparse deriver built
// for that unit alone, at the mesh's own links. The input is a 16-point fft
// on a 2x2 mesh (degree 2) whose ends hold positions on both mesh digits.
// No price or plan is pinned.

// solve: the unit's cost and segment plan are the deriver's first answer at
// its tile times 2, as the sparse-derivation print gives them, and the plan
// priced afresh from its text agrees with the cost (check-unit-prices fails
// the price otherwise).
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-sparse-derivation="tile-doublings=1" --distributed-print-kernel-costs="unit-plans=sparse check-unit-prices=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SOLVE
// SOLVE: sparse derivation: unit 0
// SOLVE: answer: [[PLAN:[^ ]+]] price [[COST:[0-9.]+]] skeleton
// SOLVE: remark: kernel cost [[COST]] slots {{.*}} plan sparse [[PLAN]]{{$}}

// cached: a second query in the same context reads the unit level of the
// cost cache.
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs="unit-plans=sparse" --distributed-print-kernel-costs="unit-plans=sparse" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CACHED
// CACHED: remark: kernel cost {{[0-9.]+}} slots {{.*}} plan sparse {{[^ ]+}}{{$}}
// CACHED: remark: kernel cost {{[0-9.]+}} slots {{.*}} plan sparse {{[^ ]+}} cached{{$}}

// key: a first answer is cached under its budget doublings and its source,
// so a price at two doublings after one at one, and a sparse price after a
// guide one, are derived again rather than read.
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs="unit-plans=sparse unit-budget-doublings=1" --distributed-print-kernel-costs="unit-plans=sparse unit-budget-doublings=2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=KEY_DOUBLINGS
// KEY_DOUBLINGS: remark: kernel cost {{[0-9.]+}} slots {{.*}} plan sparse {{[^ ]+}}{{$}}
// KEY_DOUBLINGS: remark: kernel cost {{[0-9.]+}} slots {{.*}} plan sparse {{[^ ]+}}{{$}}
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs="unit-plans=guide" --distributed-print-kernel-costs="unit-plans=sparse" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=KEY_SOURCE
// KEY_SOURCE: remark: kernel cost {{[0-9.]+}} slots {{.*}} plan guide level 1
// KEY_SOURCE: remark: kernel cost {{[0-9.]+}} slots {{.*}} plan sparse {{[^ ]+}}{{$}}

// below_tile: negative budget doublings refuse the unit, as under guide.
// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs="unit-plans=sparse unit-budget-doublings=-1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BELOW_TILE
// BELOW_TILE: error: kernel can't be priced: the unit's budget of 2^-1 times its unreplicated tile fits no layout

// Out-of-range budget doublings are an error.
// RUN: not enzymexlamlir-opt --distributed-print-kernel-costs="unit-plans=sparse unit-budget-doublings=63" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BUDGET_ABOVE
// BUDGET_ABOVE: error: unit-budget-doublings 63 is outside -62 to 62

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
