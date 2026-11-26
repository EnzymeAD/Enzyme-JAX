// distributed-print-kernel-costs under unit-plans=guide solves each derivation
// unit by its guide store at the mesh's own links, as the plan search's
// finishing phase prices it. The input is a 16-point fft on a 2x2 mesh
// (degree 2) whose ends hold positions on both mesh digits, so its budget at
// one doubling is its tile times 2, above what it is handed.

// solve: the unit's cost and plan are its guide store's level-1 price and plan
// at the mesh's own links within its tile times 2, as the guide-store print
// gives them, and the plan re-prices equal term by term (check-unit-prices
// fails the price otherwise).
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-guide-store="stage=price level=1 own-links=true tile-doublings=1" --distributed-print-kernel-costs="unit-plans=guide check-unit-prices=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SOLVE
// SOLVE: guide store: shape 0 degree 2
// SOLVE: level 1 cost [[COST:[0-9.]+]] reprice {{.*}} plan [[PLAN:[0-9:,;-]+]]
// SOLVE: remark: kernel cost [[COST]] slots {{.*}} plan guide level 1 [[PLAN]]{{$}}

// level2: finish-level=2 solves at level 2.
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-kernel-costs="unit-plans=guide finish-level=2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEVEL2
// LEVEL2: remark: kernel cost {{[0-9.]+}} slots {{.*}} plan guide level 2

// key: a solve is cached under its level, so a level-2 price after a level-1
// price of the same unit in one context solves again rather than reading the
// level-1 plan.
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs="unit-plans=guide" --distributed-print-kernel-costs="unit-plans=guide finish-level=2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=KEY
// KEY: remark: kernel cost {{[0-9.]+}} slots {{.*}} plan guide level 1
// KEY: remark: kernel cost {{[0-9.]+}} slots {{.*}} plan guide level 2 {{[0-9:,;-]+}}{{$}}

// key_doublings: a solve is cached under its budget doublings too, so a price
// at two doublings after one at one solves again.
// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs="unit-plans=guide unit-budget-doublings=1" --distributed-print-kernel-costs="unit-plans=guide unit-budget-doublings=2" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=KEY_DOUBLINGS
// KEY_DOUBLINGS: remark: kernel cost {{[0-9.]+}} slots {{.*}} plan guide level 1 {{[0-9:,;-]+}}{{$}}
// KEY_DOUBLINGS: remark: kernel cost {{[0-9.]+}} slots {{.*}} plan guide level 1 {{[0-9:,;-]+}}{{$}}

// below_tile: a budget below the unit's tile fits no layout, so the unit
// can't be priced.
// RUN: not enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --distributed-print-kernel-costs="unit-plans=guide unit-budget-doublings=-1" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BELOW_TILE
// BELOW_TILE: error: kernel can't be priced: the unit's budget of 16 bytes per device is below its unreplicated tile

// Out-of-range guide options are errors.
// RUN: not enzymexlamlir-opt --distributed-print-kernel-costs="unit-plans=guide unit-budget-doublings=63" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BUDGET_ABOVE
// BUDGET_ABOVE: error: unit-budget-doublings 63 is outside -62 to 62
// RUN: not enzymexlamlir-opt --distributed-print-kernel-costs="unit-plans=guide finish-level=3" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=LEVEL3
// LEVEL3: error: finish-level 3 is neither 1 nor 2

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
