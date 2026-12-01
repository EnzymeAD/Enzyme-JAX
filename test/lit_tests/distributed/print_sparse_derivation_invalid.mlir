// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-sparse-derivation=stage=library" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=STAGE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-sparse-derivation=trace=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TRACE
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-sparse-derivation=atom-key=maybe" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ATOM-KEY
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-sparse-derivation=max-bytes=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MAX-BYTES
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-sparse-derivation=max-bytes=8 tile-doublings=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWO-BUDGETS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-sparse-derivation=tile-doublings=63" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DOUBLINGS
// RUN: not enzymexlamlir-opt --split-input-file "--distributed-print-sparse-derivation=max-table=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MAX-TABLE
// RUN: not enzymexlamlir-opt --split-input-file --distributed-print-sparse-derivation %s -o /dev/null 2>&1 | FileCheck %s --check-prefixes=OPERATORS,CUT

// distributed-print-sparse-derivation rejects malformed or inconsistent
// options, and a module with neither units nor exactly one operator, each
// with the reason. The errors are checked with FileCheck on stderr, as in
// print_segment_plans_invalid.mlir, since they depend on the run's options.
// Each option run fails on the first split; OPERATORS and CUT on the later
// ones.

// STAGE: error: unknown `stage` 'library': expected `first`, `epoch` or `heavy`
// TRACE: error: `trace` needs `stage=epoch` or `stage=heavy`
// ATOM-KEY: error: unknown `atom-key` 'maybe': expected `on`, `off` or `check`
// MAX-BYTES: error: `max-bytes` is 0: give a byte count of at least 1
// TWO-BUDGETS: error: `max-bytes` and `tile-doublings` each set the byte budget: give at most one
// DOUBLINGS: error: `tile-doublings` is 63: give at most 62 doublings either way
// MAX-TABLE: error: `max-table` is 0: give a table size of at least 1

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_options_checked(%a: tensor<8xf32>) -> tensor<8xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// Two operators and no derivation unit: which one to derive is ambiguous.
// OPERATORS: error: expected derivation units or exactly one operator of a registered grammar kind, found 2 operators

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_two_operators(%a: tensor<8xf32>) -> tensor<8xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf32>
  %1 = distributed.Term "sort"(%0) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf32>
  return %1 : tensor<8xf32>
}

// -----

// Two 12-point fft units on a 3x2 mesh whose contracts cut the transformed
// dimension differently: 3 then 4, and 2 then 6, major first. The first cuts
// its digits in a different order from its plan digits, which segment plans
// don't implement, so the unit is refused, naming the cut. The second is a
// unit shape of its own and still gets an answer, in either order (the next
// split).
// CUT: error: not yet implemented: a segment plan whose input 0 dimension 0 cuts its contract digits and its plan digits in different orders
// CUT: error: not yet implemented: every skeleton of the unit is refused

!p0 = !distributed.physical_comm_axis<3, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @negative_three_major_cut(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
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
func.func @two_major_cut(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 6 : <6>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<6><6, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<6>, 6, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<6>) {
  ^bb0(%arg: tensor<12xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [12] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<12xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}

// -----

// CUT: sparse derivation: unit 0
// CUT: answer: {{.*}} price
// CUT: re-price agrees
// CUT: error: not yet implemented: a segment plan whose input 0 dimension 0 cuts its contract digits and its plan digits in different orders
// CUT: error: not yet implemented: every skeleton of the unit is refused

!p0 = !distributed.physical_comm_axis<3, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @two_major_cut(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 6 : <6>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<6><6, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<6>, 6, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<6>) {
  ^bb0(%arg: tensor<12xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [12] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<12xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
func.func @negative_three_major_cut(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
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

// -----

// A scan of 6 that reads 3*2 with the 2 held and writes 3*2 unheld: the
// contract can't be read on its operator's key, an error at the unit.
// CUT: error: the unit's contract holds one operator axis by different mesh digits

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @negative_scan_held_and_unheld_cuts_differ(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 3 : <3>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<3><3, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 3 : <3>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<3><3, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[3, 4], [2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<3>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<6x2xf32>):
    %t = distributed.Term "scan"(%arg) roles <([i, j])->([i, j]) {i=6, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3, 4], [2]] : unreduced_axes = []>]>} : (tensor<6x2xf32>) -> tensor<6x2xf32>
    distributed.DistributedYield (%t : tensor<6x2xf32>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xf32>
}
}
