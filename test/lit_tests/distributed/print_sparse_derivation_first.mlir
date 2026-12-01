// RUN: enzymexlamlir-opt --split-input-file "--distributed-print-sparse-derivation=check=true atom-key=check" %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file "--distributed-print-sparse-derivation=tile-doublings=0 check=true atom-key=check" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=TILE
// RUN: enzymexlamlir-opt --split-input-file "--distributed-print-sparse-derivation=max-bytes=2048 check=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=BYTES
// RUN: enzymexlamlir-opt --split-input-file "--distributed-print-sparse-derivation=max-bytes=1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=REFUSED
// RUN: enzymexlamlir-opt --split-input-file "--distributed-print-sparse-derivation=max-table=1 tile-doublings=1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=GUARD
// RUN: enzymexlamlir-opt --split-input-file "--distributed-print-sparse-derivation=max-bytes=32 check=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SCAN

// First answers of sparse derivation, checked by properties only: no plan,
// price, rank or count of work is pinned. In every run the pass itself
// errors unless each answer re-prices from its text on a fresh ledger to its
// price within the budget (`re-price agrees`), and each descended skeleton's
// price is at most its default plan's. Under check=true every min-sum below
// 50,000 labelings must match enumeration. A budget no plan fits
// (max-bytes=1) refuses every unit.

// A 64-point fft unit on a 2x2 mesh with two links, unbudgeted and at its
// unreplicated tile.
// CHECK-LABEL: sparse derivation: unit 0
// CHECK: tried skeleton
// CHECK: answer: {{.*}} price
// CHECK-SAME: source first
// CHECK: min-sum checks {{[1-9]}}
// CHECK-NEXT: re-price agrees
// TILE-LABEL: sparse derivation: unit 0
// TILE: budget: max bytes
// TILE: answer: {{.*}} price
// TILE: re-price agrees
// BYTES: re-price agrees
// REFUSED: answer: refused

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @dft_answer_repriced(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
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
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 7, 8, 2, 1, 9]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 7, 8, 2, 1, 9]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}

// -----

// Two 16-point fft units on a 4x2 mesh that differ only by which of the
// first axis's two digits holds which position: one mask key, so the second
// unit takes the first's answer with its digits swapped, pricing nothing,
// and that answer re-prices on its own unit. Under max-table=1 every min-sum
// is over the table guard: single digits fall back to coordinate descent,
// pairs of one axis are skipped, and the answer still re-prices.
// CHECK: sparse derivation: unit 0 mask key [[KEY:\[[0-9 ]+\]]]
// CHECK: re-price agrees
// CHECK: sparse derivation: unit 1 mask key [[KEY]]
// CHECK-NEXT: memoized
// CHECK: work: plans priced 0 term lowerings 0
// CHECK-NEXT: re-price agrees
// TILE: sparse derivation: unit 1
// TILE-NEXT: budget
// TILE-NEXT: memoized
// TILE: re-price agrees
// REFUSED: unit 0
// REFUSED: answer: refused
// REFUSED: unit 1
// REFUSED-NEXT: memoized
// REFUSED-NEXT: answer: refused
// GUARD-LABEL: sparse derivation: unit 0
// GUARD: guard trips {{[1-9][0-9]*}} fallbacks {{[1-9]}}
// GUARD-NEXT: re-price agrees

!p0 = !distributed.physical_comm_axis<4, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1] {axis_bandwidths = [1.0e10, 2.0e10], axis_latencies = [1.0e-6, 2.0e-6]}
func.func @swap_major_digit_first(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 2><2, 2>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 2>)
  %f2 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 1>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 1, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 1, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
func.func @swap_minor_digit_first(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 1>)
  %f2 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 2><2, 2>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 2>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 1, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 1, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}

// -----

// A sort of 16 on a 2x2 mesh at a contract that holds nothing. b1-break,
// which no frontier string shows, is among its skeletons.
// CHECK: sparse derivation: unit 0
// CHECK: skeleton {{[0-9]+}}: b1-break(
// CHECK: re-price agrees
// BYTES: re-price agrees
// REFUSED: answer: refused

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @sort_break_variant_seeded(%a: tensor<16xf32>) -> tensor<16xf32> {
  %0 = distributed.Term "sort"(%a) roles <([i])->([i]) {i=16}> : (tensor<16xf32>) -> tensor<16xf32>
  return %0 : tensor<16xf32>
}

// -----

// A bitonic merge of 8 on a 2x2 mesh: b2-break is among its skeletons.
// CHECK: sparse derivation: unit 0
// CHECK: skeleton {{[0-9]+}}: b2-break(
// CHECK: re-price agrees
// BYTES: re-price agrees
// REFUSED: answer: refused

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @merge_break_variant_seeded(%a: tensor<8xf32>) -> tensor<8xf32> {
  %0 = distributed.Term "merge_bitonic"(%a) roles <([i])->([i]) {i=8}> : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// A blocked scan's skeletons have two segments joined by two handoffs, so
// its min-sums have pair tables. At a budget of a quarter of its 128 bytes
// its answer must hold mask digits.
// CHECK: sparse derivation: unit 0
// CHECK: answer:
// CHECK: min-sum checks {{[1-9]}}
// CHECK-NEXT: re-price agrees
// BYTES: re-price agrees
// REFUSED: answer: refused
// SCAN: sparse derivation: unit 0
// SCAN: answer: {{[^|]*}}|{{.*[0-9].*}} price
// SCAN: re-price agrees

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @scan_answer_repriced(%a: tensor<16x2xf32>) -> tensor<16x2xf32> {
  %0 = distributed.Term "scan"(%a) roles <([i, j])->([i, j]) {i=16, j=2}> params {monoid = "affine"} : (tensor<16x2xf32>) -> tensor<16x2xf32>
  return %0 : tensor<16x2xf32>
}

// -----

// A stencil, whose term has two inputs, at a byte budget of a quarter of
// its 8192-byte tensor: its answer must hold mask digits.
// BYTES: sparse derivation: unit 0
// BYTES: answer: {{[^|]*}}|{{.*[0-9].*}} price
// BYTES: re-price agrees
// REFUSED: answer: refused

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @stencil_answer_held(%a: tensor<64x32xf32>, %k: tensor<3x3xf32>) -> tensor<64x32xf32> {
  %0 = distributed.Term "stencil"(%a, %k) roles <([i, j], [k, l])->([i, j]) {i=64, j=32, k=3, l=3}> params {radius = 1, steps = 4} : (tensor<64x32xf32>, tensor<3x3xf32>) -> tensor<64x32xf32>
  return %0 : tensor<64x32xf32>
}

// -----

// A scan of 15 whose unheld contract digits are cut 5*3 offers every block
// skeleton and the one-term plan.
// CHECK: :[[@LINE+24]]:{{[0-9]+}}: remark: sparse derivation: unit 0
// CHECK-DAG: skeleton {{[0-9]+}}: base{{$}}
// CHECK-DAG: skeleton {{[0-9]+}}: block(3 : i64)
// CHECK-DAG: skeleton {{[0-9]+}}: block(5 : i64)
// CHECK: re-price agrees

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @scan_unheld_digits_recut(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
  %l0 = distributed.DeviceLocalAxis 5 : <5>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<5><5, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<5>, 5, 1>)
  %l1 = distributed.DeviceLocalAxis 3 : <3>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<3><3, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<5>, %s1 : !axis.factor_group<3>, %s2 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<15x2xf32>):
    %t = distributed.Term "scan"(%arg) roles <([i, j])->([i, j]) {i=15, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>} : (tensor<15x2xf32>) -> tensor<15x2xf32>
    distributed.DistributedYield (%t : tensor<15x2xf32>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xf32>
}
}

// -----

// A dft of 15 that reads 3*5 and writes 5*3, all unheld, offers both
// Cooley-Tukey splits and the one-term plan.
// CHECK: :[[@LINE+21]]:{{[0-9]+}}: remark: sparse derivation: unit 0
// CHECK-DAG: skeleton {{[0-9]+}}: base{{$}}
// CHECK-DAG: skeleton {{[0-9]+}}: block(array<i64: 3>)
// CHECK-DAG: skeleton {{[0-9]+}}: block(array<i64: 5>)
// CHECK: re-price agrees

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @dft_unheld_digits_recut(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %l0 = distributed.DeviceLocalAxis 3 : <3>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<3><3, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l1 = distributed.DeviceLocalAxis 5 : <5>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<5><5, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<5>, 5, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 0]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>, %s1 : !axis.factor_group<5>) {
  ^bb0(%arg: tensor<15xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [15] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0]] : unreduced_axes = []>]>} : (tensor<15xcomplex<f32>>) -> tensor<15xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<15xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}

// -----

// A scan of 30 cut 5*2*3 with the 2 held keeps the one-term plan refused:
// the held digit splits the unheld digits, which can't be recut across it.
// CHECK: :[[@LINE+25]]:{{[0-9]+}}: remark: sparse derivation: unit 0
// CHECK-NOT: skeleton {{[0-9]+}}: base{{$}}
// CHECK: re-price agrees

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @negative_scan_held_digit_splits_run(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f9 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s9 = axis.product (%f9 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %l0 = distributed.DeviceLocalAxis 5 : <5>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<5><5, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<5>, 5, 1>)
  %l1 = distributed.DeviceLocalAxis 3 : <3>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<3><3, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 3, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 3, 1], [2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<5>, %s1 : !axis.factor_group<3>, %s2 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<30x2xf32>):
    %t = distributed.Term "scan"(%arg) roles <([i, j])->([i, j]) {i=30, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3, 1], [2]] : unreduced_axes = []>]>} : (tensor<30x2xf32>) -> tensor<30x2xf32>
    distributed.DistributedYield (%t : tensor<30x2xf32>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xf32>
}
}

// -----

// Two scans of 6 cut 3*2, the first holding nothing and the second its 2:
// the second, read after the first, still offers the skeleton it offers alone.
// CHECK: :[[@LINE+36]]:{{[0-9]+}}: remark: sparse derivation: unit 1
// CHECK: skeleton {{[0-9]+}}: block(3 : i64)
// CHECK-NOT: remark:
// CHECK: re-price agrees

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @scan_skeletons_shared_across_holdings(%x: tensor<1x1xf32>) -> (tensor<1x1xf32>, tensor<1x1xf32>) {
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
  %ya = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[3, 4], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[3, 4], [2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<3>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<6x2xf32>):
    %t = distributed.Term "scan"(%arg) roles <([i, j])->([i, j]) {i=6, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3, 4], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3, 4], [2]] : unreduced_axes = []>]>} : (tensor<6x2xf32>) -> tensor<6x2xf32>
    distributed.DistributedYield (%t : tensor<6x2xf32>)
  } {distributed.derivation_unit}
  %yb = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<3>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<6x2xf32>):
    %t = distributed.Term "scan"(%arg) roles <([i, j])->([i, j]) {i=6, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>} : (tensor<6x2xf32>) -> tensor<6x2xf32>
    distributed.DistributedYield (%t : tensor<6x2xf32>)
  } {distributed.derivation_unit}
  return %ya, %yb : tensor<1x1xf32>, tensor<1x1xf32>
}
}

// -----

// A scan of 15 that reads 5*3 and writes 3*5, all unheld, offers the
// one-term plan, though its boundaries refine no key for frontier seeds.
// CHECK: :[[@LINE+23]]:{{[0-9]+}}: remark: sparse derivation: unit 0
// CHECK: skeleton {{[0-9]+}}: base{{$}}
// CHECK: contracts unkeyed {{[1-9][0-9]*}}
// CHECK: re-price agrees

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @scan_unheld_orders_differ_across_boundaries(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
  %l0 = distributed.DeviceLocalAxis 5 : <5>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<5><5, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<5>, 5, 1>)
  %l1 = distributed.DeviceLocalAxis 3 : <3>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<3><3, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[1, 0], [2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<5>, %s1 : !axis.factor_group<3>, %s2 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<15x2xf32>):
    %t = distributed.Term "scan"(%arg) roles <([i, j])->([i, j]) {i=15, j=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0], [2]] : unreduced_axes = []>]>} : (tensor<15x2xf32>) -> tensor<15x2xf32>
    distributed.DistributedYield (%t : tensor<15x2xf32>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xf32>
}
}

// -----

// A scan of 6 that reads 3*2 with the 2 held and writes 3*2 unheld holds one
// axis by different mesh digits, so it has no string on its key: it is
// derived from its rule seeds and still gets an answer.
// CHECK: :[[@LINE+29]]:{{[0-9]+}}: remark: sparse derivation: unit 0
// CHECK: answer: {{.*}} price
// CHECK: contracts unkeyed {{[1-9][0-9]*}}
// CHECK: re-price agrees

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @scan_held_and_unheld_cuts_differ(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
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

// -----

// A scan over operator axes of 5 then 3 whose unheld contract digits are
// cut 3*5 offers the one-term plan, recut across the axes' border.
// CHECK: :[[@LINE+22]]:{{[0-9]+}}: remark: sparse derivation: unit 0
// CHECK: skeleton {{[0-9]+}}: base{{$}}
// CHECK: re-price agrees

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @scan_unheld_digits_recut_across_axes(%x: tensor<1x1xf32>) -> tensor<1x1xf32> {
  %l0 = distributed.DeviceLocalAxis 3 : <3>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<3><3, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l1 = distributed.DeviceLocalAxis 5 : <5>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<5><5, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<5>, 5, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<3>, %s1 : !axis.factor_group<5>, %s2 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<15x2xf32>):
    %t = distributed.Term "scan"(%arg) roles <([i j, k])->([i j, k]) {i=5, j=3, k=2}> params {monoid = "affine"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>} : (tensor<15x2xf32>) -> tensor<15x2xf32>
    distributed.DistributedYield (%t : tensor<15x2xf32>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xf32>
}
}
