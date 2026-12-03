// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --verify-each "--distributed-print-kernel-costs=dump-kernel-modules-to=%t.dir" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COST
// RUN: ls %t.dir | count 2
// RUN: cat $(grep -L "dense<3>" %t.dir/*.mlir) | FileCheck %s --check-prefix=CUT22
// RUN: cat $(grep -l "dense<3>" %t.dir/*.mlir) | FileCheck %s --check-prefix=CUT32

// distributed-print-kernel-costs prices a kernel chunked along several
// digits: `extents` give the chunk count, and the chunk takes the digits the
// count reaches on output 0 from the named factor on. The chunk axis is cut
// into one mesh digit per digit taken, major-first.
//
// Each kernel adds an iota along its one dimension, so its base case builds
// the global index from the decoded coordinates: the real axis (2 devices),
// then the chunk axis's digits, each at its stride in the dimension. The
// chunk axis is the minor part of the partition id, id * K + chunk.

// A slot of two device-local factors of 2, chunked at 4: the chunk axis is
// cut 2·2 (id strides 2 and 1), the real axis at id stride 4. The global
// index is 8 * device + 4 * major + 2 * minor + position.
// COST: remark: kernel cost {{.*}} slots [d0:2][d1:2 d2:2]{{$}}
// CUT22-LABEL: func.func @kernel(
// CUT22-SAME: %{{.*}}: tensor<2xf32>, %[[ID:.*]]: tensor<ui32>) -> tensor<2xf32>
// CUT22-DAG: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CUT22-DAG: %[[TWO:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CUT22-DAG: %[[FOUR:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CUT22-DAG: %[[EIGHT:.*]] = stablehlo.constant dense<8> : tensor<i64>
// CUT22: %[[DEVICE:.*]] = stablehlo.convert %[[ID]]
// CUT22-NEXT: %[[QUOTIENT0:.*]] = stablehlo.divide %[[DEVICE]], %[[FOUR]]
// CUT22-NEXT: %[[HELD:.*]] = stablehlo.remainder %[[QUOTIENT0]], %[[TWO]]
// CUT22-NEXT: %[[QUOTIENT1:.*]] = stablehlo.divide %[[DEVICE]], %[[TWO]]
// CUT22-NEXT: %[[MAJOR:.*]] = stablehlo.remainder %[[QUOTIENT1]], %[[TWO]]
// CUT22-NEXT: %[[QUOTIENT2:.*]] = stablehlo.divide %[[DEVICE]], %[[ONE]]
// CUT22-NEXT: %[[MINOR:.*]] = stablehlo.remainder %[[QUOTIENT2]], %[[TWO]]
// CUT22-NEXT: stablehlo.multiply %[[HELD]], %[[EIGHT]]
// CUT22: stablehlo.multiply %[[MAJOR]], %[[FOUR]]
// CUT22: stablehlo.multiply %[[MINOR]], %[[TWO]]

// Factors of 3 and 2, chunked at 6 = [3, 2]: the chunk axis is cut 3·2 (id
// strides 2 and 1), the real axis at id stride 6. The global index is
// 12 * device + 4 * major + 2 * minor + position.
// COST: remark: kernel cost {{.*}} slots [d0:2][d1:3 d2:2]{{$}}
// CUT32-LABEL: func.func @kernel(
// CUT32-SAME: %{{.*}}: tensor<2xf32>, %[[ID:.*]]: tensor<ui32>) -> tensor<2xf32>
// CUT32-DAG: %[[ONE:.*]] = stablehlo.constant dense<1> : tensor<i64>
// CUT32-DAG: %[[TWO:.*]] = stablehlo.constant dense<2> : tensor<i64>
// CUT32-DAG: %[[THREE:.*]] = stablehlo.constant dense<3> : tensor<i64>
// CUT32-DAG: %[[FOUR:.*]] = stablehlo.constant dense<4> : tensor<i64>
// CUT32-DAG: %[[SIX:.*]] = stablehlo.constant dense<6> : tensor<i64>
// CUT32-DAG: %[[TWELVE:.*]] = stablehlo.constant dense<12> : tensor<i64>
// CUT32: %[[DEVICE:.*]] = stablehlo.convert %[[ID]]
// CUT32-NEXT: %[[QUOTIENT0:.*]] = stablehlo.divide %[[DEVICE]], %[[SIX]]
// CUT32-NEXT: %[[HELD:.*]] = stablehlo.remainder %[[QUOTIENT0]], %[[TWO]]
// CUT32-NEXT: %[[QUOTIENT1:.*]] = stablehlo.divide %[[DEVICE]], %[[TWO]]
// CUT32-NEXT: %[[MAJOR:.*]] = stablehlo.remainder %[[QUOTIENT1]], %[[THREE]]
// CUT32-NEXT: %[[QUOTIENT2:.*]] = stablehlo.divide %[[DEVICE]], %[[ONE]]
// CUT32-NEXT: %[[MINOR:.*]] = stablehlo.remainder %[[QUOTIENT2]], %[[TWO]]
// CUT32-NEXT: stablehlo.multiply %[[HELD]], %[[TWELVE]]
// CUT32: stablehlo.multiply %[[MAJOR]], %[[FOUR]]
// CUT32: stablehlo.multiply %[[MINOR]], %[[TWO]]

!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
func.func @main() {
  return
}
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
%f2 = axis.factor %p0 : !p0 <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!p0, 2, 1>)

%axis_4 = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
%l4_major = axis.factor %axis_4 : !distributed.device_local_axis<4> <2, 2>
%l4_minor = axis.factor %axis_4 : !distributed.device_local_axis<4> <2, 1>
%slot_4 = axis.product (%l4_major : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>, %l4_minor : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2xf32>
%r = distributed.DistributedKernel (%x : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_4 : !axis.factor_group<4>) {
^bb0(%arg: tensor<16xf32>):
  %c = stablehlo.iota dim = 0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<16xf32>
  %s = stablehlo.add %arg, %c {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<16xf32>
  distributed.DistributedYield (%s : tensor<16xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0, extents = array<i64: 2, 2>}}

%axis_6 = distributed.DeviceLocalAxis 6 : !distributed.device_local_axis<6>
%l6_major = axis.factor %axis_6 : !distributed.device_local_axis<6> <3, 2>
%l6_minor = axis.factor %axis_6 : !distributed.device_local_axis<6> <2, 1>
%slot_6 = axis.product (%l6_major : !axis.axis_factor<!distributed.device_local_axis<6>, 3, 2>, %l6_minor : !axis.axis_factor<!distributed.device_local_axis<6>, 2, 1>)
%y = stablehlo.constant dense<1.0> : tensor<2xf32>
%q = distributed.DistributedKernel (%y : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_6 : !axis.factor_group<6>) {
^bb0(%arg: tensor<24xf32>):
  %c = stablehlo.iota dim = 0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<24xf32>
  %s = stablehlo.add %arg, %c {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<24xf32>
  distributed.DistributedYield (%s : tensor<24xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0, extents = array<i64: 3, 2>}}
