// RUN: enzymexlamlir-opt --verify-each --distributed-print-kernel-costs %s 2>&1 | FileCheck %s --check-prefix=COST
// RUN: enzymexlamlir-opt --verify-each --refine-partitioning-slots --distributed-per-device-lowering --hoist-kernel-partition-id --distributed-annotate-kernel-latency %s | FileCheck %s --check-prefix=LATENCY

// distributed-print-kernel-costs prices each kernel by lowering it alone, and
// caches the price under the kernel's text, shardings and canonical slots (the
// slot factors with mesh digits renumbered by first appearance). The same
// module goes through refine-partitioning-slots, per-device lowering,
// hoisting of partition_id and annotate-kernel-latency by the second RUN line.
// The LATENCY lines before each kernel list its ops' nonzero latencies, which
// sum to the cost the COST line prints for it.
//
// The mesh has 2 x 2 devices at 1 FLOP/ns and 10 bytes/ns. Kernels are priced
// in order and the cache is shared, so the statistics at the end show which
// ones hit.

distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
func.func @main() {
  return
}
%p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>

// A constant whose dimension of 8 lists a device-local factor major to a mesh
// digit on physical axis 0: a strided layout, so each device slices the
// literal at an offset computed from its partition id.
%f0_strided = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
%l_strided_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l_strided = axis.factor %l_strided_axis : !distributed.device_local_axis<2> <2, 1>
%slot_strided = axis.product (%l_strided : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f0_strided : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
// LATENCY: distributed.DistributedKernel
// LATENCY: stablehlo.convert {{.*}}distributed.latency = 1.200000e+00
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// LATENCY: stablehlo.divide {{.*}}distributed.latency = 2.400000e+00
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// LATENCY: stablehlo.remainder {{.*}}distributed.latency = 2.400000e+00
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// LATENCY: stablehlo.dynamic_slice {{.*}}distributed.latency = 7.200000e+00
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// COST: remark: kernel cost 13.200 slots [L2 d0:2]{{$}}
%strided_axis0 = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  axes (%slot_strided : !axis.factor_group<4>) {
  %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
  distributed.DistributedYield (%c : tensor<8xf32>)
}

// The same kernel with its digit on physical axis 1: the key doesn't depend
// on which axis holds a digit, so this hits and costs the same.
%f1_strided = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
%l_moved_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l_moved = axis.factor %l_moved_axis : !distributed.device_local_axis<2> <2, 1>
%slot_moved = axis.product (%l_moved : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f1_strided : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
// LATENCY: distributed.DistributedKernel
// LATENCY: stablehlo.convert {{.*}}distributed.latency = 1.200000e+00
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// LATENCY: stablehlo.divide {{.*}}distributed.latency = 2.400000e+00
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// LATENCY: stablehlo.remainder {{.*}}distributed.latency = 2.400000e+00
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// LATENCY: stablehlo.dynamic_slice {{.*}}distributed.latency = 7.200000e+00
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// COST: remark: kernel cost 13.200 slots [L2 d0:2] cached
%strided_axis1 = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  axes (%slot_moved : !axis.factor_group<4>) {
  %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
  distributed.DistributedYield (%c : tensor<8xf32>)
}

// The same constant with the digit major to the device-local factor: the
// slot's local digit structure differs, so this misses. Its base case slices
// it the same way, at the same cost.
%f0_contiguous = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
%l_contiguous_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l_contiguous = axis.factor %l_contiguous_axis : !distributed.device_local_axis<2> <2, 1>
%slot_contiguous = axis.product (%f0_contiguous : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %l_contiguous : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
// LATENCY: distributed.DistributedKernel
// LATENCY: stablehlo.convert {{.*}}distributed.latency = 1.200000e+00
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// LATENCY: stablehlo.divide {{.*}}distributed.latency = 2.400000e+00
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// LATENCY: stablehlo.remainder {{.*}}distributed.latency = 2.400000e+00
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// LATENCY: stablehlo.dynamic_slice {{.*}}distributed.latency = 7.200000e+00
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// COST: remark: kernel cost 13.200 slots [d0:2 L2]{{$}}
%contiguous_axis0 = distributed.DistributedKernel () #distributed.indexed_tensor_sharding_per_value<[]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  axes (%slot_contiguous : !axis.factor_group<4>) {
  %c = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} dense<[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<8xf32>
  distributed.DistributedYield (%c : tensor<8xf32>)
}

// A negate of an 8x8 tensor with its dimension 0 held by physical axis 0.
%f0_rows = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
%slot_rows = axis.product (%f0_rows : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
%rows_input = stablehlo.constant dense<1.0> : tensor<4x8xf32>
// LATENCY: distributed.DistributedKernel
// LATENCY: stablehlo.negate {{.*}}distributed.latency = 3.200000e+01
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// COST: remark: kernel cost 32.000 slots [d0:2]{{$}}
%rows_axis0 = distributed.DistributedKernel (%rows_input : tensor<4x8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
  -> (tensor<4x8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
  axes (%slot_rows : !axis.factor_group<2>) {
^bb0(%arg0: tensor<8x8xf32>):
  %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : tensor<8x8xf32>
  distributed.DistributedYield (%n : tensor<8x8xf32>)
}

// The same negate with dimension 1 held instead: the shardings differ, so the
// kernel is a different one even though its canonical slots are equal.
%f0_columns = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
%slot_columns = axis.product (%f0_columns : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
%columns_input = stablehlo.constant dense<1.0> : tensor<8x4xf32>
// LATENCY: distributed.DistributedKernel
// LATENCY: stablehlo.negate {{.*}}distributed.latency = 3.200000e+01
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// COST: remark: kernel cost 32.000 slots [d0:2]{{$}}
%columns_axis0 = distributed.DistributedKernel (%columns_input : tensor<8x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>
  -> (tensor<8x4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>
  axes (%slot_columns : !axis.factor_group<2>) {
^bb0(%arg0: tensor<8x8xf32>):
  %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [0]] : unreduced_axes = []>]>} : tensor<8x8xf32>
  distributed.DistributedYield (%n : tensor<8x8xf32>)
}

// The row-held negate with its digit on physical axis 1: a hit.
%f1_rows = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
%slot_rows_moved = axis.product (%f1_rows : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%rows_moved_input = stablehlo.constant dense<1.0> : tensor<4x8xf32>
// LATENCY: distributed.DistributedKernel
// LATENCY: stablehlo.negate {{.*}}distributed.latency = 3.200000e+01
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// COST: remark: kernel cost 32.000 slots [d0:2] cached
%rows_axis1 = distributed.DistributedKernel (%rows_moved_input : tensor<4x8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
  -> (tensor<4x8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>
  axes (%slot_rows_moved : !axis.factor_group<2>) {
^bb0(%arg0: tensor<8x8xf32>):
  %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], []] : unreduced_axes = []>]>} : tensor<8x8xf32>
  distributed.DistributedYield (%n : tensor<8x8xf32>)
}

// A negate of a dimension of 32 listing a mesh digit, a device-local factor and
// another mesh digit, each in its own slot.
%f0_sandwich = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
%l_sandwich_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l_sandwich = axis.factor %l_sandwich_axis : !distributed.device_local_axis<2> <2, 1>
%f1_sandwich = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
%slot_sandwich_high = axis.product (%f0_sandwich : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
%slot_sandwich_local = axis.product (%l_sandwich : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%slot_sandwich_low = axis.product (%f1_sandwich : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_sandwich = axis.product (%f0_sandwich : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>, %l_sandwich : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f1_sandwich : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%sandwich_global = stablehlo.constant dense<1.0> : tensor<32xf32>
%sandwich_input = distributed.CastGlobalToLocal %sandwich_global axes (%slot_sandwich : !axis.factor_group<8>) : tensor<32xf32> -> tensor<4xf32>
// LATENCY: distributed.DistributedKernel
// LATENCY: stablehlo.negate {{.*}}distributed.latency = 8.000000e+00
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// COST: remark: kernel cost 8.000 slots [d0:2][L2][d1:2]{{$}}
%sandwich = distributed.DistributedKernel (%sandwich_input : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
  -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
  axes (%slot_sandwich_high : !axis.factor_group<2>, %slot_sandwich_local : !axis.factor_group<2>, %slot_sandwich_low : !axis.factor_group<2>) {
^bb0(%arg0: tensor<32xf32>):
  %n = stablehlo.negate %arg0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : tensor<32xf32>
  distributed.DistributedYield (%n : tensor<32xf32>)
}

// A contraction whose contracting dimension is held by a mesh digit and
// a device-local factor of 8, which the dot_general sums on each device.
%f0_dot = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
%f1_dot = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
%l_dot_axis = distributed.DeviceLocalAxis 8 : !distributed.device_local_axis<8>
%l_dot = axis.factor %l_dot_axis : !distributed.device_local_axis<8> <8, 1>
%slot_dot_batch = axis.product (%f0_dot : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
%slot_dot_summed = axis.product (%f1_dot : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %l_dot : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
%slot_dot_contracted = axis.product (%f1_dot : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %l_dot : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
%dot_x_global = stablehlo.constant dense<1.0> : tensor<2x16xf32>
%dot_w_global = stablehlo.constant dense<1.0> : tensor<16xf32>
%dot_x = distributed.CastGlobalToLocal %dot_x_global axes (%slot_dot_batch : !axis.factor_group<2>, %slot_dot_contracted : !axis.factor_group<16>) : tensor<2x16xf32> -> tensor<1x1xf32>
%dot_w = distributed.CastGlobalToLocal %dot_w_global axes (%slot_dot_contracted : !axis.factor_group<16>) : tensor<16xf32> -> tensor<1xf32>
// LATENCY: distributed.DistributedKernel
// LATENCY: stablehlo.dot_general {{.*}}distributed.latency = 1.600000e+01
// LATENCY-NOT: distributed.latency = {{[1-9]}}
// COST: remark: kernel cost 16.000 slots [d0:2][d1:2 L8]{{$}}
%dot = distributed.DistributedKernel (%dot_x : tensor<1x1xf32>, %dot_w : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[1]] : unreduced_axes = []>]>
  -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  axes (%slot_dot_batch : !axis.factor_group<2>, %slot_dot_summed : !axis.factor_group<16>) {
^bb0(%arg0: tensor<2x16xf32>, %arg1: tensor<16xf32>):
  %d = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<2x16xf32>, tensor<16xf32>) -> tensor<2xf32>
  distributed.DistributedYield (%d : tensor<2xf32>)
}
