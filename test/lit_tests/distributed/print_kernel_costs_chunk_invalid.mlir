// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-kernel-costs %s -o /dev/null

// A kernel's chunk (distributed.kernel_chunk) is input at the boundary, parsed
// from an attribute: a device-local factor of one of the kernel's slots, and
// with `extents`, the slot factors their product reaches on output 0 from it.

// The chunk attribute names a slot and a factor.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2xf32>
// expected-error@+1 {{distributed.kernel_chunk must be a dictionary with integer `slot` and `factor`}}
%negative_chunk_not_dictionary = distributed.DistributedKernel (%x : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %s = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 1}}

// -----

// The chunk names a factor the kernel has.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2xf32>
// expected-error@+1 {{the chunk names factor 1 of slot 1, which the kernel doesn't have}}
%negative_chunk_missing_factor = distributed.DistributedKernel (%x : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %s = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 1}}

// -----

// A chunk's `extents` are extents of at least 2.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2xf32>
// expected-error@+1 {{the chunk's `extents` must be a non-empty array<i64> of extents of at least 2}}
%negative_chunk_extents_invalid = distributed.DistributedKernel (%x : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %s = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0, extents = array<i64: 1>}}

// -----

// A chunk's `extents` multiply within 64 bits.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2xf32>
// expected-error@+1 {{the chunk's `extents` multiply past 64 bits}}
%negative_chunk_extents_overflow = distributed.DistributedKernel (%x : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %s = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0, extents = array<i64: 4611686018427387904, 4>}}

// -----

// The digits from the chunk's factor on must reach the count.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2xf32>
// expected-error@+1 {{the chunk doesn't reach 8 chunks on output 0: the digits give only 4 of 8 chunks}}
%negative_chunk_digits_run_out = distributed.DistributedKernel (%x : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %s = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0, extents = array<i64: 8>}}

// -----

// Every digit a chunk takes is a slot factor, not a dimension's remainder.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2xf32>
// expected-error@+1 {{the chunk reaches a dimension's remainder on output 0, which no slot of the kernel holds}}
%negative_chunk_takes_remainder = distributed.DistributedKernel (%x : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %s = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0, extents = array<i64: 2, 2>}}

// -----

// A chunk of several digits is read from its factor on output 0.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2xf32>
// expected-error@+1 {{with `extents`, the chunk's factor must be a digit of output 0, where its digits are read}}
%negative_chunk_factor_not_on_output = distributed.DistributedKernel (%x : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %s = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0, extents = array<i64: 2>}}

// -----

// The chunk digit is device-local: a factor a mesh digit holds is no chunk.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2xf32>
// expected-error@+1 {{the chunk's factor must be device-local, of extent at least 2}}
%negative_chunk_mesh_factor = distributed.DistributedKernel (%x : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %s = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 0, factor = 0}}

// -----

// A derivation unit is chunked by its terms.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2xf32>
// expected-error@+1 {{a derivation unit is chunked by its terms, not as a kernel}}
%negative_chunk_unit = distributed.DistributedKernel (%x : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %s = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.derivation_unit, distributed.kernel_chunk = {slot = 1, factor = 0}}

// -----

// A held srt_swap term kernel chunked along its swapped digit: the swap
// communicates over that digit.
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
%f0 = axis.factor %p0 : !p0 <2, 1>
%held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
%l1 = distributed.DeviceLocalAxis 2 : <2>
%f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
%local = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%y = stablehlo.constant dense<1.0> : tensor<1x2xf32>
// expected-error@+1 {{the chunk is not independent: `distributed.Term`: the chunk digit of input 0 lies on operator axis 0, which is communicate}}
%s = distributed.DistributedKernel (%y : tensor<1x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>
  -> (tensor<1x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>
  axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<2>) {
^bb0(%arg0: tensor<2x4xf32>):
  %t = distributed.Term "srt_swap"(%arg0) roles <([i, j])->([i, j]) {i=2, j=4}> params {descending = true} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>} : (tensor<2x4xf32>) -> tensor<2x4xf32>
  distributed.DistributedYield (%t : tensor<2x4xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0}}

// -----

// A reduce over a dimension that holds the chunked factor: each chunk would
// leave a partial sum that nothing combines.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2x1xf32>
// expected-error@+1 {{the chunk is not independent: `stablehlo.reduce`: the chunk digit of input 0 lies on operator axis 0, which is reduce(add)}}
%r = distributed.DistributedKernel (%x : tensor<2x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>
  -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<4x2xf32>):
  %z = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<0.0> : tensor<f32>
  %s = stablehlo.reduce(%arg init: %z) applies stablehlo.add across dimensions = [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<4x2xf32>, tensor<f32>) -> tensor<2xf32>
  distributed.DistributedYield (%s : tensor<2xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0}}

// -----

// A body op with neither a registered kind nor a Shardy rule can't be shown
// free along the chunk.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [] {axis_bandwidths = [], axis_latencies = [], device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<4xf32>
// expected-error@+1 {{the chunk is not independent: `stablehlo.custom_call` has no grammar description}}
%r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  axes (%slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  // expected-warning@+1 {{custom call @foo is unknown to SDY sharding rule registry}}
  %s = stablehlo.custom_call @foo(%arg) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<8xf32>) -> tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 0, factor = 0}}

// -----

// A body op without its shardings can't be read at the chunk.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [] {axis_bandwidths = [], axis_latencies = [], device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<4xf32>
// expected-error@+1 {{the chunk is not independent: `stablehlo.negate` has no distributed.argument_shardings and distributed.output_shardings to read the chunk from}}
%r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  axes (%slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %s = stablehlo.negate %arg : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 0, factor = 0}}

// -----

// A stablehlo.if whose branch reduces a chunk-carrying value it captures: the
// if's own shardings and rule don't see the capture, so nothing shows it free.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<4xf32>
// expected-error@+1 {{the chunk is not independent: `stablehlo.if` reads a value that carries the chunk inside its regions}}
%r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>
  -> (tensor<f32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %t = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<true> : tensor<i1>
  %z = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<0.0> : tensor<f32>
  %i = "stablehlo.if"(%t) ({
    %s = stablehlo.reduce(%arg init: %z) applies stablehlo.add across dimensions = [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    stablehlo.return %s : tensor<f32>
  }, {
    stablehlo.return %z : tensor<f32>
  }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} : (tensor<i1>) -> tensor<f32>
  distributed.DistributedYield (%i : tensor<f32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0}}


// -----

// The same capture by a stablehlo.case branch.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<4xf32>
// expected-error@+1 {{the chunk is not independent: `stablehlo.case` reads a value that carries the chunk inside its regions}}
%r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>
  -> (tensor<f32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %t = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<0> : tensor<i32>
  %z = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<0.0> : tensor<f32>
  %i = "stablehlo.case"(%t) ({
    %s = stablehlo.reduce(%arg init: %z) applies stablehlo.add across dimensions = [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
    stablehlo.return %s : tensor<f32>
  }, {
    stablehlo.return %z : tensor<f32>
  }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} : (tensor<i32>) -> tensor<f32>
  distributed.DistributedYield (%i : tensor<f32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0}}


// -----

// A reshape whose base case lowers the chunk's placement only if both sides
// place the chunk digit at the same position, which they don't here.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<2x2xf32>
// expected-error@+1 {{the chunk is not independent: `stablehlo.reshape`: its base case doesn't admit the chunk}}
%r = distributed.DistributedKernel (%x : tensor<2x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = []>]>
  -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<2x4xf32>):
  %m = stablehlo.reshape %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>} : (tensor<2x4xf32>) -> tensor<8xf32>
  distributed.DistributedYield (%m : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0}}


// -----

// A kernel output that drops the chunk its yielded value carries would join
// the chunks.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<4xf32>
// expected-error@+1 {{the chunk is not independent: output 0 of the kernel doesn't carry the chunk its value carries}}
%r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>
  -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %n = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%n : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0}}

// -----

// The chunk axis marker belongs to the mesh copies pricing builds; a
// program's mesh carrying it is refused.
// expected-error@+1 {{a program's mesh can't carry distributed.chunk_axis, which marks a kernel's chunk mesh}}
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [] {distributed.chunk_axis, axis_bandwidths = [], axis_latencies = [], device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<4xf32>
%r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  axes (%slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %s = stablehlo.negate %arg {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 0, factor = 0}}

// -----

// A random number generator draws every chunk from the same state, so a kernel
// holding one carries no chunk, whatever its shardings say.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [] {axis_bandwidths = [], axis_latencies = [], device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1> : tensor<2xui64>
// expected-error@+1 {{the chunk is not independent: `stablehlo.rng_bit_generator` generates random numbers from a state every chunk would share}}
%r = distributed.DistributedKernel (%x : tensor<2xui64>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
  -> (tensor<4xui32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  axes (%slot_local : !axis.factor_group<2>) {
^bb0(%state: tensor<2xui64>):
  %next, %bits = "stablehlo.rng_bit_generator"(%state) {rng_algorithm = #stablehlo<rng_algorithm DEFAULT>, distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<2xui64>) -> (tensor<2xui64>, tensor<8xui32>)
  distributed.DistributedYield (%bits : tensor<8xui32>)
} {distributed.kernel_chunk = {slot = 0, factor = 0}}

// -----

// The same for stablehlo.rng, which reads no explicit state.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [] {axis_bandwidths = [], axis_latencies = [], device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<4xf32>
// expected-error@+1 {{the chunk is not independent: `stablehlo.rng` generates random numbers from a state every chunk would share}}
%r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  axes (%slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %low = stablehlo.constant dense<0.0> : tensor<f32>
  %high = stablehlo.constant dense<1.0> : tensor<f32>
  %shape = stablehlo.constant dense<8> : tensor<1xi64>
  %u = stablehlo.rng %low, %high, %shape, distribution = UNIFORM : (tensor<f32>, tensor<f32>, tensor<1xi64>) -> tensor<8xf32>
  %s = stablehlo.add %arg, %u {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 0, factor = 0}}

// -----

// An op with memory effects, here a custom call with side effects, would
// repeat them once per chunk.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [] {axis_bandwidths = [], axis_latencies = [], device_flops = 1.0e9, device_mem_bandwidth = 1.0e10}
%axis_l = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%l2 = axis.factor %axis_l : !distributed.device_local_axis<2> <2, 1>
%slot_local = axis.product (%l2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<4xf32>
// expected-error@+1 {{the chunk is not independent: `stablehlo.custom_call` may have memory effects that every chunk would repeat}}
%r = distributed.DistributedKernel (%x : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
  axes (%slot_local : !axis.factor_group<2>) {
^bb0(%arg: tensor<8xf32>):
  %s = stablehlo.custom_call @foo(%arg) {has_side_effect = true, distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<8xf32>) -> tensor<8xf32>
  distributed.DistributedYield (%s : tensor<8xf32>)
} {distributed.kernel_chunk = {slot = 0, factor = 0}}

// -----

// The kernel must be independent along every digit the chunk takes: here the
// second, which a reverse reorders.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
%p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
%f2 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
%axis_i = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%li = axis.factor %axis_i : !distributed.device_local_axis<2> <2, 1>
%axis_j = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
%lj = axis.factor %axis_j : !distributed.device_local_axis<2> <2, 1>
%slot_held = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
%slot_i = axis.product (%li : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%slot_j = axis.product (%lj : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
%x = stablehlo.constant dense<1.0> : tensor<1x2xf32>
// expected-error@+1 {{the chunk is not independent: `stablehlo.reverse`}}
%negative_chunk_second_digit_reversed = distributed.DistributedKernel (%x : tensor<1x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
  -> (tensor<1x2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
  axes (%slot_held : !axis.factor_group<2>, %slot_i : !axis.factor_group<2>, %slot_j : !axis.factor_group<2>) {
^bb0(%arg: tensor<4x4xf32>):
  %s = stablehlo.reverse %arg, dims = [1] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>} : tensor<4x4xf32>
  distributed.DistributedYield (%s : tensor<4x4xf32>)
} {distributed.kernel_chunk = {slot = 1, factor = 0, extents = array<i64: 2, 2>}}
