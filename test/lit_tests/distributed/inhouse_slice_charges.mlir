// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-compute-cost %s -o /dev/null

// Ops that read or write only part of a buffer are charged for that part
// (ComputeCost.h, R3). F = M = 100 per ns, so each time is bytes / 100.

// A gather of 8 rows of a 512x64 f32 table reads at most what it returns:
// 2 * result + indices = 2 * 2048 + 32 = 4128, not the whole 128 KiB table.
// expected-remark @below {{compute cost: total=41.28 over 1 kernels, 1 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @gather_rows(%table: tensor<512x64xf32>, %ids: tensor<8x1xi32>) -> tensor<8x64xf32> {
    %r = distributed.DistributedKernel (%table : tensor<512x64xf32>, %ids : tensor<8x1xi32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<8x64xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%t: tensor<512x64xf32>, %x: tensor<8x1xi32>):
      // expected-remark @below {{flops=0 bytes=4128 time=41.28}}
      %g = "stablehlo.gather"(%t, %x) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 64>}> : (tensor<512x64xf32>, tensor<8x1xi32>) -> tensor<8x64xf32>
      distributed.DistributedYield (%g : tensor<8x64xf32>)
    }
    return %r : tensor<8x64xf32>
  }
}

// -----

// A dynamic_update_slice into a value produced in the kernel and read by
// nothing else writes in place: 2 * update = 2 * 128 = 256. The negate
// producing it costs 2 * 512 = 1024.
// expected-remark @below {{compute cost: total=12.8 over 1 kernels, 2 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @dynamic_update_slice_in_place(%buf: tensor<8x16xf32>, %update: tensor<2x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
    %r = distributed.DistributedKernel (%buf : tensor<8x16xf32>, %update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<8x16xf32>, %u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=128 bytes=1024 time=10.24}}
      %n = stablehlo.negate %b : tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=256 time=2.56}}
      %w = stablehlo.dynamic_update_slice %n, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      distributed.DistributedYield (%w : tensor<8x16xf32>)
    }
    return %r : tensor<8x16xf32>
  }
}

// -----

// A dynamic_update_slice into a kernel argument, even one nothing else reads,
// copies it (no donation): operand + update + 2 indices + result =
// 512 + 128 + 8 + 512 = 1160.
// expected-remark @below {{compute cost: total=11.6 over 1 kernels, 1 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @negative_dynamic_update_slice_on_argument(%buf: tensor<8x16xf32>, %update: tensor<2x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
    %r = distributed.DistributedKernel (%buf : tensor<8x16xf32>, %update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<8x16xf32>, %u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=0 bytes=1160 time=11.6}}
      %w = stablehlo.dynamic_update_slice %b, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      distributed.DistributedYield (%w : tensor<8x16xf32>)
    }
    return %r : tensor<8x16xf32>
  }
}

// -----

// A dynamic_update_slice into a value the kernel also yields copies it and
// pays 1160 as above. The negate producing it costs 2 * 512 = 1024.
// expected-remark @below {{compute cost: total=21.84 over 1 kernels, 2 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @negative_dynamic_update_slice_shared_operand(%buf: tensor<8x16xf32>, %update: tensor<2x16xf32>, %i: tensor<i32>) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
    %r:2 = distributed.DistributedKernel (%buf : tensor<8x16xf32>, %update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>, tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<8x16xf32>, %u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=128 bytes=1024 time=10.24}}
      %n = stablehlo.negate %b : tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=1160 time=11.6}}
      %w = stablehlo.dynamic_update_slice %n, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      distributed.DistributedYield (%w : tensor<8x16xf32>, %n : tensor<8x16xf32>)
    }
    return %r#0, %r#1 : tensor<8x16xf32>, tensor<8x16xf32>
  }
}

// -----

// The in-place rule looks through a free reshape of a value the kernel
// produces: the update still costs 2 * 128 = 256.
// expected-remark @below {{compute cost: total=12.8 over 1 kernels, 3 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @dynamic_update_slice_in_place_through_reshape(%buf: tensor<128xf32>, %update: tensor<2x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
    %r = distributed.DistributedKernel (%buf : tensor<128xf32>, %update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<128xf32>, %u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=128 bytes=1024 time=10.24}}
      %n = stablehlo.negate %b : tensor<128xf32>
      // expected-remark @below {{flops=0 bytes=0 time=0}}
      %s = stablehlo.reshape %n : (tensor<128xf32>) -> tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=256 time=2.56}}
      %w = stablehlo.dynamic_update_slice %s, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      distributed.DistributedYield (%w : tensor<8x16xf32>)
    }
    return %r : tensor<8x16xf32>
  }
}

// -----

// A free reshape of a kernel argument aliases the argument, so the update
// still copies it and pays 1160.
// expected-remark @below {{compute cost: total=11.6 over 1 kernels, 2 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @negative_dynamic_update_slice_reshaped_argument(%buf: tensor<128xf32>, %update: tensor<2x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
    %r = distributed.DistributedKernel (%buf : tensor<128xf32>, %update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<128xf32>, %u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=0 bytes=0 time=0}}
      %s = stablehlo.reshape %b : (tensor<128xf32>) -> tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=1160 time=11.6}}
      %w = stablehlo.dynamic_update_slice %s, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      distributed.DistributedYield (%w : tensor<8x16xf32>)
    }
    return %r : tensor<8x16xf32>
  }
}

// -----

// A constant is free, so nothing pays for writing its buffer; an update into
// it pays the copy, 1160.
// expected-remark @below {{compute cost: total=11.6 over 1 kernels, 2 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @negative_dynamic_update_slice_on_constant(%update: tensor<2x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
    %r = distributed.DistributedKernel (%update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=0 bytes=0 time=0}}
      %z = stablehlo.constant dense<0.000000e+00> : tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=1160 time=11.6}}
      %w = stablehlo.dynamic_update_slice %z, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      distributed.DistributedYield (%w : tensor<8x16xf32>)
    }
    return %r : tensor<8x16xf32>
  }
}

// -----

// The decode pattern: a slice reads the buffer the update overwrites but
// doesn't depend on the update, so it can run first (XLA's copy insertion
// orders it so) even though it comes after the update here. The update is in
// place: 2 * 128 = 256. The negate costs 1024 and the slice 2 * 128 = 256.
// expected-remark @below {{compute cost: total=15.36 over 1 kernels, 3 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @dynamic_update_slice_in_place_reader_first(%buf: tensor<8x16xf32>, %update: tensor<2x16xf32>, %i: tensor<i32>) -> (tensor<8x16xf32>, tensor<2x16xf32>) {
    %r:2 = distributed.DistributedKernel (%buf : tensor<8x16xf32>, %update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>, tensor<2x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<8x16xf32>, %u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=128 bytes=1024 time=10.24}}
      %n = stablehlo.negate %b : tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=256 time=2.56}}
      %w = stablehlo.dynamic_update_slice %n, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=256 time=2.56}}
      %s = stablehlo.slice %n [2:4, 0:16] : (tensor<8x16xf32>) -> tensor<2x16xf32>
      distributed.DistributedYield (%w : tensor<8x16xf32>, %s : tensor<2x16xf32>)
    }
    return %r#0, %r#1 : tensor<8x16xf32>, tensor<2x16xf32>
  }
}

// -----

// A reader of the overwritten buffer that depends on the update, here through
// a negate of its result, must run after it, so the update copies the buffer
// and pays 1160. The negates cost 1024 each and the add 128 flops over
// 3 * 512 bytes.
// expected-remark @below {{compute cost: total=47.44 over 1 kernels, 4 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @negative_dynamic_update_slice_reader_after_update(%buf: tensor<8x16xf32>, %update: tensor<2x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
    %r = distributed.DistributedKernel (%buf : tensor<8x16xf32>, %update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<8x16xf32>, %u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=128 bytes=1024 time=10.24}}
      %n = stablehlo.negate %b : tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=1160 time=11.6}}
      %w = stablehlo.dynamic_update_slice %n, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      // expected-remark @below {{flops=128 bytes=1024 time=10.24}}
      %v = stablehlo.negate %w : tensor<8x16xf32>
      // expected-remark @below {{flops=128 bytes=1536 time=15.36}}
      %a = stablehlo.add %n, %v : tensor<8x16xf32>
      distributed.DistributedYield (%a : tensor<8x16xf32>)
    }
    return %r : tensor<8x16xf32>
  }
}

// -----

// The search for readers goes through an optimization_barrier, which passes
// the buffer on: the add reads it through the barrier and depends on the
// update, so the update copies and pays 1160. The negate costs 1024, the
// barrier nothing and the add 128 flops over 3 * 512 bytes.
// expected-remark @below {{compute cost: total=37.2 over 1 kernels, 4 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @negative_dynamic_update_slice_reader_through_barrier(%buf: tensor<8x16xf32>, %update: tensor<2x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
    %r = distributed.DistributedKernel (%buf : tensor<8x16xf32>, %update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<8x16xf32>, %u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=128 bytes=1024 time=10.24}}
      %n = stablehlo.negate %b : tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=0 time=0}}
      %o:2 = stablehlo.optimization_barrier %n, %b : tensor<8x16xf32>, tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=1160 time=11.6}}
      %w = stablehlo.dynamic_update_slice %n, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      // expected-remark @below {{flops=128 bytes=1536 time=15.36}}
      %a = stablehlo.add %o#0, %w : tensor<8x16xf32>
      distributed.DistributedYield (%a : tensor<8x16xf32>)
    }
    return %r : tensor<8x16xf32>
  }
}

// -----

// A chain of updates of a kernel argument copies the argument once, at the
// first update (1160). The second update is in place (256) although a slice
// of its operand follows it, as the slice can run first. The slice costs
// 2 * 128 = 256.
// expected-remark @below {{compute cost: total=16.72 over 1 kernels, 3 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @dynamic_update_slice_argument_chain(%buf: tensor<8x16xf32>, %update: tensor<2x16xf32>, %i: tensor<i32>) -> (tensor<8x16xf32>, tensor<2x16xf32>) {
    %r:2 = distributed.DistributedKernel (%buf : tensor<8x16xf32>, %update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>, tensor<2x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<8x16xf32>, %u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=0 bytes=1160 time=11.6}}
      %w1 = stablehlo.dynamic_update_slice %b, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=256 time=2.56}}
      %w2 = stablehlo.dynamic_update_slice %w1, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=256 time=2.56}}
      %s = stablehlo.slice %w1 [2:4, 0:16] : (tensor<8x16xf32>) -> tensor<2x16xf32>
      distributed.DistributedYield (%w2 : tensor<8x16xf32>, %s : tensor<2x16xf32>)
    }
    return %r#0, %r#1 : tensor<8x16xf32>, tensor<2x16xf32>
  }
}

// -----

// Of two updates of one buffer, one must copy it: the later is in place
// (256) and the earlier copies (1160). The negate costs 1024.
// expected-remark @below {{compute cost: total=24.4 over 1 kernels, 3 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @dynamic_update_slice_two_updates_of_one_buffer(%buf: tensor<8x16xf32>, %update: tensor<2x16xf32>, %i: tensor<i32>) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
    %r:2 = distributed.DistributedKernel (%buf : tensor<8x16xf32>, %update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>, tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<8x16xf32>, %u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=128 bytes=1024 time=10.24}}
      %n = stablehlo.negate %b : tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=1160 time=11.6}}
      %w1 = stablehlo.dynamic_update_slice %n, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=256 time=2.56}}
      %w2 = stablehlo.dynamic_update_slice %n, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      distributed.DistributedYield (%w1 : tensor<8x16xf32>, %w2 : tensor<8x16xf32>)
    }
    return %r#0, %r#1 : tensor<8x16xf32>, tensor<8x16xf32>
  }
}
// -----

// When the later of two updates of one buffer must copy it (the add reads the
// buffer and depends on it), the earlier one writes in place: it can run
// after the add. The negate costs 1024, the updates 256 and 1160, and the add
// 128 flops over 3 * 512 bytes.
// expected-remark @below {{compute cost: total=39.76 over 1 kernels, 4 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @dynamic_update_slice_two_updates_later_copies(%buf: tensor<8x16xf32>, %update: tensor<2x16xf32>, %i: tensor<i32>) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
    %r:2 = distributed.DistributedKernel (%buf : tensor<8x16xf32>, %update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>, tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<8x16xf32>, %u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=128 bytes=1024 time=10.24}}
      %n = stablehlo.negate %b : tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=256 time=2.56}}
      %w1 = stablehlo.dynamic_update_slice %n, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=1160 time=11.6}}
      %w2 = stablehlo.dynamic_update_slice %n, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      // expected-remark @below {{flops=128 bytes=1536 time=15.36}}
      %a = stablehlo.add %n, %w2 : tensor<8x16xf32>
      distributed.DistributedYield (%w1 : tensor<8x16xf32>, %a : tensor<8x16xf32>)
    }
    return %r#0, %r#1 : tensor<8x16xf32>, tensor<8x16xf32>
  }
}

// -----

// A buffer the kernel returns through a reshape is read by the return, so
// the update copies it and pays 1160. The negate costs 1024.
// expected-remark @below {{compute cost: total=21.84 over 1 kernels, 3 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @negative_dynamic_update_slice_returned_through_reshape(%buf: tensor<8x16xf32>, %update: tensor<2x16xf32>, %i: tensor<i32>) -> (tensor<8x16xf32>, tensor<128xf32>) {
    %r:2 = distributed.DistributedKernel (%buf : tensor<8x16xf32>, %update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>, tensor<128xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<8x16xf32>, %u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=128 bytes=1024 time=10.24}}
      %n = stablehlo.negate %b : tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=0 time=0}}
      %s = stablehlo.reshape %n : (tensor<8x16xf32>) -> tensor<128xf32>
      // expected-remark @below {{flops=0 bytes=1160 time=11.6}}
      %w = stablehlo.dynamic_update_slice %n, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      distributed.DistributedYield (%w : tensor<8x16xf32>, %s : tensor<128xf32>)
    }
    return %r#0, %r#1 : tensor<8x16xf32>, tensor<128xf32>
  }
}

// -----

// The walk back to the buffer's producer goes through an
// optimization_barrier, which passes each operand on to its own result, so
// the update of the barrier's result is in place (256). The negate costs
// 1024 and the barrier nothing.
// expected-remark @below {{compute cost: total=12.8 over 1 kernels, 3 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @dynamic_update_slice_in_place_through_barrier(%buf: tensor<8x16xf32>, %update: tensor<2x16xf32>, %i: tensor<i32>) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
    %r:2 = distributed.DistributedKernel (%buf : tensor<8x16xf32>, %update : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
      -> (tensor<8x16xf32>, tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<8x16xf32>, %u: tensor<2x16xf32>, %j: tensor<i32>):
      // expected-remark @below {{flops=128 bytes=1024 time=10.24}}
      %n = stablehlo.negate %b : tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=0 time=0}}
      %o:2 = stablehlo.optimization_barrier %b, %n : tensor<8x16xf32>, tensor<8x16xf32>
      // expected-remark @below {{flops=0 bytes=256 time=2.56}}
      %w = stablehlo.dynamic_update_slice %o#1, %u, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
      distributed.DistributedYield (%w : tensor<8x16xf32>, %o#0 : tensor<8x16xf32>)
    }
    return %r#0, %r#1 : tensor<8x16xf32>, tensor<8x16xf32>
  }
}

// -----

// A real_dynamic_slice is charged as a dynamic_slice: 2 * result = 256.
// expected-remark @below {{compute cost: total=2.56 over 1 kernels, 1 ops (unknown: 0, collective: 0, skipped: 0)}}
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @real_dynamic_slice_as_dynamic_slice(%buf: tensor<8x16xf32>, %bounds: tensor<2xi32>) -> tensor<2x16xf32> {
    %r = distributed.DistributedKernel (%buf : tensor<8x16xf32>, %bounds : tensor<2xi32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<2x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%b: tensor<8x16xf32>, %l: tensor<2xi32>):
      // expected-remark @below {{flops=0 bytes=256 time=2.56}}
      %s = "stablehlo.real_dynamic_slice"(%b, %l, %l, %l) : (tensor<8x16xf32>, tensor<2xi32>, tensor<2xi32>, tensor<2xi32>) -> tensor<2x16xf32>
      distributed.DistributedYield (%s : tensor<2x16xf32>)
    }
    return %r : tensor<2x16xf32>
  }
}
