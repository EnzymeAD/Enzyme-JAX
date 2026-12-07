// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-kernel-costs %s -o /dev/null

// The search's pricing lets a kernel's dynamic_update_slice overwrite its
// argument when the block around the kernel reads the argument's buffer
// nowhere after it (overwritableArguments, KernelCostQuery.h). F = M = 100 per
// ns, so each time is bytes / 100. In place, the update reads and writes
// 2 * 128 = 256 bytes; as a copy it pays operand + update + 2 indices + result
// = 512 + 128 + 8 + 512 = 1160. The negate making the buffer pays 1024.

// The buffer is another kernel's result that nothing else reads: in place.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

func.func @update_kernel_result(%a: tensor<8x16xf32>, %u: tensor<2x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
  // expected-remark @below {{kernel cost 10.240}}
  %n = distributed.DistributedKernel (%a : tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>):
    %x = stablehlo.negate %b : tensor<8x16xf32>
    distributed.DistributedYield (%x : tensor<8x16xf32>)
  }
  // expected-remark @below {{kernel cost 2.560}}
  %w = distributed.DistributedKernel (%n : tensor<8x16xf32>, %u : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>, %v: tensor<2x16xf32>, %j: tensor<i32>):
    %y = stablehlo.dynamic_update_slice %b, %v, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    distributed.DistributedYield (%y : tensor<8x16xf32>)
  }
  return %w : tensor<8x16xf32>
}

// -----

// Another kernel reads the buffer before the update: in place.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

func.func @update_after_reader(%a: tensor<8x16xf32>, %u: tensor<2x16xf32>, %i: tensor<i32>) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
  // expected-remark @below {{kernel cost 10.240}}
  %n = distributed.DistributedKernel (%a : tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>):
    %x = stablehlo.negate %b : tensor<8x16xf32>
    distributed.DistributedYield (%x : tensor<8x16xf32>)
  }
  // expected-remark @below {{kernel cost 10.240}}
  %e = distributed.DistributedKernel (%n : tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>):
    %x = stablehlo.exponential %b : tensor<8x16xf32>
    distributed.DistributedYield (%x : tensor<8x16xf32>)
  }
  // expected-remark @below {{kernel cost 2.560}}
  %w = distributed.DistributedKernel (%n : tensor<8x16xf32>, %u : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>, %v: tensor<2x16xf32>, %j: tensor<i32>):
    %y = stablehlo.dynamic_update_slice %b, %v, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    distributed.DistributedYield (%y : tensor<8x16xf32>)
  }
  return %w, %e : tensor<8x16xf32>, tensor<8x16xf32>
}

// -----

// A kernel reading the original buffer and the update's result must run
// after the update, so the update copies the buffer.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

func.func @negative_update_read_after(%a: tensor<8x16xf32>, %u: tensor<2x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
  // expected-remark @below {{kernel cost 10.240}}
  %n = distributed.DistributedKernel (%a : tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>):
    %x = stablehlo.negate %b : tensor<8x16xf32>
    distributed.DistributedYield (%x : tensor<8x16xf32>)
  }
  // expected-remark @below {{kernel cost 11.600}}
  %w = distributed.DistributedKernel (%n : tensor<8x16xf32>, %u : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>, %v: tensor<2x16xf32>, %j: tensor<i32>):
    %y = stablehlo.dynamic_update_slice %b, %v, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    distributed.DistributedYield (%y : tensor<8x16xf32>)
  }
  // expected-remark @below {{kernel cost 15.360}}
  %s = distributed.DistributedKernel (%n : tensor<8x16xf32>, %w : tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>, %c: tensor<8x16xf32>):
    %x = stablehlo.add %b, %c : tensor<8x16xf32>
    distributed.DistributedYield (%x : tensor<8x16xf32>)
  }
  return %s : tensor<8x16xf32>
}

// -----

// The program returns the original buffer too, so the update copies it.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

func.func @negative_update_of_returned_buffer(%a: tensor<8x16xf32>, %u: tensor<2x16xf32>, %i: tensor<i32>) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
  // expected-remark @below {{kernel cost 10.240}}
  %n = distributed.DistributedKernel (%a : tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>):
    %x = stablehlo.negate %b : tensor<8x16xf32>
    distributed.DistributedYield (%x : tensor<8x16xf32>)
  }
  // expected-remark @below {{kernel cost 11.600}}
  %w = distributed.DistributedKernel (%n : tensor<8x16xf32>, %u : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>, %v: tensor<2x16xf32>, %j: tensor<i32>):
    %y = stablehlo.dynamic_update_slice %b, %v, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    distributed.DistributedYield (%y : tensor<8x16xf32>)
  }
  return %w, %n : tensor<8x16xf32>, tensor<8x16xf32>
}

// -----

// The buffer is the program's argument, which is not donated: the update
// copies it.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

func.func @negative_update_of_program_argument(%a: tensor<8x16xf32>, %u: tensor<2x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
  // expected-remark @below {{kernel cost 11.600}}
  %w = distributed.DistributedKernel (%a : tensor<8x16xf32>, %u : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>, %v: tensor<2x16xf32>, %j: tensor<i32>):
    %y = stablehlo.dynamic_update_slice %b, %v, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    distributed.DistributedYield (%y : tensor<8x16xf32>)
  }
  return %w : tensor<8x16xf32>
}

// -----

// Two kernels update one buffer independently: one must copy it, and the
// later one takes it in place.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

func.func @two_updates_of_one_buffer(%a: tensor<8x16xf32>, %u: tensor<2x16xf32>, %i: tensor<i32>, %k: tensor<i32>) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
  // expected-remark @below {{kernel cost 10.240}}
  %n = distributed.DistributedKernel (%a : tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>):
    %x = stablehlo.negate %b : tensor<8x16xf32>
    distributed.DistributedYield (%x : tensor<8x16xf32>)
  }
  // expected-remark @below {{kernel cost 11.600}}
  %w1 = distributed.DistributedKernel (%n : tensor<8x16xf32>, %u : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>, %v: tensor<2x16xf32>, %j: tensor<i32>):
    %y = stablehlo.dynamic_update_slice %b, %v, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    distributed.DistributedYield (%y : tensor<8x16xf32>)
  }
  // expected-remark @below {{kernel cost 2.560}}
  %w2 = distributed.DistributedKernel (%n : tensor<8x16xf32>, %u : tensor<2x16xf32>, %k : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<8x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%b: tensor<8x16xf32>, %v: tensor<2x16xf32>, %j: tensor<i32>):
    %y = stablehlo.dynamic_update_slice %b, %v, %j, %j : (tensor<8x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    distributed.DistributedYield (%y : tensor<8x16xf32>)
  }
  return %w1, %w2 : tensor<8x16xf32>, tensor<8x16xf32>
}
