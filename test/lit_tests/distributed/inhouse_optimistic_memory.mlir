// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-compute-cost="optimistic=true" %s -o /dev/null

// The optimistic estimate's boundary bytes (OptimisticEstimate.h): arguments
// read once, results written once, intermediates and views free. A 16x16xf32
// tensor is 1024 bytes.

// Five elementwise ops cost the bytes of their two arguments and their result,
// and nothing for the intermediates: flops 5 * 256, bytes 3 * 1024. F = M = 100 per ns, so the
// time is the memory side, 3072 / 100.
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e11, device_mem_bandwidth = 1.0e11}

  func.func @chain_counts_boundary(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<16x16xf32> {
    // expected-remark @below {{optimistic: flops=1280 boundary=3072 intermediate=0 time=30.72}}
    %r = distributed.DistributedKernel (%a : tensor<16x16xf32>, %b : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%x: tensor<16x16xf32>, %y: tensor<16x16xf32>):
      %0 = stablehlo.add %x, %y : tensor<16x16xf32>
      %1 = stablehlo.multiply %0, %y : tensor<16x16xf32>
      %2 = stablehlo.subtract %1, %x : tensor<16x16xf32>
      %3 = stablehlo.negate %2 : tensor<16x16xf32>
      %4 = stablehlo.exponential %3 : tensor<16x16xf32>
      distributed.DistributedYield (%4 : tensor<16x16xf32>)
    }
    return %r : tensor<16x16xf32>
  }
}

// -----

// An argument read only by a slice reads the 4 rows it keeps (256 bytes), and
// the slice writes them.
func.func @argument_read_through_slice(%a: tensor<16x16xf32>) -> tensor<4x16xf32> {
  // expected-remark @below {{optimistic: flops=0 boundary=512}}
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>):
    %s = stablehlo.slice %x [0:4, 0:16] : (tensor<16x16xf32>) -> tensor<4x16xf32>
    distributed.DistributedYield (%s : tensor<4x16xf32>)
  }
  return %r : tensor<4x16xf32>
}

// -----

// The slice is found through the reshape of the argument: 256 bytes read and
// 256 written.
func.func @argument_read_through_reshape_then_slice(%a: tensor<16x16xf32>) -> tensor<64xf32> {
  // expected-remark @below {{optimistic: flops=0 boundary=512}}
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<64xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>):
    %f = stablehlo.reshape %x : (tensor<16x16xf32>) -> tensor<256xf32>
    %s = stablehlo.slice %f [0:64] : (tensor<256xf32>) -> tensor<64xf32>
    distributed.DistributedYield (%s : tensor<64xf32>)
  }
  return %r : tensor<64xf32>
}

// -----

// An argument read by a slice and read whole elsewhere is read whole once:
// 1024 read, 256 + 1024 written.
func.func @argument_read_sliced_and_whole(%a: tensor<16x16xf32>) -> (tensor<4x16xf32>, tensor<16x16xf32>) {
  // expected-remark @below {{optimistic: flops=256 boundary=2304}}
  %r:2 = distributed.DistributedKernel (%a : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x16xf32>, tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>):
    %s = stablehlo.slice %x [0:4, 0:16] : (tensor<16x16xf32>) -> tensor<4x16xf32>
    %n = stablehlo.negate %x : tensor<16x16xf32>
    distributed.DistributedYield (%s : tensor<4x16xf32>, %n : tensor<16x16xf32>)
  }
  return %r#0, %r#1 : tensor<4x16xf32>, tensor<16x16xf32>
}

// -----

// An argument nothing reads costs nothing: only %x is read and %n written.
func.func @unused_argument(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<16x16xf32> {
  // expected-remark @below {{optimistic: flops=256 boundary=2048}}
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>, %b : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>, %y: tensor<16x16xf32>):
    %n = stablehlo.negate %x : tensor<16x16xf32>
    distributed.DistributedYield (%n : tensor<16x16xf32>)
  }
  return %r : tensor<16x16xf32>
}

// -----

// A result that is a reshape of an argument is the argument's buffer: nothing
// is read or written.
func.func @result_reshape_of_argument(%a: tensor<16x16xf32>) -> tensor<256xf32> {
  // expected-remark @below {{optimistic: flops=0 boundary=0}}
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<256xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>):
    %f = stablehlo.reshape %x : (tensor<16x16xf32>) -> tensor<256xf32>
    distributed.DistributedYield (%f : tensor<256xf32>)
  }
  return %r : tensor<256xf32>
}

// -----

// A transpose that moves only extents of 1 leaves the elements in order.
func.func @result_unit_transpose_of_argument(%a: tensor<1x16x1x16xf32>) -> tensor<16x1x16x1xf32> {
  // expected-remark @below {{optimistic: flops=0 boundary=0}}
  %r = distributed.DistributedKernel (%a : tensor<1x16x1x16xf32>) <[<dim_partitioning_axes = [[], [], [], []] : unreduced_axes = []>]>
    -> (tensor<16x1x16x1xf32>) <[<dim_partitioning_axes = [[], [], [], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<1x16x1x16xf32>):
    %t = stablehlo.transpose %x, dims = [1, 0, 3, 2] : (tensor<1x16x1x16xf32>) -> tensor<16x1x16x1xf32>
    distributed.DistributedYield (%t : tensor<16x1x16x1xf32>)
  }
  return %r : tensor<16x1x16x1xf32>
}

// -----

// A broadcast_in_dim to the same element count only inserts an extent of 1.
func.func @result_unit_broadcast_of_argument(%a: tensor<16x16xf32>) -> tensor<16x1x16xf32> {
  // expected-remark @below {{optimistic: flops=0 boundary=0}}
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<16x1x16xf32>) <[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>):
    %b = stablehlo.broadcast_in_dim %x, dims = [0, 2] : (tensor<16x16xf32>) -> tensor<16x1x16xf32>
    distributed.DistributedYield (%b : tensor<16x1x16xf32>)
  }
  return %r : tensor<16x1x16xf32>
}

// -----

// An optimization_barrier passes its operand's layout through.
func.func @result_barrier_of_argument(%a: tensor<16x16xf32>) -> tensor<16x16xf32> {
  // expected-remark @below {{optimistic: flops=0 boundary=0}}
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>):
    %o = stablehlo.optimization_barrier %x : tensor<16x16xf32>
    distributed.DistributedYield (%o : tensor<16x16xf32>)
  }
  return %r : tensor<16x16xf32>
}

// -----

// Two runs of reshape | transpose | reshape whose transposes swap the same
// two digits compose to the argument's own order, so the result is a view.
func.func @result_transposes_cancel(%a: tensor<4x4xf32>) -> tensor<4x4xf32> {
  // expected-remark @below {{optimistic: flops=0 boundary=0}}
  %r = distributed.DistributedKernel (%a : tensor<4x4xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x4xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x4xf32>):
    %0 = stablehlo.reshape %x : (tensor<4x4xf32>) -> tensor<2x2x2x2xf32>
    %1 = stablehlo.transpose %0, dims = [0, 2, 1, 3] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    %2 = stablehlo.reshape %1 : (tensor<2x2x2x2xf32>) -> tensor<4x4xf32>
    %3 = stablehlo.reshape %2 : (tensor<4x4xf32>) -> tensor<2x2x2x2xf32>
    %4 = stablehlo.transpose %3, dims = [0, 2, 1, 3] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    %5 = stablehlo.reshape %4 : (tensor<2x2x2x2xf32>) -> tensor<4x4xf32>
    distributed.DistributedYield (%5 : tensor<4x4xf32>)
  }
  return %r : tensor<4x4xf32>
}

// -----

// A transpose that swaps two extents over 1 reorders the elements: the
// argument is read (128 bytes) and the result written (128).
func.func @negative_result_transpose_moves(%a: tensor<4x8xf32>) -> tensor<8x4xf32> {
  // expected-remark @below {{optimistic: flops=0 boundary=256}}
  %r = distributed.DistributedKernel (%a : tensor<4x8xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x4xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xf32>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<4x8xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%t : tensor<8x4xf32>)
  }
  return %r : tensor<8x4xf32>
}

// -----

// A result and a reshape of it are one buffer, written once: 1024 read and
// 1024 written.
func.func @two_results_one_buffer(%a: tensor<16x16xf32>) -> (tensor<16x16xf32>, tensor<256xf32>) {
  // expected-remark @below {{optimistic: flops=256 boundary=2048}}
  %r:2 = distributed.DistributedKernel (%a : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<16x16xf32>, tensor<256xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>):
    %n = stablehlo.negate %x : tensor<16x16xf32>
    %f = stablehlo.reshape %n : (tensor<16x16xf32>) -> tensor<256xf32>
    distributed.DistributedYield (%n : tensor<16x16xf32>, %f : tensor<256xf32>)
  }
  return %r#0, %r#1 : tensor<16x16xf32>, tensor<256xf32>
}

// -----

// A dynamic_update_slice into an argument nothing else reads writes in place:
// its result writes only its update (2x16, 128 bytes), and it reads the
// update (128) and the index (4) but none of the argument.
func.func @result_dynamic_update_slice(%a: tensor<16x16xf32>, %u: tensor<2x16xf32>, %i: tensor<i32>) -> tensor<16x16xf32> {
  // expected-remark @below {{optimistic: flops=0 boundary=260}}
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>, %u : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>, %v: tensor<2x16xf32>, %j: tensor<i32>):
    %w = stablehlo.dynamic_update_slice %x, %v, %j, %j : (tensor<16x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
    distributed.DistributedYield (%w : tensor<16x16xf32>)
  }
  return %r : tensor<16x16xf32>
}

// -----

// The decode pattern: a slice of the argument the update overwrites can run
// before the update, though it follows it here, so the update is in place.
// The argument is read only for the slice (128); the update (128) and index
// (4) are read; the update (128) and the slice (128) are written.
func.func @result_dynamic_update_slice_reader_first(%a: tensor<16x16xf32>, %u: tensor<2x16xf32>, %i: tensor<i32>) -> (tensor<16x16xf32>, tensor<2x16xf32>) {
  // expected-remark @below {{optimistic: flops=0 boundary=516}}
  %r:2 = distributed.DistributedKernel (%a : tensor<16x16xf32>, %u : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<16x16xf32>, tensor<2x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>, %v: tensor<2x16xf32>, %j: tensor<i32>):
    %w = stablehlo.dynamic_update_slice %x, %v, %j, %j : (tensor<16x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
    %s = stablehlo.slice %x [2:4, 0:16] : (tensor<16x16xf32>) -> tensor<2x16xf32>
    distributed.DistributedYield (%w : tensor<16x16xf32>, %s : tensor<2x16xf32>)
  }
  return %r#0, %r#1 : tensor<16x16xf32>, tensor<2x16xf32>
}

// -----

// A reader of the argument that depends on the update must run after it, so
// the update copies: the argument (1024), the update (128) and the index (4)
// are read, and the update's result is written whole (1024) with its update
// (128), beside the add's result (1024).
func.func @result_dynamic_update_slice_reader_after_update(%a: tensor<16x16xf32>, %u: tensor<2x16xf32>, %i: tensor<i32>) -> (tensor<16x16xf32>, tensor<16x16xf32>) {
  // expected-remark @below {{optimistic: flops=256 boundary=3332}}
  %r:2 = distributed.DistributedKernel (%a : tensor<16x16xf32>, %u : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<16x16xf32>, tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>, %v: tensor<2x16xf32>, %j: tensor<i32>):
    %w = stablehlo.dynamic_update_slice %x, %v, %j, %j : (tensor<16x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
    %s = stablehlo.add %x, %w : tensor<16x16xf32>
    distributed.DistributedYield (%w : tensor<16x16xf32>, %s : tensor<16x16xf32>)
  }
  return %r#0, %r#1 : tensor<16x16xf32>, tensor<16x16xf32>
}

// -----

// Of two updates of one argument, the later writes in place and the earlier
// copies: the earlier reads the argument (1024) and writes its result whole
// (1024) with its update (128). The later is read only by a slice, which
// writes its 128 bytes. The update (128) and the index (4) are read once.
func.func @result_dynamic_update_slice_two_updates(%a: tensor<16x16xf32>, %u: tensor<2x16xf32>, %i: tensor<i32>) -> (tensor<16x16xf32>, tensor<2x16xf32>) {
  // expected-remark @below {{optimistic: flops=0 boundary=2436}}
  %r:2 = distributed.DistributedKernel (%a : tensor<16x16xf32>, %u : tensor<2x16xf32>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<16x16xf32>, tensor<2x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>, %v: tensor<2x16xf32>, %j: tensor<i32>):
    %w1 = stablehlo.dynamic_update_slice %x, %v, %j, %j : (tensor<16x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
    %w2 = stablehlo.dynamic_update_slice %x, %v, %j, %j : (tensor<16x16xf32>, tensor<2x16xf32>, tensor<i32>, tensor<i32>) -> tensor<16x16xf32>
    %s = stablehlo.slice %w2 [2:4, 0:16] : (tensor<16x16xf32>) -> tensor<2x16xf32>
    distributed.DistributedYield (%w1 : tensor<16x16xf32>, %s : tensor<2x16xf32>)
  }
  return %r#0, %r#1 : tensor<16x16xf32>, tensor<2x16xf32>
}

// -----

// An fft reading the result of an update in place reads the argument's
// storage (2048) as its own pass, with no pass to write the update's result.
// The update (256) and the index (4) are read and the fft's result (2048)
// written.
func.func @library_call_reads_dynamic_update_slice_in_place(%a: tensor<16x16xcomplex<f32>>, %u: tensor<2x16xcomplex<f32>>, %i: tensor<i32>) -> tensor<16x16xcomplex<f32>> {
  // expected-remark @below {{boundary=4356 intermediate=0}}
  %r = distributed.DistributedKernel (%a : tensor<16x16xcomplex<f32>>, %u : tensor<2x16xcomplex<f32>>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<16x16xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xcomplex<f32>>, %v: tensor<2x16xcomplex<f32>>, %j: tensor<i32>):
    %w = stablehlo.dynamic_update_slice %x, %v, %j, %j : (tensor<16x16xcomplex<f32>>, tensor<2x16xcomplex<f32>>, tensor<i32>, tensor<i32>) -> tensor<16x16xcomplex<f32>>
    %f = stablehlo.fft %w, type = FFT, length = [16] : (tensor<16x16xcomplex<f32>>) -> tensor<16x16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16x16xcomplex<f32>>)
  }
  return %r : tensor<16x16xcomplex<f32>>
}

// -----

// A dynamic_update_slice into a relayout of an argument can't write in
// place: the result (256 bytes) is written whole and the update (16) too.
// The argument (256), the update (16) and the index (4) are read.
func.func @result_dynamic_update_slice_into_relayout(%a: tensor<8x4xcomplex<f32>>, %u: tensor<1x2xcomplex<f32>>, %i: tensor<i32>) -> (tensor<4x8xcomplex<f32>>) {
  // expected-remark @below {{optimistic: flops=0 boundary=548}}
  %r = distributed.DistributedKernel (%a : tensor<8x4xcomplex<f32>>, %u : tensor<1x2xcomplex<f32>>, %i : tensor<i32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x4xcomplex<f32>>, %y: tensor<1x2xcomplex<f32>>, %z: tensor<i32>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x4xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %d = stablehlo.dynamic_update_slice %t, %y, %z, %z : (tensor<4x8xcomplex<f32>>, tensor<1x2xcomplex<f32>>, tensor<i32>, tensor<i32>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%d : tensor<4x8xcomplex<f32>>)
  }
  return %r : tensor<4x8xcomplex<f32>>
}

// -----

// A reshape that cuts a digit unevenly (2x3 to 3x2) moves nothing, so its
// result is still a view of the argument.
func.func @result_uneven_reshape_of_argument(%a: tensor<2x3xf32>) -> tensor<3x2xf32> {
  // expected-remark @below {{optimistic: flops=0 boundary=0}}
  %r = distributed.DistributedKernel (%a : tensor<2x3xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<3x2xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<2x3xf32>):
    %s = stablehlo.reshape %x : (tensor<2x3xf32>) -> tensor<3x2xf32>
    distributed.DistributedYield (%s : tensor<3x2xf32>)
  }
  return %r : tensor<3x2xf32>
}

// -----

// Past an uneven reshape the layout is unknown, so a transpose of it is a
// relayout of unknown order, not a view: 24 bytes read and 24 written.
func.func @negative_uneven_reshape_then_transpose(%a: tensor<2x3xf32>) -> tensor<2x3xf32> {
  // expected-remark @below {{optimistic: flops=0 boundary=48}}
  %r = distributed.DistributedKernel (%a : tensor<2x3xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<2x3xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<2x3xf32>):
    %s = stablehlo.reshape %x : (tensor<2x3xf32>) -> tensor<3x2xf32>
    %t = stablehlo.transpose %s, dims = [1, 0] : (tensor<3x2xf32>) -> tensor<2x3xf32>
    distributed.DistributedYield (%t : tensor<2x3xf32>)
  }
  return %r : tensor<2x3xf32>
}

// -----

// A dumped kernel module's bare @kernel is reported as a kernel, with the
// same estimate as @negative_result_transpose_moves.
// expected-remark @below {{optimistic: flops=0 boundary=256}}
func.func @kernel(%x: tensor<4x8xf32>) -> tensor<8x4xf32> {
  %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<4x8xf32>) -> tensor<8x4xf32>
  return %t : tensor<8x4xf32>
}

// -----

// Two relayouts of one buffer in different orders are two buffers: 128 bytes
// read and 128 written for each.
func.func @two_results_one_relayout(%a: tensor<4x8xf32>) -> (tensor<8x4xf32>, tensor<2x4x4xf32>) {
  // expected-remark @below {{optimistic: flops=0 boundary=384}}
  %r:2 = distributed.DistributedKernel (%a : tensor<4x8xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x4xf32>, tensor<2x4x4xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xf32>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<4x8xf32>) -> tensor<8x4xf32>
    %s = stablehlo.reshape %x : (tensor<4x8xf32>) -> tensor<4x2x4xf32>
    %u = stablehlo.transpose %s, dims = [1, 0, 2] : (tensor<4x2x4xf32>) -> tensor<2x4x4xf32>
    distributed.DistributedYield (%t : tensor<8x4xf32>, %u : tensor<2x4x4xf32>)
  }
  return %r#0, %r#1 : tensor<8x4xf32>, tensor<2x4x4xf32>
}

// -----

// One relayout reached through reshapes that cut the extent of 8 in one step
// and in two is one buffer, written once: 64 bytes read and 64 written.
func.func @one_relayout_two_cuts(%a: tensor<8x2xf32>) -> (tensor<2x2x2x2xf32>, tensor<2x2x2x2xf32>) {
  // expected-remark @below {{optimistic: flops=0 boundary=128}}
  %r:2 = distributed.DistributedKernel (%a : tensor<8x2xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<2x2x2x2xf32>, tensor<2x2x2x2xf32>) <[<dim_partitioning_axes = [[], [], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], [], [], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x2xf32>):
    %a0 = stablehlo.reshape %x : (tensor<8x2xf32>) -> tensor<2x2x2x2xf32>
    %a1 = stablehlo.transpose %a0, dims = [3, 0, 1, 2] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    %b0 = stablehlo.reshape %x : (tensor<8x2xf32>) -> tensor<2x4x2xf32>
    %b1 = stablehlo.reshape %b0 : (tensor<2x4x2xf32>) -> tensor<2x2x2x2xf32>
    %b2 = stablehlo.transpose %b1, dims = [3, 0, 1, 2] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
    distributed.DistributedYield (%a1 : tensor<2x2x2x2xf32>, %b2 : tensor<2x2x2x2xf32>)
  }
  return %r#0, %r#1 : tensor<2x2x2x2xf32>, tensor<2x2x2x2xf32>
}

// -----

// One relayout whose extent of 8 is whole in one result and cut 2x4 in the
// other has the same order: one buffer, 64 bytes read and 64 written.
func.func @one_relayout_cut_and_whole(%a: tensor<8x2xf32>) -> (tensor<2x8xf32>, tensor<2x2x4xf32>) {
  // expected-remark @below {{optimistic: flops=0 boundary=128}}
  %r:2 = distributed.DistributedKernel (%a : tensor<8x2xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<2x8xf32>, tensor<2x2x4xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x2xf32>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x2xf32>) -> tensor<2x8xf32>
    %s = stablehlo.reshape %x : (tensor<8x2xf32>) -> tensor<2x4x2xf32>
    %u = stablehlo.transpose %s, dims = [2, 0, 1] : (tensor<2x4x2xf32>) -> tensor<2x2x4xf32>
    distributed.DistributedYield (%t : tensor<2x8xf32>, %u : tensor<2x2x4xf32>)
  }
  return %r#0, %r#1 : tensor<2x8xf32>, tensor<2x2x4xf32>
}

// -----

// Two relayouts of one buffer, each then cut unevenly, have unknown layouts
// and are two buffers: 192 bytes read and 192 written for each.
func.func @two_results_unknown_relayouts(%a: tensor<6x4x2xf32>) -> (tensor<6x4x2xf32>, tensor<6x8xf32>) {
  // expected-remark @below {{optimistic: flops=0 boundary=576}}
  %r:2 = distributed.DistributedKernel (%a : tensor<6x4x2xf32>) <[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>
    -> (tensor<6x4x2xf32>, tensor<6x8xf32>) <[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<6x4x2xf32>):
    %t1 = stablehlo.transpose %x, dims = [1, 0, 2] : (tensor<6x4x2xf32>) -> tensor<4x6x2xf32>
    %r1 = stablehlo.reshape %t1 : (tensor<4x6x2xf32>) -> tensor<6x4x2xf32>
    %t2 = stablehlo.transpose %x, dims = [1, 2, 0] : (tensor<6x4x2xf32>) -> tensor<4x2x6xf32>
    %r2 = stablehlo.reshape %t2 : (tensor<4x2x6xf32>) -> tensor<6x8xf32>
    distributed.DistributedYield (%r1 : tensor<6x4x2xf32>, %r2 : tensor<6x8xf32>)
  }
  return %r#0, %r#1 : tensor<6x4x2xf32>, tensor<6x8xf32>
}

// -----

// A constant hoisted above the kernel is free as it is inside one, also
// through a reshape: only %x is read and the sum written.
func.func @captured_constant_is_free(%a: tensor<16x16xf32>) -> tensor<256xf32> {
  %c = stablehlo.constant dense<1.0> : tensor<16x16xf32>
  // expected-remark @below {{optimistic: flops=256 boundary=2048}}
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<256xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>):
    %f = stablehlo.reshape %c : (tensor<16x16xf32>) -> tensor<256xf32>
    %y = stablehlo.reshape %x : (tensor<16x16xf32>) -> tensor<256xf32>
    %g = stablehlo.add %f, %y : tensor<256xf32>
    distributed.DistributedYield (%g : tensor<256xf32>)
  }
  return %r : tensor<256xf32>
}

// -----

// A captured constant returned as a result is written, as one made inside the
// kernel is.
func.func @captured_constant_returned(%a: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %c = stablehlo.constant dense<1.0> : tensor<16x16xf32>
  // expected-remark @below {{optimistic: flops=0 boundary=1024}}
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>):
    distributed.DistributedYield (%c : tensor<16x16xf32>)
  }
  return %r : tensor<16x16xf32>
}

// -----

// A captured value that is not a constant is an input: %c and %x are read
// and the sum written.
func.func @captured_value_read(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %c = stablehlo.negate %b : tensor<16x16xf32>
  // expected-remark @below {{optimistic: flops=256 boundary=3072}}
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>):
    %s = stablehlo.add %c, %x : tensor<16x16xf32>
    distributed.DistributedYield (%s : tensor<16x16xf32>)
  }
  return %r : tensor<16x16xf32>
}

// -----

// A view of a captured input returned as a result is neither read nor
// written.
func.func @captured_value_returned_as_view(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<256xf32> {
  %c = stablehlo.negate %b : tensor<16x16xf32>
  // expected-remark @below {{optimistic: flops=0 boundary=0}}
  %r = distributed.DistributedKernel (%a : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<256xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<16x16xf32>):
    %f = stablehlo.reshape %c : (tensor<16x16xf32>) -> tensor<256xf32>
    distributed.DistributedYield (%f : tensor<256xf32>)
  }
  return %r : tensor<256xf32>
}

// -----

// An argument of unknown size read only by a slice reads what the slice
// returns (16 bytes); with %j (8) and the result (16) that is 40 bytes, over
// the default M of 3000. The unpriced slice and the argument are counted as
// skipped.
func.func @dynamic_argument_read_by_slice(%a: tensor<?xf32>, %i: tensor<1xi64>) -> tensor<4xf32> {
  // expected-remark @below {{optimistic: flops=0 boundary=40 intermediate=0 time=0.0133333 (skipped: 1 ops, 1 values)}}
  %r = distributed.DistributedKernel (%a : tensor<?xf32>, %i : tensor<1xi64>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    -> (tensor<4xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<?xf32>, %j: tensor<1xi64>):
    %s = stablehlo.real_dynamic_slice %x, %j, %j, %j : (tensor<?xf32>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<4xf32>
    distributed.DistributedYield (%s : tensor<4xf32>)
  }
  return %r : tensor<4xf32>
}

// -----

// A declared @kernel has no body and is not reported.
func.func private @kernel(tensor<4xf32>) -> tensor<4xf32>

// -----

// The remark's time is the estimate's price under the mesh's in-house
// arguments: the chain's 1280 flops at F = 1 per ns and an elementwise
// ceiling of 0.5 take 2560 ns, above its 3072 bytes at M = 100 per ns, and
// launch adds 1000 ns.
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {cost_backend_args = {flops = 1.0e9, memory_bandwidth = 1.0e11, launch = 1.0e-6, ceiling = {elementwise = 5.0e-01}}}

  func.func @time_takes_ceilings_and_launch(%a: tensor<16x16xf32>, %b: tensor<16x16xf32>) -> tensor<16x16xf32> {
    // expected-remark @below {{optimistic: flops=1280 boundary=3072 intermediate=0 time=3560}}
    %r = distributed.DistributedKernel (%a : tensor<16x16xf32>, %b : tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      -> (tensor<16x16xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
      axes () {
    ^bb0(%x: tensor<16x16xf32>, %y: tensor<16x16xf32>):
      %0 = stablehlo.add %x, %y : tensor<16x16xf32>
      %1 = stablehlo.multiply %0, %y : tensor<16x16xf32>
      %2 = stablehlo.subtract %1, %x : tensor<16x16xf32>
      %3 = stablehlo.negate %2 : tensor<16x16xf32>
      %4 = stablehlo.exponential %3 : tensor<16x16xf32>
      distributed.DistributedYield (%4 : tensor<16x16xf32>)
    }
    return %r : tensor<16x16xf32>
  }
}
