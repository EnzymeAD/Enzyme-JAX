// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-compute-cost="optimistic=true" %s -o /dev/null

// The optimistic estimate's bytes at library calls (OptimisticEstimate.h): a
// library call is a pass of its own, so a buffer it shares with a neighbour
// that is not a view is written once and read by each pass that reads it. N,
// a 4x8 or 8x4 tensor of complex<f32>, is 256 bytes.

// An fft alone moves its boundary only: N read and N written.
func.func @fft_alone(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  // expected-remark @below {{boundary=512 intermediate=0 time}}
  %r = distributed.DistributedKernel (%a : tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %x, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  }
  return %r : tensor<4x8xcomplex<f32>>
}

// -----

// A relayout feeding an fft is written by its pass and read by the call: 2N
// on top of the boundary's 2N.
func.func @fft_relayout_before(%a: tensor<8x4xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  // expected-remark @below {{boundary=512 intermediate=512 time}}
  %r = distributed.DistributedKernel (%a : tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x4xcomplex<f32>>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x4xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %f = stablehlo.fft %t, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  }
  return %r : tensor<4x8xcomplex<f32>>
}

// -----

// Relayouts on both sides of an fft: the operand's 2N, and the result's
// write by the call and read by the relayout pass, 2N. With the boundary,
// 6N, the three passes the kernel makes.
func.func @fft_between_relayouts(%a: tensor<8x4xcomplex<f32>>) -> tensor<8x4xcomplex<f32>> {
  // expected-remark @below {{boundary=512 intermediate=1024 time}}
  %r = distributed.DistributedKernel (%a : tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x4xcomplex<f32>>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x4xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %f = stablehlo.fft %t, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %u = stablehlo.transpose %f, dims = [1, 0] : (tensor<4x8xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
    distributed.DistributedYield (%u : tensor<8x4xcomplex<f32>>)
  }
  return %r : tensor<8x4xcomplex<f32>>
}

// -----

// The run before the fft composes to a view, so only the relayout after it
// is charged: 2N, 4N in all.
func.func @fft_relayouts_cancel_before(%a: tensor<4x8xcomplex<f32>>) -> tensor<8x4xcomplex<f32>> {
  // expected-remark @below {{boundary=512 intermediate=512 time}}
  %r = distributed.DistributedKernel (%a : tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xcomplex<f32>>):
    %0 = stablehlo.reshape %x : (tensor<4x8xcomplex<f32>>) -> tensor<2x2x8xcomplex<f32>>
    %1 = stablehlo.transpose %0, dims = [1, 0, 2] : (tensor<2x2x8xcomplex<f32>>) -> tensor<2x2x8xcomplex<f32>>
    %2 = stablehlo.reshape %1 : (tensor<2x2x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %3 = stablehlo.reshape %2 : (tensor<4x8xcomplex<f32>>) -> tensor<2x2x8xcomplex<f32>>
    %4 = stablehlo.transpose %3, dims = [1, 0, 2] : (tensor<2x2x8xcomplex<f32>>) -> tensor<2x2x8xcomplex<f32>>
    %5 = stablehlo.reshape %4 : (tensor<2x2x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %f = stablehlo.fft %5, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %u = stablehlo.transpose %f, dims = [1, 0] : (tensor<4x8xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
    distributed.DistributedYield (%u : tensor<8x4xcomplex<f32>>)
  }
  return %r : tensor<8x4xcomplex<f32>>
}

// -----

// An fft result returned as itself and through a relayout: the boundary
// counts N read and both results written (3N), so the relayout pass only
// adds its read of the result (N).
func.func @fft_result_returned_and_relayouted(%a: tensor<4x8xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>, tensor<8x4xcomplex<f32>>) {
  // expected-remark @below {{boundary=768 intermediate=256 time}}
  %r:2 = distributed.DistributedKernel (%a : tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>, tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %x, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %u = stablehlo.transpose %f, dims = [1, 0] : (tensor<4x8xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>, %u : tensor<8x4xcomplex<f32>>)
  }
  return %r#0, %r#1 : tensor<4x8xcomplex<f32>>, tensor<8x4xcomplex<f32>>
}

// -----

// One relayout feeding two ffts is one buffer, written once and read by
// each call: 3N.
func.func @fft_relayout_feeds_two_calls(%a: tensor<8x4xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) {
  // expected-remark @below {{boundary=768 intermediate=768 time}}
  %r:2 = distributed.DistributedKernel (%a : tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x4xcomplex<f32>>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x4xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %f = stablehlo.fft %t, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %g = stablehlo.fft %t, type = IFFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>, %g : tensor<4x8xcomplex<f32>>)
  }
  return %r#0, %r#1 : tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>
}

// -----

// A sort between relayouts is charged as an fft is. 4x8xf32 is 128 bytes.
func.func @sort_between_relayouts(%a: tensor<8x4xf32>) -> tensor<8x4xf32> {
  // expected-remark @below {{boundary=256 intermediate=512 time}}
  %r = distributed.DistributedKernel (%a : tensor<8x4xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x4xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x4xf32>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x4xf32>) -> tensor<4x8xf32>
    %s = "stablehlo.sort"(%t) <{dimension = 1 : i64, is_stable = false}> ({
    ^bb0(%l: tensor<f32>, %m: tensor<f32>):
      %c = stablehlo.compare LT, %l, %m : (tensor<f32>, tensor<f32>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    }) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %u = stablehlo.transpose %s, dims = [1, 0] : (tensor<4x8xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%u : tensor<8x4xf32>)
  }
  return %r : tensor<8x4xf32>
}

// -----

// A solver custom call between relayouts of its matrix (2x8x8xf32, 512
// bytes) is charged 4 * 512. Its info result is returned as it is (8 bytes).
func.func @solver_call_between_relayouts(%a: tensor<2x8x8xf32>) -> (tensor<2x8x8xf32>, tensor<2xi32>) {
  // expected-remark @below {{boundary=1032 intermediate=2048 time}}
  %r:2 = distributed.DistributedKernel (%a : tensor<2x8x8xf32>) <[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>
    -> (tensor<2x8x8xf32>, tensor<2xi32>) <[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<2x8x8xf32>):
    %t = stablehlo.transpose %x, dims = [0, 2, 1] : (tensor<2x8x8xf32>) -> tensor<2x8x8xf32>
    %p:2 = stablehlo.custom_call @cusolver_potrf_ffi(%t) {mhlo.backend_config = {lower = true}, mhlo.frontend_attributes = {num_batch_dims = "1"}} : (tensor<2x8x8xf32>) -> (tensor<2x8x8xf32>, tensor<2xi32>)
    %u = stablehlo.transpose %p#0, dims = [0, 2, 1] : (tensor<2x8x8xf32>) -> tensor<2x8x8xf32>
    distributed.DistributedYield (%u : tensor<2x8x8xf32>, %p#1 : tensor<2xi32>)
  }
  return %r#0, %r#1 : tensor<2x8x8xf32>, tensor<2xi32>
}

// -----

// A dot_general absorbs the transposes around it: boundary only, two 8x8xf32
// operands read and the result written.
func.func @negative_relayout_next_to_dot_general(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) -> tensor<8x8xf32> {
  // expected-remark @below {{boundary=768 intermediate=0 time}}
  %r = distributed.DistributedKernel (%a : tensor<8x8xf32>, %b : tensor<8x8xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x8xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x8xf32>) -> tensor<8x8xf32>
    %d = stablehlo.dot_general %t, %y, contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    %u = stablehlo.transpose %d, dims = [1, 0] : (tensor<8x8xf32>) -> tensor<8x8xf32>
    distributed.DistributedYield (%u : tensor<8x8xf32>)
  }
  return %r : tensor<8x8xf32>
}

// -----

// Relayouts around an elementwise op fuse with it: boundary only.
func.func @negative_relayout_between_elementwise(%a: tensor<8x4xcomplex<f32>>) -> tensor<8x4xcomplex<f32>> {
  // expected-remark @below {{boundary=512 intermediate=0 time}}
  %r = distributed.DistributedKernel (%a : tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x4xcomplex<f32>>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x4xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %n = stablehlo.negate %t : tensor<4x8xcomplex<f32>>
    %u = stablehlo.transpose %n, dims = [1, 0] : (tensor<4x8xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
    distributed.DistributedYield (%u : tensor<8x4xcomplex<f32>>)
  }
  return %r : tensor<8x4xcomplex<f32>>
}

// -----

// A pad feeding an fft is a pass of its own: it writes its result and the
// call reads it, 2N beside the boundary's 4x6 argument (192 bytes) read and
// N written.
func.func @pad_feeds_fft(%a: tensor<4x6xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  // expected-remark @below {{boundary=448 intermediate=512 time}}
  %r = distributed.DistributedKernel (%a : tensor<4x6xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x6xcomplex<f32>>):
    %z = stablehlo.constant dense<(0.0, 0.0)> : tensor<complex<f32>>
    %p = stablehlo.pad %x, %z, low = [0, 0], high = [0, 2], interior = [0, 0] : (tensor<4x6xcomplex<f32>>, tensor<complex<f32>>) -> tensor<4x8xcomplex<f32>>
    %f = stablehlo.fft %p, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  }
  return %r : tensor<4x8xcomplex<f32>>
}

// -----

// A relayout feeding an fft that is also returned: the boundary counts its
// write, so the call's read (N) is all the relayout pass adds.
func.func @fft_operand_relayout_returned(%a: tensor<8x4xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) {
  // expected-remark @below {{boundary=768 intermediate=256 time}}
  %r:2 = distributed.DistributedKernel (%a : tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x4xcomplex<f32>>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x4xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %f = stablehlo.fft %t, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%t : tensor<4x8xcomplex<f32>>, %f : tensor<4x8xcomplex<f32>>)
  }
  return %r#0, %r#1 : tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>
}

// -----

// fft, relayout, fft, with the relayout also returned: the first result's
// write and read (2N), and the second call's read of the relayout (N).
func.func @fft_relayout_between_calls_returned(%a: tensor<4x8xcomplex<f32>>) -> (tensor<8x4xcomplex<f32>>, tensor<8x4xcomplex<f32>>) {
  // expected-remark @below {{boundary=768 intermediate=768 time}}
  %r:2 = distributed.DistributedKernel (%a : tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x4xcomplex<f32>>, tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %x, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %t = stablehlo.transpose %f, dims = [1, 0] : (tensor<4x8xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
    %g = stablehlo.fft %t, type = FFT, length = [4] : (tensor<8x4xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
    distributed.DistributedYield (%t : tensor<8x4xcomplex<f32>>, %g : tensor<8x4xcomplex<f32>>)
  }
  return %r#0, %r#1 : tensor<8x4xcomplex<f32>>, tensor<8x4xcomplex<f32>>
}

// -----

// Two transposes that make the same relayout are one buffer, written once
// and read by each fft: 3N.
func.func @two_transposes_same_relayout(%a: tensor<8x4xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) {
  // expected-remark @below {{boundary=768 intermediate=768 time}}
  %r:2 = distributed.DistributedKernel (%a : tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x4xcomplex<f32>>):
    %t1 = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x4xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %t2 = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x4xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %f = stablehlo.fft %t1, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %g = stablehlo.fft %t2, type = IFFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>, %g : tensor<4x8xcomplex<f32>>)
  }
  return %r#0, %r#1 : tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>
}

// -----

// An fft result read through a relayout by an elementwise op is written by
// the call and read by the fused relayout: 2N.
func.func @fft_result_relayout_read_by_elementwise(%a: tensor<4x8xcomplex<f32>>) -> (tensor<8x4xcomplex<f32>>) {
  // expected-remark @below {{boundary=512 intermediate=512 time}}
  %r = distributed.DistributedKernel (%a : tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %x, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %t = stablehlo.transpose %f, dims = [1, 0] : (tensor<4x8xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
    %n = stablehlo.negate %t : tensor<8x4xcomplex<f32>>
    distributed.DistributedYield (%n : tensor<8x4xcomplex<f32>>)
  }
  return %r : tensor<8x4xcomplex<f32>>
}

// -----

// An fft result read through a relayout and then a slice: the fused pass
// reads only what the slice keeps (2x2, 32 bytes), so the intermediate bytes
// are the call's write (N) and that read.
func.func @fft_result_relayout_sliced(%a: tensor<4x8xcomplex<f32>>) -> (tensor<2x2xcomplex<f32>>) {
  // expected-remark @below {{boundary=288 intermediate=288 time}}
  %r = distributed.DistributedKernel (%a : tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<2x2xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %x, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %t = stablehlo.transpose %f, dims = [1, 0] : (tensor<4x8xcomplex<f32>>) -> tensor<8x4xcomplex<f32>>
    %s = stablehlo.slice %t [0:2, 0:2] : (tensor<8x4xcomplex<f32>>) -> tensor<2x2xcomplex<f32>>
    distributed.DistributedYield (%s : tensor<2x2xcomplex<f32>>)
  }
  return %r : tensor<2x2xcomplex<f32>>
}

// -----

// One relayout read by two ffts through two uneven reshapes, which move
// nothing: one buffer, written once and read by each call, 3N. N,
// 4x6xcomplex<f32>, is 192 bytes.
func.func @one_relayout_two_uneven_reshapes(%a: tensor<4x6xcomplex<f32>>) -> (tensor<4x6xcomplex<f32>>, tensor<8x3xcomplex<f32>>) {
  // expected-remark @below {{boundary=576 intermediate=576 time}}
  %r:2 = distributed.DistributedKernel (%a : tensor<4x6xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x6xcomplex<f32>>, tensor<8x3xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x6xcomplex<f32>>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<4x6xcomplex<f32>>) -> tensor<6x4xcomplex<f32>>
    %u = stablehlo.reshape %t : (tensor<6x4xcomplex<f32>>) -> tensor<4x6xcomplex<f32>>
    %v = stablehlo.reshape %t : (tensor<6x4xcomplex<f32>>) -> tensor<8x3xcomplex<f32>>
    %f = stablehlo.fft %u, type = FFT, length = [6] : (tensor<4x6xcomplex<f32>>) -> tensor<4x6xcomplex<f32>>
    %g = stablehlo.fft %v, type = FFT, length = [3] : (tensor<8x3xcomplex<f32>>) -> tensor<8x3xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x6xcomplex<f32>>, %g : tensor<8x3xcomplex<f32>>)
  }
  return %r#0, %r#1 : tensor<4x6xcomplex<f32>>, tensor<8x3xcomplex<f32>>
}

// -----

// A transpose past an uneven reshape is a relayout of unknown order, and
// feeding an fft it is charged: 2N, N = 192.
func.func @uneven_reshape_then_transpose_before_fft(%a: tensor<4x6xcomplex<f32>>) -> (tensor<4x6xcomplex<f32>>) {
  // expected-remark @below {{boundary=384 intermediate=384 time}}
  %r = distributed.DistributedKernel (%a : tensor<4x6xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x6xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x6xcomplex<f32>>):
    %u = stablehlo.reshape %x : (tensor<4x6xcomplex<f32>>) -> tensor<6x4xcomplex<f32>>
    %t = stablehlo.transpose %u, dims = [1, 0] : (tensor<6x4xcomplex<f32>>) -> tensor<4x6xcomplex<f32>>
    %f = stablehlo.fft %t, type = FFT, length = [6] : (tensor<4x6xcomplex<f32>>) -> tensor<4x6xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x6xcomplex<f32>>)
  }
  return %r : tensor<4x6xcomplex<f32>>
}

// -----

// An fft result read through an uneven reshape and a transpose: the call's
// write and the relayout's read, 2N.
func.func @uneven_reshape_then_transpose_after_fft(%a: tensor<4x6xcomplex<f32>>) -> (tensor<6x4xcomplex<f32>>) {
  // expected-remark @below {{boundary=384 intermediate=384 time}}
  %r = distributed.DistributedKernel (%a : tensor<4x6xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<6x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x6xcomplex<f32>>):
    %f = stablehlo.fft %x, type = FFT, length = [6] : (tensor<4x6xcomplex<f32>>) -> tensor<4x6xcomplex<f32>>
    %u = stablehlo.reshape %f : (tensor<4x6xcomplex<f32>>) -> tensor<6x4xcomplex<f32>>
    %t = stablehlo.transpose %u, dims = [1, 0] : (tensor<6x4xcomplex<f32>>) -> tensor<4x6xcomplex<f32>>
    %w = stablehlo.reshape %t : (tensor<4x6xcomplex<f32>>) -> tensor<6x4xcomplex<f32>>
    distributed.DistributedYield (%w : tensor<6x4xcomplex<f32>>)
  }
  return %r : tensor<6x4xcomplex<f32>>
}

// -----

// A cholesky between relayouts of its 2x8x8xf32 matrix (512 bytes) is
// charged 4 * 512.
func.func @cholesky_between_relayouts(%a: tensor<2x8x8xf32>) -> (tensor<2x8x8xf32>) {
  // expected-remark @below {{boundary=1024 intermediate=2048 time}}
  %r = distributed.DistributedKernel (%a : tensor<2x8x8xf32>) <[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>
    -> (tensor<2x8x8xf32>) <[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<2x8x8xf32>):
    %t = stablehlo.transpose %x, dims = [0, 2, 1] : (tensor<2x8x8xf32>) -> tensor<2x8x8xf32>
    %c = stablehlo.cholesky %t, lower = true : tensor<2x8x8xf32>
    %u = stablehlo.transpose %c, dims = [0, 2, 1] : (tensor<2x8x8xf32>) -> tensor<2x8x8xf32>
    distributed.DistributedYield (%u : tensor<2x8x8xf32>)
  }
  return %r : tensor<2x8x8xf32>
}

// -----

// A pointwise custom_call (mhlo.erf) is not a library call: it fuses with
// the relayouts around it, so only the boundary is charged.
func.func @negative_pointwise_custom_call(%a: tensor<8x4xf32>) -> (tensor<8x4xf32>) {
  // expected-remark @below {{boundary=256 intermediate=0 time}}
  %r = distributed.DistributedKernel (%a : tensor<8x4xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x4xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x4xf32>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x4xf32>) -> tensor<4x8xf32>
    %e = stablehlo.custom_call @mhlo.erf(%t) : (tensor<4x8xf32>) -> tensor<4x8xf32>
    %u = stablehlo.transpose %e, dims = [1, 0] : (tensor<4x8xf32>) -> tensor<8x4xf32>
    distributed.DistributedYield (%u : tensor<8x4xf32>)
  }
  return %r : tensor<8x4xf32>
}

// -----

// A captured value relayouted into an fft is charged as an argument is: N
// read, 2N for the relayout, N written.
func.func @captured_relayout_into_fft(%a: tensor<8x4xcomplex<f32>>, %b: tensor<8x4xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>) {
  %c = stablehlo.negate %b : tensor<8x4xcomplex<f32>>
  // expected-remark @below {{boundary=512 intermediate=512 time}}
  %r = distributed.DistributedKernel (%a : tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x4xcomplex<f32>>):
    %t = stablehlo.transpose %c, dims = [1, 0] : (tensor<8x4xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %f = stablehlo.fft %t, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  }
  return %r : tensor<4x8xcomplex<f32>>
}

// -----

// A pad read by two ffts is written once and read by each call: 3N.
func.func @pad_feeds_two_ffts(%a: tensor<4x6xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) {
  // expected-remark @below {{boundary=704 intermediate=768 time}}
  %r:2 = distributed.DistributedKernel (%a : tensor<4x6xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x6xcomplex<f32>>):
    %z = stablehlo.constant dense<(0.0, 0.0)> : tensor<complex<f32>>
    %p = stablehlo.pad %x, %z, low = [0, 0], high = [0, 2], interior = [0, 0] : (tensor<4x6xcomplex<f32>>, tensor<complex<f32>>) -> tensor<4x8xcomplex<f32>>
    %f = stablehlo.fft %p, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %g = stablehlo.fft %p, type = IFFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>, %g : tensor<4x8xcomplex<f32>>)
  }
  return %r#0, %r#1 : tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>
}

// -----

// A pad feeding an fft that is also returned: the boundary counts its
// write, so the call's read (N) is all the pass adds.
func.func @pad_feeds_fft_and_returned(%a: tensor<4x6xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) {
  // expected-remark @below {{boundary=704 intermediate=256 time}}
  %r:2 = distributed.DistributedKernel (%a : tensor<4x6xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x6xcomplex<f32>>):
    %z = stablehlo.constant dense<(0.0, 0.0)> : tensor<complex<f32>>
    %p = stablehlo.pad %x, %z, low = [0, 0], high = [0, 2], interior = [0, 0] : (tensor<4x6xcomplex<f32>>, tensor<complex<f32>>) -> tensor<4x8xcomplex<f32>>
    %f = stablehlo.fft %p, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%p : tensor<4x8xcomplex<f32>>, %f : tensor<4x8xcomplex<f32>>)
  }
  return %r#0, %r#1 : tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>
}

// -----

// A constant feeding an fft is free: only the result's write.
func.func @negative_constant_feeds_fft(%a: tensor<4x8xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>) {
  // expected-remark @below {{boundary=256 intermediate=0 time}}
  %r = distributed.DistributedKernel (%a : tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xcomplex<f32>>):
    %c = stablehlo.constant dense<(1.0, 0.0)> : tensor<4x8xcomplex<f32>>
    %f = stablehlo.fft %c, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  }
  return %r : tensor<4x8xcomplex<f32>>
}

// -----

// An fft result read by an elementwise op is written by the call and read
// by the op's pass: 2N.
func.func @fft_result_read_by_elementwise(%a: tensor<4x8xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>) {
  // expected-remark @below {{boundary=512 intermediate=512 time}}
  %r = distributed.DistributedKernel (%a : tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %x, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %n = stablehlo.negate %f : tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%n : tensor<4x8xcomplex<f32>>)
  }
  return %r : tensor<4x8xcomplex<f32>>
}

// -----

// An fft result read by two ffts is written once and read by each: 3N.
func.func @fft_result_read_by_two_ffts(%a: tensor<4x8xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) {
  // expected-remark @below {{boundary=768 intermediate=768 time}}
  %r:2 = distributed.DistributedKernel (%a : tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %x, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %g = stablehlo.fft %f, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %h = stablehlo.fft %f, type = IFFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%g : tensor<4x8xcomplex<f32>>, %h : tensor<4x8xcomplex<f32>>)
  }
  return %r#0, %r#1 : tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>
}

// -----

// An fft result read by an fft and by elementwise ops: written once, read
// by the call and once by the elementwise ops together, 3N.
func.func @fft_result_read_by_fft_and_elementwise(%a: tensor<4x8xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) {
  // expected-remark @below {{boundary=768 intermediate=768 time}}
  %r:2 = distributed.DistributedKernel (%a : tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %x, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %g = stablehlo.fft %f, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %n = stablehlo.negate %f : tensor<4x8xcomplex<f32>>
    %m = stablehlo.multiply %n, %f : tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%g : tensor<4x8xcomplex<f32>>, %m : tensor<4x8xcomplex<f32>>)
  }
  return %r#0, %r#1 : tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>
}

// -----

// An fft result read by a dot_general is written by the call and read by
// the contraction: 2N. The 8x4 operand (N) is read and the 4x4 result
// (128 bytes) written.
func.func @fft_result_read_by_dot_general(%a: tensor<4x8xcomplex<f32>>, %b: tensor<8x4xcomplex<f32>>) -> (tensor<4x4xcomplex<f32>>) {
  // expected-remark @below {{boundary=640 intermediate=512 time}}
  %r = distributed.DistributedKernel (%a : tensor<4x8xcomplex<f32>>, %b : tensor<8x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x4xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xcomplex<f32>>, %y: tensor<8x4xcomplex<f32>>):
    %f = stablehlo.fft %x, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %d = stablehlo.dot_general %f, %y, contracting_dims = [1] x [0] : (tensor<4x8xcomplex<f32>>, tensor<8x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
    distributed.DistributedYield (%d : tensor<4x4xcomplex<f32>>)
  }
  return %r : tensor<4x4xcomplex<f32>>
}

// -----

// Two dot_generals reading one argument read it twice. With the other two
// 8x8xf32 operands read and the sum written, 5 * 256 bytes.
func.func @two_dots_share_an_argument(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>, %c: tensor<8x8xf32>) -> (tensor<8x8xf32>) {
  // expected-remark @below {{boundary=1280 intermediate=0 time}}
  %r = distributed.DistributedKernel (%a : tensor<8x8xf32>, %b : tensor<8x8xf32>, %c : tensor<8x8xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x8xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>, %z: tensor<8x8xf32>):
    %d = stablehlo.dot_general %x, %y, contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    %e = stablehlo.dot_general %x, %z, contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    %s = stablehlo.add %d, %e : tensor<8x8xf32>
    distributed.DistributedYield (%s : tensor<8x8xf32>)
  }
  return %r : tensor<8x8xf32>
}

// -----

// An argument read by a dot_general and by an elementwise op is read by
// each pass: 2 * 256 bytes, beside the other operand read and the sum
// written.
func.func @argument_read_by_dot_and_elementwise(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) -> (tensor<8x8xf32>) {
  // expected-remark @below {{boundary=1024 intermediate=0 time}}
  %r = distributed.DistributedKernel (%a : tensor<8x8xf32>, %b : tensor<8x8xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x8xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>):
    %d = stablehlo.dot_general %x, %y, contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    %s = stablehlo.add %d, %x : tensor<8x8xf32>
    distributed.DistributedYield (%s : tensor<8x8xf32>)
  }
  return %r : tensor<8x8xf32>
}

// -----

// A dot_general takes a computed operand free: boundary only.
func.func @negative_dot_reads_computed_operand(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) -> (tensor<8x8xf32>) {
  // expected-remark @below {{boundary=768 intermediate=0 time}}
  %r = distributed.DistributedKernel (%a : tensor<8x8xf32>, %b : tensor<8x8xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x8xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>):
    %n = stablehlo.negate %x : tensor<8x8xf32>
    %d = stablehlo.dot_general %n, %y, contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    distributed.DistributedYield (%d : tensor<8x8xf32>)
  }
  return %r : tensor<8x8xf32>
}

// -----

// An input read by an fft and by a slice: the call reads it whole and the
// slice reads its 8 bytes.
func.func @input_read_by_fft_and_slice(%a: tensor<4x8xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>, tensor<1x1xcomplex<f32>>) {
  // expected-remark @below {{boundary=528 intermediate=0 time}}
  %r:2 = distributed.DistributedKernel (%a : tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>, tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %x, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %s = stablehlo.slice %x [0:1, 0:1] : (tensor<4x8xcomplex<f32>>) -> tensor<1x1xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>, %s : tensor<1x1xcomplex<f32>>)
  }
  return %r#0, %r#1 : tensor<4x8xcomplex<f32>>, tensor<1x1xcomplex<f32>>
}

// -----

// An fft result read by an fft and by a slice: written once, read whole by
// the call and 8 bytes by the slice.
func.func @fft_result_read_by_fft_and_slice(%a: tensor<4x8xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>, tensor<1x1xcomplex<f32>>) {
  // expected-remark @below {{boundary=520 intermediate=520 time}}
  %r:2 = distributed.DistributedKernel (%a : tensor<4x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<4x8xcomplex<f32>>, tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<4x8xcomplex<f32>>):
    %e = stablehlo.fft %x, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %f = stablehlo.fft %e, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    %s = stablehlo.slice %e [0:1, 0:1] : (tensor<4x8xcomplex<f32>>) -> tensor<1x1xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>, %s : tensor<1x1xcomplex<f32>>)
  }
  return %r#0, %r#1 : tensor<4x8xcomplex<f32>>, tensor<1x1xcomplex<f32>>
}

// -----

// An input read by a dot_general through a transpose, which its dimension
// numbers absorb, and by an add is read by each: 2 * 256 bytes, beside
// the other operand read and the sum written.
func.func @input_read_through_transpose_by_dot_general_and_add(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) -> (tensor<8x8xf32>) {
  // expected-remark @below {{boundary=1024 intermediate=0 time}}
  %r = distributed.DistributedKernel (%a : tensor<8x8xf32>, %b : tensor<8x8xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x8xf32>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>):
    %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<8x8xf32>) -> tensor<8x8xf32>
    %d = stablehlo.dot_general %t, %y, contracting_dims = [1] x [0] : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    %s = stablehlo.add %d, %x : tensor<8x8xf32>
    distributed.DistributedYield (%s : tensor<8x8xf32>)
  }
  return %r : tensor<8x8xf32>
}

// -----

// An fft result read by a dot_general through a transpose and by a negate:
// written once and read by each, 3 * 512 bytes for an 8x8 complex<f32>.
func.func @fft_result_read_through_transpose_by_dot_general_and_negate(%a: tensor<8x8xcomplex<f32>>, %b: tensor<8x8xcomplex<f32>>) -> (tensor<8x8xcomplex<f32>>) {
  // expected-remark @below {{boundary=1536 intermediate=1536 time}}
  %r = distributed.DistributedKernel (%a : tensor<8x8xcomplex<f32>>, %b : tensor<8x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>, <dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    -> (tensor<8x8xcomplex<f32>>) <[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<8x8xcomplex<f32>>, %y: tensor<8x8xcomplex<f32>>):
    %f = stablehlo.fft %x, type = FFT, length = [8] : (tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>>
    %t = stablehlo.transpose %f, dims = [1, 0] : (tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>>
    %d = stablehlo.dot_general %t, %y, contracting_dims = [1] x [0] : (tensor<8x8xcomplex<f32>>, tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>>
    %n = stablehlo.negate %f : tensor<8x8xcomplex<f32>>
    %s = stablehlo.add %d, %n : tensor<8x8xcomplex<f32>>
    distributed.DistributedYield (%s : tensor<8x8xcomplex<f32>>)
  }
  return %r : tensor<8x8xcomplex<f32>>
}

// -----

// A captured arith.constant feeding a cholesky is free, as a constant inside
// the body is: only the 2x8x8xf32 result (512 bytes) is written.
func.func @negative_captured_constant_into_cholesky(%a: tensor<2x8x8xf32>) -> (tensor<2x8x8xf32>) {
  %c = arith.constant dense<1.0> : tensor<2x8x8xf32>
  // expected-remark @below {{boundary=512 intermediate=0 time}}
  %r = distributed.DistributedKernel (%a : tensor<2x8x8xf32>) <[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>
    -> (tensor<2x8x8xf32>) <[<dim_partitioning_axes = [[], [], []] : unreduced_axes = []>]>
    axes () {
  ^bb0(%x: tensor<2x8x8xf32>):
    %l = stablehlo.cholesky %c, lower = true : tensor<2x8x8xf32>
    distributed.DistributedYield (%l : tensor<2x8x8xf32>)
  }
  return %r : tensor<2x8x8xf32>
}
