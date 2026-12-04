// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-compute-cost="optimistic=true" %s -o /dev/null

// The optimistic estimate's relayout bytes at library calls
// (OptimisticEstimate.h): a relayout next to a library call is written once
// and read once. N, a 4x8 or 8x4 tensor of complex<f32>, is 256 bytes.

// An fft alone moves its boundary only: N read and N written.
func.func @fft_alone(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  // expected-remark @below {{boundary=512 relayout=0 time}}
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
  // expected-remark @below {{boundary=512 relayout=512 time}}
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
  // expected-remark @below {{boundary=512 relayout=1024 time}}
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
  // expected-remark @below {{boundary=512 relayout=512 time}}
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
  // expected-remark @below {{boundary=768 relayout=256 time}}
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

// One relayout feeding two ffts is one buffer, charged once: 2N.
func.func @fft_relayout_feeds_two_calls(%a: tensor<8x4xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) {
  // expected-remark @below {{boundary=768 relayout=512 time}}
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
  // expected-remark @below {{boundary=256 relayout=512 time}}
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
  // expected-remark @below {{boundary=1032 relayout=2048 time}}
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
  // expected-remark @below {{boundary=768 relayout=0 time}}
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
  // expected-remark @below {{boundary=512 relayout=0 time}}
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

// A pad feeding an fft is not a relayout, so nothing is charged next to the
// call: the 4x6 argument (192 bytes) read and N written.
func.func @negative_pad_feeds_fft(%a: tensor<4x6xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  // expected-remark @below {{boundary=448 relayout=0 time}}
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
  // expected-remark @below {{boundary=768 relayout=256 time}}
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
  // expected-remark @below {{boundary=768 relayout=768 time}}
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

// Two transposes that make the same relayout are one buffer, charged once:
// 2N.
func.func @two_transposes_same_relayout(%a: tensor<8x4xcomplex<f32>>) -> (tensor<4x8xcomplex<f32>>, tensor<4x8xcomplex<f32>>) {
  // expected-remark @below {{boundary=768 relayout=512 time}}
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
  // expected-remark @below {{boundary=512 relayout=512 time}}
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
// reads only what the slice keeps (2x2, 32 bytes), so the relayout bytes
// are the call's write (N) and that read.
func.func @fft_result_relayout_sliced(%a: tensor<4x8xcomplex<f32>>) -> (tensor<2x2xcomplex<f32>>) {
  // expected-remark @below {{boundary=288 relayout=288 time}}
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
// nothing: one buffer, charged once. N, 4x6xcomplex<f32>, is 192 bytes.
func.func @one_relayout_two_uneven_reshapes(%a: tensor<4x6xcomplex<f32>>) -> (tensor<4x6xcomplex<f32>>, tensor<8x3xcomplex<f32>>) {
  // expected-remark @below {{boundary=576 relayout=384 time}}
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
  // expected-remark @below {{boundary=384 relayout=384 time}}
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
  // expected-remark @below {{boundary=384 relayout=384 time}}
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
  // expected-remark @below {{boundary=1024 relayout=2048 time}}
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
  // expected-remark @below {{boundary=256 relayout=0 time}}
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
  // expected-remark @below {{boundary=512 relayout=512 time}}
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
