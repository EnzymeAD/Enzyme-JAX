// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program %s -o /dev/null | FileCheck %s

// Fused views in the scorer's peak memory (FusionViews.h): ops XLA fuses into
// every reader hold no buffer of their own; their readers read their inputs.
// Every 64-element f32 tensor is 256 bytes and every 4x64 f32 tensor 1024
// bytes. Reverses make the buffers the views read.

// A broadcast read in a later region costs its input, not its output. r0
// reverses x into a and makes the view b = broadcast(exp(a)); r1 adds b to the
// all-reduce of y. a is held to r1, b nowhere: at r1, x 256 + y 1024 + a 256 +
// the all-reduce's copy 1024 + the sum 1024.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 3584,
// CHECK:        "peak_region": 1,
module @broadcast_read_later {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<64xf32>, %y: tensor<4x64xf32>) -> tensor<4x64xf32> {
    %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
    %e = stablehlo.exponential %a : tensor<64xf32>
    %b = stablehlo.broadcast_in_dim %e, dims = [1] : (tensor<64xf32>) -> tensor<4x64xf32>
    %r = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %s = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) : (tensor<4x64xf32>) -> tensor<4x64xf32>
    %s = stablehlo.add %b, %r : tensor<4x64xf32>
    return %s : tensor<4x64xf32>
  }
}

// -----

// A view of an argument read in a later region costs nothing: at r1, x 256 +
// y 1024 + the all-reduce's copy 1024 + the sum 1024.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 3328,
module @view_of_argument {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<64xf32>, %y: tensor<4x64xf32>) -> tensor<4x64xf32> {
    %b = stablehlo.broadcast_in_dim %x, dims = [1] : (tensor<64xf32>) -> tensor<4x64xf32>
    %r = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %s = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) : (tensor<4x64xf32>) -> tensor<4x64xf32>
    %s = stablehlo.add %b, %r : tensor<4x64xf32>
    return %s : tensor<4x64xf32>
  }
}

// -----

// Views within one region are no buffers: the reduction reads a through b and
// n, so a is held from its op through the reduction and nothing else is.
// Held: x 256 + the result 256 + a 256.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 768,
module @views_in_one_region {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<64xf32>) -> tensor<64xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
    %b = stablehlo.broadcast_in_dim %a, dims = [1] : (tensor<64xf32>) -> tensor<4x64xf32>
    %n = stablehlo.negate %b : tensor<4x64xf32>
    %r = stablehlo.reduce(%n init: %zero) applies stablehlo.add across dimensions = [0] : (tensor<4x64xf32>, tensor<f32>) -> tensor<64xf32>
    return %r : tensor<64xf32>
  }
}

// -----

// An op of two inputs held past its last reader anyway is a view too: m, the
// product of a broadcast of x and y, both arguments, holds nothing, and r1's
// sum reads x and y. At r1, x 256 + y 1024 + the all-reduce's copy 1024 + the
// sum 1024.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 3328,
module @two_inputs_held_anyway {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<64xf32>, %y: tensor<4x64xf32>) -> tensor<4x64xf32> {
    %b = stablehlo.broadcast_in_dim %x, dims = [1] : (tensor<64xf32>) -> tensor<4x64xf32>
    %m = stablehlo.multiply %b, %y : tensor<4x64xf32>
    %r = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %s = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) : (tensor<4x64xf32>) -> tensor<4x64xf32>
    %s = stablehlo.add %m, %r : tensor<4x64xf32>
    return %s : tensor<4x64xf32>
  }
}

// -----

// A select is an elementwise op of several inputs too, though StableHLO marks
// it only as broadcasting elementwise: m = select(p, broadcast(x), y), all of
// whose inputs are arguments, holds nothing. At r1, p 256 + x 256 + y 1024 +
// the all-reduce's copy 1024 + the sum 1024.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 3584,
module @select_inputs_held_anyway {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%p: tensor<4x64xi1>, %x: tensor<64xf32>, %y: tensor<4x64xf32>) -> tensor<4x64xf32> {
    %b = stablehlo.broadcast_in_dim %x, dims = [1] : (tensor<64xf32>) -> tensor<4x64xf32>
    %m = stablehlo.select %p, %b, %y : tensor<4x64xi1>, tensor<4x64xf32>
    %r = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %s = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) : (tensor<4x64xf32>) -> tensor<4x64xf32>
    %s = stablehlo.add %m, %r : tensor<4x64xf32>
    return %s : tensor<4x64xf32>
  }
}

// -----

// So is a clamp, here with scalar bounds: m = clamp(low, y, high) holds
// nothing. At r1, low 4 + high 4 + y 1024 + the all-reduce's copy 1024 + the
// sum 1024.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 3080,
module @clamp_scalar_bounds {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%low: tensor<f32>, %high: tensor<f32>, %y: tensor<4x64xf32>) -> tensor<4x64xf32> {
    %m = stablehlo.clamp %low, %y, %high : (tensor<f32>, tensor<4x64xf32>, tensor<f32>) -> tensor<4x64xf32>
    %r = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %s = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) : (tensor<4x64xf32>) -> tensor<4x64xf32>
    %s = stablehlo.add %m, %r : tensor<4x64xf32>
    return %s : tensor<4x64xf32>
  }
}

// -----

// An op of two inputs that extends a smaller input is a view too. r0
// multiplies the view b of a = rev(x) by y into m, which r1 reads; a is read
// nowhere else, so fusing m holds a (256 bytes) to r1 in place of m (1024).
// At r1, x 256 + y 1024 + a 256 + the all-reduce's copy 1024 + the sum 1024.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 3584,
// CHECK:        "peak_region": 1,
module @two_inputs_extending_smaller_input {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<64xf32>, %y: tensor<4x64xf32>) -> tensor<4x64xf32> {
    %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
    %b = stablehlo.broadcast_in_dim %a, dims = [1] : (tensor<64xf32>) -> tensor<4x64xf32>
    %m = stablehlo.multiply %b, %y : tensor<4x64xf32>
    %r = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %s = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) : (tensor<4x64xf32>) -> tensor<4x64xf32>
    %s = stablehlo.add %m, %r : tensor<4x64xf32>
    return %s : tensor<4x64xf32>
  }
}

// -----

// The divide of attention's softmax, exp / broadcast(row sum), read after the
// row sum's last other read: fusing it extends the row sum s (16 bytes),
// much smaller than the quotient p (1024), so p is a view and holds nothing.
// e = exp(a) is a view of a, which u reads later anyway. At r1, x 1024 +
// y 1024 + a 1024 + s 16 + the all-reduce's copy 1024 + q 1024 + u 1024.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 6160,
// CHECK:        "peak_region": 1,
module @divide_by_small_broadcast {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<4x64xf32>, %y: tensor<4x64xf32>) -> tensor<4x64xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %a = stablehlo.reverse %x, dims = [1] : tensor<4x64xf32>
    %e = stablehlo.exponential %a : tensor<4x64xf32>
    %s = stablehlo.reduce(%e init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<4x64xf32>, tensor<f32>) -> tensor<4xf32>
    %b = stablehlo.broadcast_in_dim %s, dims = [0] : (tensor<4xf32>) -> tensor<4x64xf32>
    %p = stablehlo.divide %e, %b : tensor<4x64xf32>
    %r = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %t = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %t : tensor<f32>
    }) : (tensor<4x64xf32>) -> tensor<4x64xf32>
    %q = stablehlo.multiply %p, %r : tensor<4x64xf32>
    %u = stablehlo.multiply %q, %a : tensor<4x64xf32>
    return %u : tensor<4x64xf32>
  }
}

// -----

// Extending an input that is itself a view of several inputs extends its
// inputs in turn, as in attention's masked scores. sel = select(mask,
// convert(s), -inf) is a view: it extends only the bf16 dot output s (8192
// bytes), smaller than sel (16384). sub = sel - broadcast(max) is then a view
// too: through sel it extends s and the row maxima mx (256), not sel's 16384.
// At r1, the arguments q, k, mask (4096 each) and y (16384) + s 8192 + mx 256
// + the all-reduce's copy 16384 + the product 16384.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 69888,
// CHECK:        "peak_region": 1,
module @softmax_scores_through_views {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%q: tensor<64x32xbf16>, %k: tensor<32x64xbf16>, %mask: tensor<64x64xi1>, %y: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %ninf = stablehlo.constant dense<-1.0e30> : tensor<f32>
    %s = stablehlo.dot_general %q, %k, contracting_dims = [1] x [0] : (tensor<64x32xbf16>, tensor<32x64xbf16>) -> tensor<64x64xbf16>
    %c = stablehlo.convert %s : (tensor<64x64xbf16>) -> tensor<64x64xf32>
    %n = stablehlo.broadcast_in_dim %ninf, dims = [] : (tensor<f32>) -> tensor<64x64xf32>
    %sel = stablehlo.select %mask, %c, %n : tensor<64x64xi1>, tensor<64x64xf32>
    %mx = stablehlo.reduce(%sel init: %ninf) applies stablehlo.maximum across dimensions = [1] : (tensor<64x64xf32>, tensor<f32>) -> tensor<64xf32>
    %mb = stablehlo.broadcast_in_dim %mx, dims = [0] : (tensor<64xf32>) -> tensor<64x64xf32>
    %sub = stablehlo.subtract %sel, %mb : tensor<64x64xf32>
    %e = stablehlo.exponential %sub : tensor<64x64xf32>
    %r = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %t = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %t : tensor<f32>
    }) : (tensor<64x64xf32>) -> tensor<64x64xf32>
    %out = stablehlo.multiply %e, %r : tensor<64x64xf32>
    return %out : tensor<64x64xf32>
  }
}

// -----

// Negative: an op of two inputs whose fusing would extend inputs as large as
// its result or larger keeps its buffer. r0 adds a = rev(x) and c = rev(w),
// read nowhere else, into m, which r1 reads: fusing m would hold a and c
// (2048 bytes) to r1 in place of m (1024). At r1, x, w and y 1024 each + m
// 1024 + the all-reduce's copy 1024 + the sum 1024: 6144, where a view would
// give 7168.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 6144,
module @negative_large_inputs_extended {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<4x64xf32>, %w: tensor<4x64xf32>, %y: tensor<4x64xf32>) -> tensor<4x64xf32> {
    %a = stablehlo.reverse %x, dims = [1] : tensor<4x64xf32>
    %c = stablehlo.reverse %w, dims = [1] : tensor<4x64xf32>
    %m = stablehlo.add %a, %c : tensor<4x64xf32>
    %r = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %t = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %t : tensor<f32>
    }) : (tensor<4x64xf32>) -> tensor<4x64xf32>
    %s = stablehlo.add %m, %r : tensor<4x64xf32>
    return %s : tensor<4x64xf32>
  }
}

// -----

// A chain read by a dot is materialized where it is computed, sized as the
// dot reads it: the bf16 c (512 bytes) is r0's output, held to the dot, and
// the f32 broadcast b (1024) holds nothing. a is not held past c. At r1:
// x 256 + w 8192 + c 512 + the all-reduce's copy 8192 + the dot's result 512.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 17664,
// CHECK:        "peak_region": 1,
module @chain_materialized_at_dot {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<64xf32>, %w: tensor<64x64xbf16>) -> tensor<4x64xbf16> {
    %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
    %b = stablehlo.broadcast_in_dim %a, dims = [1] : (tensor<64xf32>) -> tensor<4x64xf32>
    %c = stablehlo.convert %b : (tensor<4x64xf32>) -> tensor<4x64xbf16>
    %r = "stablehlo.all_reduce"(%w) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%lhs: tensor<bf16>, %rhs: tensor<bf16>):
      %s = stablehlo.add %lhs, %rhs : tensor<bf16>
      stablehlo.return %s : tensor<bf16>
    }) : (tensor<64x64xbf16>) -> tensor<64x64xbf16>
    %d = stablehlo.dot_general %c, %r, contracting_dims = [1] x [0] : (tensor<4x64xbf16>, tensor<64x64xbf16>) -> tensor<4x64xbf16>
    return %d : tensor<4x64xbf16>
  }
}

// -----

// A view read by a collective is materialized: b (1024 bytes) is r0's output,
// held with the all-reduce's copy, and a is r0's buffer, held until b is
// made. Held: x 256 + b 1024 + the copy 1024 + r0's buffers 256.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 2560,
module @view_materialized_at_collective {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<64xf32>) -> tensor<4x64xf32> {
    %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
    %b = stablehlo.broadcast_in_dim %a, dims = [1] : (tensor<64xf32>) -> tensor<4x64xf32>
    %r = "stablehlo.all_reduce"(%b) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %s = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) : (tensor<4x64xf32>) -> tensor<4x64xf32>
    return %r : tensor<4x64xf32>
  }
}

// -----

// A view of a buffer that a dynamic_update_slice then overwrites in place is
// materialized before the update: n = negate(a) is a buffer, read by the sum
// after the update. With a, n and the sum each 256 bytes and the arguments
// 292, the region holds 1060.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 1060,
module @view_of_overwritten_buffer {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<64xf32>, %u: tensor<8xf32>, %i: tensor<i32>) -> tensor<64xf32> {
    %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
    %n = stablehlo.negate %a : tensor<64xf32>
    %d = stablehlo.dynamic_update_slice %a, %u, %i : (tensor<64xf32>, tensor<8xf32>, tensor<i32>) -> tensor<64xf32>
    %s = stablehlo.add %n, %d : tensor<64xf32>
    return %s : tensor<64xf32>
  }
}

// -----

// The same when the update reaches a's buffer through an optimization_barrier
// of a: n is still materialized before the update.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 1060,
module @view_of_buffer_overwritten_through_barrier {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<64xf32>, %u: tensor<8xf32>, %i: tensor<i32>) -> tensor<64xf32> {
    %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
    %n = stablehlo.negate %a : tensor<64xf32>
    %b = stablehlo.optimization_barrier %a : tensor<64xf32>
    %d = stablehlo.dynamic_update_slice %b, %u, %i : (tensor<64xf32>, tensor<8xf32>, tensor<i32>) -> tensor<64xf32>
    %s = stablehlo.add %n, %d : tensor<64xf32>
    return %s : tensor<64xf32>
  }
}

// -----

// The same when the update writes a reshape of a, an alias of its buffer.
// The arguments are 296 bytes here.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 1064,
module @view_of_buffer_overwritten_through_alias {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<64xf32>, %u: tensor<8x1xf32>, %i: tensor<i32>, %j: tensor<i32>) -> tensor<64xf32> {
    %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
    %n = stablehlo.negate %a : tensor<64xf32>
    %r = stablehlo.reshape %a : (tensor<64xf32>) -> tensor<64x1xf32>
    %d = stablehlo.dynamic_update_slice %r, %u, %i, %j : (tensor<64x1xf32>, tensor<8x1xf32>, tensor<i32>, tensor<i32>) -> tensor<64x1xf32>
    %e = stablehlo.reshape %d : (tensor<64x1xf32>) -> tensor<64xf32>
    %s = stablehlo.add %n, %e : tensor<64xf32>
    return %s : tensor<64xf32>
  }
}

// -----

// Negative: an update of an argument copies it rather than writing in place,
// so a view of the argument read after it stays fused: n = negate(x) holds
// nothing. The region holds the arguments 292, a 256, the update's copy 256,
// s 256 and t 256: 1316.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 1316,
module @negative_view_of_argument_updated_by_copy {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<64xf32>, %u: tensor<8xf32>, %i: tensor<i32>) -> tensor<64xf32> {
    %a = stablehlo.reverse %x, dims = [0] : tensor<64xf32>
    %n = stablehlo.negate %x : tensor<64xf32>
    %d = stablehlo.dynamic_update_slice %x, %u, %i : (tensor<64xf32>, tensor<8xf32>, tensor<i32>) -> tensor<64xf32>
    %s = stablehlo.add %n, %d : tensor<64xf32>
    %t = stablehlo.add %s, %a : tensor<64xf32>
    return %t : tensor<64xf32>
  }
}

// -----

// A reshape is an alias of its input's buffer, never materialized: the dot
// reads a through it. At r1: x 1024 + w 8192 + a 1024 + the all-reduce's copy
// 8192 + the dot's result 128.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 18560,
module @reshape_alias_read_by_dot {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @main(%x: tensor<4x64xf32>, %w: tensor<128x16xf32>) -> tensor<2x16xf32> {
    %a = stablehlo.reverse %x, dims = [0] : tensor<4x64xf32>
    %t = stablehlo.reshape %a : (tensor<4x64xf32>) -> tensor<2x128xf32>
    %r = "stablehlo.all_reduce"(%w) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
    ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
      %s = stablehlo.add %lhs, %rhs : tensor<f32>
      stablehlo.return %s : tensor<f32>
    }) : (tensor<128x16xf32>) -> tensor<128x16xf32>
    %d = stablehlo.dot_general %t, %r, contracting_dims = [1] x [0] : (tensor<2x128xf32>, tensor<128x16xf32>) -> tensor<2x16xf32>
    return %d : tensor<2x16xf32>
  }
}
