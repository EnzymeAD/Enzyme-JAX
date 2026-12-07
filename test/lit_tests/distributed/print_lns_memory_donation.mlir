// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=none memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=GATHER

// How the memory account holds the values main returns. Without donation a
// returned value has a buffer of its own for the whole program. Returned in a
// donated argument's buffer (tf.aliasing_output), it takes that buffer, which
// the argument holds throughout. Every tensor is 8x16 f32, 512 bytes, and the
// barriers keep the ops in kernels of their own. The first RUN line shards
// nothing; the second applies plan 0 to the first case only (check prefix
// GATHER).

// donated_resharded: the reshard point gives the exponential's second
// dimension its own axis, so ConvertMainToDistributedFunction reshards z to
// w's layout through an edge into `end`. Under no sharding that edge moves no
// data, but z is not laid out as w, so the account holds it as a tensor of its
// own up to `end`, where XLA could alias it: an upper bound. The kernel holds
// x as its buffer, and y is held through the exponential, which reads it
// through an edge:
//  - negate and add: 1024 + y 512, and the buffer x 512 = 2048;
//  - exponential: 1024 + y + z = 2048;
//  - end: 1024 + z = 1536.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 2048 buffers 512 copies []{{$}}
// CHECK-NEXT: point 1 step 2: held 2048 copies []{{$}}
// CHECK-NEXT: point 2 end: held 1536 copies []{{$}}
// CHECK: remark: memory matches the parts
//
// Plan 0 halves the exponential's axis, so z is 256 and both edges move data:
// the first slices y into the exponential's halves, and the one into `end`
// gathers z back into w's whole layout. Its copy is written in w's buffer and
// holds no bytes of its own; without donation it would be held from the
// first point.
//  - negate and add: 2048;
//  - exponential: 1024 + y + the first copy 256 + z 256 = 2048;
//  - end: 1024 + z = 1280.
// GATHER-LABEL: remark: memory: capacity none
// GATHER-NEXT: point 0 step 0: held 2048 buffers 512 copies []{{$}}
// GATHER-NEXT: point 1 step 2: held 2048 copies [1:256]{{$}}
// GATHER-NEXT: point 2 end: held 1280 copies []{{$}}
// GATHER: remark: memory matches the parts
module @donated_resharded {
  func.func public @main(%a: tensor<8x16xf32>, %w: tensor<8x16xf32> {tf.aliasing_output = 0 : i32}) -> tensor<8x16xf32> {
    %x = stablehlo.negate %a : tensor<8x16xf32>
    %y = stablehlo.add %x, %w : tensor<8x16xf32>
    %y2 = stablehlo.custom_call @enzymexla_reshard_point(%y) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, k]) {i=8, j=16, k=16}, custom>} : (tensor<8x16xf32>) -> tensor<8x16xf32>
    %z = stablehlo.exponential %y2 : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}

// -----

// donated_same_layout: z, returned in w's buffer, is laid out as w and nothing
// reads w after the add, so z holds no bytes of its own. a and w are held
// throughout (1024):
//  - negate and barrier: 1024 + x 512 = 1536;
//  - add: 1024 + x, z in w's buffer, 1536;
//  - end: 1024.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 1536 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 1536 copies []{{$}}
// CHECK-NEXT: point 2 step 2: held 1536 copies []{{$}}
// CHECK-NEXT: point 3 end: held 1024 copies []{{$}}
// CHECK: remark: memory matches the parts
module @donated_same_layout {
  func.func public @main(%a: tensor<8x16xf32>, %w: tensor<8x16xf32> {tf.aliasing_output = 0 : i32}) -> tensor<8x16xf32> {
    %x = stablehlo.negate %a : tensor<8x16xf32>
    %b = stablehlo.optimization_barrier %x : tensor<8x16xf32>
    %z = stablehlo.add %b, %w : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}

// -----

// negative_not_donated: the same program without donation. z has a buffer of
// its own from the first point: 512 more at every point.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 2048 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 2048 copies []{{$}}
// CHECK-NEXT: point 2 step 2: held 2048 copies []{{$}}
// CHECK-NEXT: point 3 end: held 1536 copies []{{$}}
// CHECK: remark: memory matches the parts
module @negative_not_donated {
  func.func public @main(%a: tensor<8x16xf32>, %w: tensor<8x16xf32>) -> tensor<8x16xf32> {
    %x = stablehlo.negate %a : tensor<8x16xf32>
    %b = stablehlo.optimization_barrier %x : tensor<8x16xf32>
    %z = stablehlo.add %b, %w : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}

// -----

// negative_argument_read_later: the multiply reads w after the add, on which
// it depends, so z can't take w's buffer: XLA writes z into it at the end.
// z is a tensor of its own from its point, not the first; v, returned without
// donation, is held from the first point:
//  - negate and barrier: 1024 + x + v = 2048;
//  - add: 1024 + x + z + v = 2560;
//  - barrier, multiply and end: 1024 + z + v = 2048.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 2048 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 2048 copies []{{$}}
// CHECK-NEXT: point 2 step 2: held 2560 copies []{{$}}
// CHECK-NEXT: point 3 step 3: held 2048 copies []{{$}}
// CHECK-NEXT: point 4 step 4: held 2048 copies []{{$}}
// CHECK-NEXT: point 5 end: held 2048 copies []{{$}}
// CHECK: remark: memory matches the parts
module @negative_argument_read_later {
  func.func public @main(%a: tensor<8x16xf32>, %w: tensor<8x16xf32> {tf.aliasing_output = 0 : i32}) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
    %x = stablehlo.negate %a : tensor<8x16xf32>
    %b = stablehlo.optimization_barrier %x : tensor<8x16xf32>
    %z = stablehlo.add %b, %w : tensor<8x16xf32>
    %c = stablehlo.optimization_barrier %z : tensor<8x16xf32>
    %v = stablehlo.multiply %c, %w : tensor<8x16xf32>
    return %z, %v : tensor<8x16xf32>, tensor<8x16xf32>
  }
}

// -----

// negative_argument_also_returned: main returns w itself beside z, so `end`
// reads w after the add and z can't take w's buffer. z is a tensor of its own
// from its point:
//  - negate and barrier: 1024 + x = 1536;
//  - add: 1024 + x + z = 2048;
//  - end: 1024 + z = 1536.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 1536 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 1536 copies []{{$}}
// CHECK-NEXT: point 2 step 2: held 2048 copies []{{$}}
// CHECK-NEXT: point 3 end: held 1536 copies []{{$}}
// CHECK: remark: memory matches the parts
module @negative_argument_also_returned {
  func.func public @main(%a: tensor<8x16xf32>, %w: tensor<8x16xf32> {tf.aliasing_output = 0 : i32}) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
    %x = stablehlo.negate %a : tensor<8x16xf32>
    %b = stablehlo.optimization_barrier %x : tensor<8x16xf32>
    %z = stablehlo.add %b, %w : tensor<8x16xf32>
    return %z, %w : tensor<8x16xf32>, tensor<8x16xf32>
  }
}

// -----

// negative_returned_twice: z is returned twice, into w's buffer and into one
// of its own, so it keeps a buffer of its own, held from the first point as a
// result without donation is, and XLA copies it into w's buffer at the end:
//  - negate and barrier: 1024 + x + z = 2048;
//  - add: 2048;
//  - end: 1024 + z = 1536.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 2048 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 2048 copies []{{$}}
// CHECK-NEXT: point 2 step 2: held 2048 copies []{{$}}
// CHECK-NEXT: point 3 end: held 1536 copies []{{$}}
// CHECK: remark: memory matches the parts
module @negative_returned_twice {
  func.func public @main(%a: tensor<8x16xf32>, %w: tensor<8x16xf32> {tf.aliasing_output = 0 : i32}) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
    %x = stablehlo.negate %a : tensor<8x16xf32>
    %b = stablehlo.optimization_barrier %x : tensor<8x16xf32>
    %z = stablehlo.add %b, %w : tensor<8x16xf32>
    return %z, %z : tensor<8x16xf32>, tensor<8x16xf32>
  }
}

// -----

// negative_read_through_barrier: the first barrier passes w's buffer on, and
// the multiply reads it after the add, on which it depends, so z can't take
// w's buffer. v, returned without donation, is held from the first point:
//  - barrier on w: 1024 + v = 1536;
//  - negate and barrier: 1024 + x + v = 2048;
//  - add: 1024 + x + z + v = 2560;
//  - barrier, multiply and end: 1024 + z + v = 2048.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 1536 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 2048 copies []{{$}}
// CHECK-NEXT: point 2 step 2: held 2048 copies []{{$}}
// CHECK-NEXT: point 3 step 3: held 2560 copies []{{$}}
// CHECK-NEXT: point 4 step 4: held 2048 copies []{{$}}
// CHECK-NEXT: point 5 step 5: held 2048 copies []{{$}}
// CHECK-NEXT: point 6 end: held 2048 copies []{{$}}
// CHECK: remark: memory matches the parts
module @negative_read_through_barrier {
  func.func public @main(%a: tensor<8x16xf32>, %w: tensor<8x16xf32> {tf.aliasing_output = 0 : i32}) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
    %wb = stablehlo.optimization_barrier %w : tensor<8x16xf32>
    %x = stablehlo.negate %a : tensor<8x16xf32>
    %b = stablehlo.optimization_barrier %x : tensor<8x16xf32>
    %z = stablehlo.add %b, %a : tensor<8x16xf32>
    %c = stablehlo.optimization_barrier %z : tensor<8x16xf32>
    %v = stablehlo.multiply %c, %wb : tensor<8x16xf32>
    return %z, %v : tensor<8x16xf32>, tensor<8x16xf32>
  }
}
