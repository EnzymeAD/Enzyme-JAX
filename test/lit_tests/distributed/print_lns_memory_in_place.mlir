// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=none memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=0 memory=true memory-check=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EDGE

// A dynamic_update_slice that writes over its kernel's operand in place makes
// no new tensor in the memory account: its result is the operand's tensor,
// held until the last point reading either. Each op below is a kernel of its
// own (the barriers keep the update's slice in a kernel apart). x, y, z and w
// are 8x16 f32, 512 bytes. Main's arguments a (512), u (64), v (64) and i (4)
// are held throughout, and so is each value main returns. The first RUN line
// shards nothing, so every edge moves no data and aliases its input; the
// second applies plan 0 to the first case only (check prefix EDGE).

// The update writes x in place, as nothing else reads x:
//  - negate: arguments 580 + x + z = 1604;
//  - barrier: 1604;
//  - update: y is x's tensor, 1604 (2116 with a copy);
//  - exponential: x + z = 1604;
//  - end: arguments + z = 1092.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 1604 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 1604 copies []{{$}}
// CHECK-NEXT: point 2 step 3: held 1604 copies []{{$}}
// CHECK-NEXT: point 3 step 5: held 1604 copies []{{$}}
// CHECK-NEXT: point 4 end: held 1092 copies []{{$}}
// CHECK: remark: memory matches the parts
//
// Plan 0 halves the rows of a and x, while the update's kernel reads x whole,
// so the edge into it moves data: its 512-byte copy is the buffer the update
// writes, held through the exponential, which reads y. x itself is needed
// only until that edge runs, so it is held through the update, the first
// point after the edge. z (512 bytes), which main returns, is held at every
// point. Arguments 324 (a 256):
//  - negate: 324 + x 256 + z = 1092;
//  - barrier: 1092;
//  - update: x + the copy + z = 1604 (2116 with y a tensor of its own);
//  - exponential: the copy + z = 1348;
//  - end: arguments + z = 836.
// EDGE-LABEL: remark: memory: capacity none
// EDGE-NEXT: point 0 step 0: held 1092 copies []{{$}}
// EDGE-NEXT: point 1 step 1: held 1092 copies []{{$}}
// EDGE-NEXT: point 2 step 3: held 1604 copies [2:512]{{$}}
// EDGE-NEXT: point 3 step 5: held 1348 copies [2:512]{{$}}
// EDGE-NEXT: point 4 end: held 836 copies []{{$}}
// EDGE: remark: memory matches the parts
module @in_place {
  func.func public @main(%a: tensor<8x16xf32>, %u: tensor<1x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
    %x = stablehlo.negate %a : tensor<8x16xf32>
    %b = stablehlo.optimization_barrier %u : tensor<1x16xf32>
    %y = stablehlo.dynamic_update_slice %x, %b, %i, %i : (tensor<8x16xf32>, tensor<1x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    %z = stablehlo.exponential %y : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}

// -----

// Two updates in a row, which land in one kernel: the first writes the
// kernel's operand x in place, the second the first's result in place within
// the body, so the kernel's result is x's tensor. Arguments 644:
//  - negate: 644 + x + z = 1668;
//  - barriers: 1668;
//  - updates: 1668 (2180 with a copy);
//  - exponential: x + z = 1668;
//  - end: arguments + z = 1156.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 1668 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 1668 copies []{{$}}
// CHECK-NEXT: point 2 step 2: held 1668 copies []{{$}}
// CHECK-NEXT: point 3 step 4: held 1668 copies []{{$}}
// CHECK-NEXT: point 4 step 6: held 1668 copies []{{$}}
// CHECK-NEXT: point 5 end: held 1156 copies []{{$}}
// CHECK: remark: memory matches the parts
module @in_place_chain {
  func.func public @main(%a: tensor<8x16xf32>, %u: tensor<1x16xf32>, %v: tensor<1x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
    %x = stablehlo.negate %a : tensor<8x16xf32>
    %b = stablehlo.optimization_barrier %u : tensor<1x16xf32>
    %y = stablehlo.dynamic_update_slice %x, %b, %i, %i : (tensor<8x16xf32>, tensor<1x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    %c = stablehlo.optimization_barrier %v : tensor<1x16xf32>
    %y2 = stablehlo.dynamic_update_slice %y, %c, %i, %i : (tensor<8x16xf32>, tensor<1x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    %z = stablehlo.exponential %y2 : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}

// -----

// Another reader of x, w = sin(x), which the program returns, runs before the
// update, so the update still writes x in place:
//  - negate: 580 + x + w + z = 2116;
//  - barrier: 2116;
//  - sine: 2116;
//  - update: y is x's tensor, 2116 (2628 with a copy);
//  - exponential: x + w + z = 2116;
//  - end: arguments + z + w = 1604.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 2116 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 2116 copies []{{$}}
// CHECK-NEXT: point 2 step 3: held 2116 copies []{{$}}
// CHECK-NEXT: point 3 step 4: held 2116 copies []{{$}}
// CHECK-NEXT: point 4 step 6: held 2116 copies []{{$}}
// CHECK-NEXT: point 5 end: held 1604 copies []{{$}}
// CHECK: remark: memory matches the parts
module @in_place_other_reader_first {
  func.func public @main(%a: tensor<8x16xf32>, %u: tensor<1x16xf32>, %i: tensor<i32>) -> (tensor<8x16xf32>, tensor<8x16xf32>) {
    %x = stablehlo.negate %a : tensor<8x16xf32>
    %b = stablehlo.optimization_barrier %u : tensor<1x16xf32>
    %y = stablehlo.dynamic_update_slice %x, %b, %i, %i : (tensor<8x16xf32>, tensor<1x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    %z = stablehlo.exponential %y : tensor<8x16xf32>
    %w = stablehlo.sine %x : tensor<8x16xf32>
    return %z, %w : tensor<8x16xf32>, tensor<8x16xf32>
  }
}

// -----

// x is read again by the add, which depends on the update through z, so the
// update copies x and y is a tensor of its own:
//  - negate: 580 + x + w = 1604;
//  - barrier: 1604;
//  - update: x + y + w = 2116;
//  - exponential and add, one kernel: x + y + w = 2116, z being a fused view
//    (FusionViews.h) the add reads;
//  - end: arguments + w = 1092.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 1604 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 1604 copies []{{$}}
// CHECK-NEXT: point 2 step 3: held 2116 copies []{{$}}
// CHECK-NEXT: point 3 step 5: held 2116 copies []{{$}}
// CHECK-NEXT: point 4 end: held 1092 copies []{{$}}
// CHECK: remark: memory matches the parts
module @negative_dependent_reader_after {
  func.func public @main(%a: tensor<8x16xf32>, %u: tensor<1x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
    %x = stablehlo.negate %a : tensor<8x16xf32>
    %b = stablehlo.optimization_barrier %u : tensor<1x16xf32>
    %y = stablehlo.dynamic_update_slice %x, %b, %i, %i : (tensor<8x16xf32>, tensor<1x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    %z = stablehlo.exponential %y : tensor<8x16xf32>
    %w = stablehlo.add %z, %x : tensor<8x16xf32>
    return %w : tensor<8x16xf32>
  }
}

// -----

// The update writes main's argument a, which is not donated, so it copies a:
//  - barrier: arguments 580 + z = 1092;
//  - update: a + y + z = 1604 (1092 in place);
//  - exponential: y + z = 1604;
//  - end: arguments + z = 1092.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 1: held 1092 copies []{{$}}
// CHECK-NEXT: point 1 step 2: held 1604 copies []{{$}}
// CHECK-NEXT: point 2 step 4: held 1604 copies []{{$}}
// CHECK-NEXT: point 3 end: held 1092 copies []{{$}}
// CHECK: remark: memory matches the parts
module @negative_argument {
  func.func public @main(%a: tensor<8x16xf32>, %u: tensor<1x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
    %b = stablehlo.optimization_barrier %u : tensor<1x16xf32>
    %y = stablehlo.dynamic_update_slice %a, %b, %i, %i : (tensor<8x16xf32>, tensor<1x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    %z = stablehlo.exponential %y : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}

// -----

// Two updates of x land in one kernel, which reads x through two operands.
// The body's check sees the readers of one operand only, so neither update
// writes in place, though one could:
//  - negate: 644 + x + z = 1668;
//  - barriers: 1668;
//  - updates: x + y + y2 + z = 2692;
//  - add: y + y2 + z = 2180, x having no reader left;
//  - end: arguments + z = 1156.
// CHECK-LABEL: remark: memory: capacity none
// CHECK-NEXT: point 0 step 0: held 1668 copies []{{$}}
// CHECK-NEXT: point 1 step 1: held 1668 copies []{{$}}
// CHECK-NEXT: point 2 step 2: held 1668 copies []{{$}}
// CHECK-NEXT: point 3 step 5: held 2692 copies []{{$}}
// CHECK-NEXT: point 4 step 8: held 2180 copies []{{$}}
// CHECK-NEXT: point 5 end: held 1156 copies []{{$}}
// CHECK: remark: memory matches the parts
module @negative_two_operands {
  func.func public @main(%a: tensor<8x16xf32>, %u: tensor<1x16xf32>, %v: tensor<1x16xf32>, %i: tensor<i32>) -> tensor<8x16xf32> {
    %x = stablehlo.negate %a : tensor<8x16xf32>
    %b = stablehlo.optimization_barrier %u : tensor<1x16xf32>
    %y = stablehlo.dynamic_update_slice %x, %b, %i, %i : (tensor<8x16xf32>, tensor<1x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    %c = stablehlo.optimization_barrier %v : tensor<1x16xf32>
    %y2 = stablehlo.dynamic_update_slice %x, %c, %i, %i : (tensor<8x16xf32>, tensor<1x16xf32>, tensor<i32>, tensor<i32>) -> tensor<8x16xf32>
    %z = stablehlo.add %y, %y2 : tensor<8x16xf32>
    return %z : tensor<8x16xf32>
  }
}
