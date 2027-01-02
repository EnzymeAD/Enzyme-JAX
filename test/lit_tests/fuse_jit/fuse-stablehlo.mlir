// RUN: enzymexlamlir-opt %s --fuse-jit="fuse_stablehlo=true" --split-input-file | FileCheck %s

// The call updates %x in place and only reads %y.
llvm.func @update(%x: !llvm.ptr, %y: !llvm.ptr) {
  %a = llvm.load %x : !llvm.ptr -> f32
  %b = llvm.load %y : !llvm.ptr -> f32
  %c = llvm.fadd %a, %b : f32
  llvm.store %c, %x : f32, !llvm.ptr
  llvm.return
}

// CHECK-LABEL: llvm.func @loop__update(
// CHECK-SAME:    %[[X:.+]]: !llvm.ptr, %[[Y:.+]]: !llvm.ptr) {
// CHECK-DAG:     %[[C0:.+]] = arith.constant 0 : index
// CHECK-DAG:     %[[C1:.+]] = arith.constant 1 : index
// CHECK-DAG:     %[[C8:.+]] = arith.constant 8 : index
// CHECK:         scf.for %{{.+}} = %[[C0]] to %[[C8]] step %[[C1]] {
// CHECK-NEXT:      %[[A:.+]] = llvm.load %[[X]]
// CHECK-NEXT:      %[[B:.+]] = llvm.load %[[Y]]
// CHECK-NEXT:      %[[C:.+]] = llvm.fadd %[[A]], %[[B]]
// CHECK-NEXT:      llvm.store %[[C]], %[[X]]
// CHECK-NEXT:    } {enzyme.disable_mincut}
// CHECK-NEXT:    llvm.return

// CHECK-LABEL: func.func @whole(
// CHECK-SAME:    %[[X:.+]]: tensor<4xf32>, %[[Y:.+]]: tensor<4xf32>)
// CHECK-DAG:     %[[C8:.+]] = stablehlo.constant dense<8> : tensor<i64>
// CHECK-DAG:     %[[R:.+]] = enzymexla.jit_call @loop__update (%[[X]], %[[Y]])
// CHECK:         return %[[C8]], %[[R]], %[[Y]]
func.func @whole(%x: tensor<4xf32>, %y: tensor<4xf32>) -> (tensor<i64>, tensor<4xf32>, tensor<4xf32>) {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:3 = stablehlo.while(%i = %c0, %a = %x, %b = %y) : tensor<i64>, tensor<4xf32>, tensor<4xf32> attributes {enzyme.disable_mincut}
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %u = enzymexla.jit_call @update (%a, %b) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>], xla_side_effect_free}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      stablehlo.return %next, %u, %b : tensor<i64>, tensor<4xf32>, tensor<4xf32>
    }
    return %r#0, %r#1, %r#2 : tensor<i64>, tensor<4xf32>, tensor<4xf32>
}

// -----

// The call reads the integer %i.
llvm.func @add_index(%x: !llvm.ptr, %i: !llvm.ptr) {
  %one = llvm.mlir.constant(1 : i32) : i32
  %tmp = llvm.alloca %one x i64 : (i32) -> !llvm.ptr
  %a = llvm.load %i : !llvm.ptr -> i64
  llvm.store %a, %tmp : i64, !llvm.ptr
  %b = llvm.load %tmp : !llvm.ptr -> i64
  llvm.store %b, %x : i64, !llvm.ptr
  llvm.return
}

// CHECK-LABEL: llvm.func @loop__add_index(
// CHECK-SAME:    %[[X:.+]]: !llvm.ptr) {
// CHECK:         %[[TMP:.+]] = llvm.alloca
// CHECK:         scf.for %[[IV:.+]] =
// CHECK-NEXT:      %[[NEXT:.+]] = arith.addi %[[IV]], %{{.+}} : index
// CHECK-NEXT:      %[[I:.+]] = arith.index_cast %[[NEXT]] : index to i64
// CHECK-NEXT:      llvm.store %[[I]], %[[TMP]]
// CHECK-NEXT:      %[[B:.+]] = llvm.load %[[TMP]]
// CHECK-NEXT:      llvm.store %[[B]], %[[X]]

// CHECK-LABEL: func.func @index(
// CHECK:         enzymexla.jit_call @loop__add_index (%{{[a-z0-9]+}}) <
func.func @index(%x: tensor<i64>) -> tensor<i64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %a = %x) : tensor<i64>, tensor<i64>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %u = enzymexla.jit_call @add_index (%a, %next) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<i64>, tensor<i64>) -> tensor<i64>
      stablehlo.return %next, %u : tensor<i64>, tensor<i64>
    }
    return %r#1 : tensor<i64>
}

// -----

llvm.func @update(%x: !llvm.ptr, %y: !llvm.ptr) {
  %a = llvm.load %x : !llvm.ptr -> f32
  %b = llvm.load %y : !llvm.ptr -> f32
  %c = llvm.fadd %a, %b : f32
  llvm.store %c, %x : f32, !llvm.ptr
  llvm.return
}

// The slices of %x and %y are read, and the one of %x written, in place.
// CHECK-LABEL: llvm.func @loop__update(
// CHECK-SAME:    %[[X:.+]]: !llvm.ptr, %[[Y:.+]]: !llvm.ptr) {
// CHECK:         %[[C4:.+]] = arith.constant 4 : index
// CHECK:         scf.for %[[IV:.+]] =
// CHECK:           %[[XINDEX:.+]] = arith.muli %[[IV]], %[[C4]] : index
// CHECK:           %[[XOFFSET:.+]] = arith.index_cast %[[XINDEX]]
// CHECK:           %[[XI:.+]] = llvm.getelementptr %[[X]][%[[XOFFSET]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// CHECK:           %[[YINDEX:.+]] = arith.muli %[[IV]], %[[C4]] : index
// CHECK:           %[[YOFFSET:.+]] = arith.index_cast %[[YINDEX]]
// CHECK:           %[[YI:.+]] = llvm.getelementptr %[[Y]][%[[YOFFSET]]] : (!llvm.ptr, i64) -> !llvm.ptr, f32
// CHECK:           llvm.load %[[XI]]
// CHECK:           llvm.load %[[YI]]
// CHECK:           llvm.store %{{.+}}, %[[XI]]

// CHECK-LABEL: func.func @slices(
// CHECK-SAME:    %[[X:.+]]: tensor<8x4xf32>, %[[Y:.+]]: tensor<8x4xf32>)
// CHECK-NOT:     stablehlo.while
// CHECK:         %[[R:.+]] = enzymexla.jit_call @loop__update (%[[X]], %[[Y]])
// CHECK-SAME{LITERAL}: operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>]
// CHECK:         return %[[R]]
func.func @slices(%x: tensor<8x4xf32>, %y: tensor<8x4xf32>) -> tensor<8x4xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %a = %x) : tensor<i64>, tensor<8x4xf32>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %s0 = stablehlo.dynamic_slice %a, %i, %c0, sizes = [1, 4] : (tensor<8x4xf32>, tensor<i64>, tensor<i64>) -> tensor<1x4xf32>
      %s = stablehlo.reshape %s0 : (tensor<1x4xf32>) -> tensor<4xf32>
      %t0 = stablehlo.dynamic_slice %y, %i, %c0, sizes = [1, 4] : (tensor<8x4xf32>, tensor<i64>, tensor<i64>) -> tensor<1x4xf32>
      %t = stablehlo.reshape %t0 : (tensor<1x4xf32>) -> tensor<4xf32>
      %u = enzymexla.jit_call @update (%s, %t) <{operand_layouts = [dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      %w0 = stablehlo.reshape %u : (tensor<4xf32>) -> tensor<1x4xf32>
      %w = stablehlo.dynamic_update_slice %a, %w0, %i, %c0 : (tensor<8x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<8x4xf32>
      stablehlo.return %next, %w : tensor<i64>, tensor<8x4xf32>
    }
    return %r#1 : tensor<8x4xf32>
}

// The start of the slice is clamped in the last iteration.
// CHECK-LABEL: func.func @out_of_bounds(
// CHECK:         stablehlo.while
// CHECK:         enzymexla.jit_call @update (
func.func @out_of_bounds(%x: tensor<4xf32>, %y: tensor<8x4xf32>) -> tensor<4xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %a = %x) : tensor<i64>, tensor<4xf32>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %t0 = stablehlo.dynamic_slice %y, %next, %c0, sizes = [1, 4] : (tensor<8x4xf32>, tensor<i64>, tensor<i64>) -> tensor<1x4xf32>
      %t = stablehlo.reshape %t0 : (tensor<1x4xf32>) -> tensor<4xf32>
      %u = enzymexla.jit_call @update (%a, %t) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      stablehlo.return %next, %u : tensor<i64>, tensor<4xf32>
    }
    return %r#1 : tensor<4xf32>
}

// The elements of a column are not contiguous.
// CHECK-LABEL: func.func @not_contiguous(
// CHECK:         stablehlo.while
// CHECK:         enzymexla.jit_call @update (
func.func @not_contiguous(%x: tensor<4xf32>, %y: tensor<4x8xf32>) -> tensor<4xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %a = %x) : tensor<i64>, tensor<4xf32>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %t0 = stablehlo.dynamic_slice %y, %c0, %i, sizes = [4, 1] : (tensor<4x8xf32>, tensor<i64>, tensor<i64>) -> tensor<4x1xf32>
      %t = stablehlo.reshape %t0 : (tensor<4x1xf32>) -> tensor<4xf32>
      %u = enzymexla.jit_call @update (%a, %t) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      stablehlo.return %next, %u : tensor<i64>, tensor<4xf32>
    }
    return %r#1 : tensor<4xf32>
}

// The call updates another slice than the one it is given.
// CHECK-LABEL: func.func @other_slice(
// CHECK:         stablehlo.while
// CHECK:         enzymexla.jit_call @update (
func.func @other_slice(%x: tensor<8x4xf32>, %y: tensor<4xf32>) -> tensor<8x4xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %c7 = stablehlo.constant dense<7> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %a = %x) : tensor<i64>, tensor<8x4xf32>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %j = stablehlo.subtract %c7, %i : tensor<i64>
      %s0 = stablehlo.dynamic_slice %a, %i, %c0, sizes = [1, 4] : (tensor<8x4xf32>, tensor<i64>, tensor<i64>) -> tensor<1x4xf32>
      %s = stablehlo.reshape %s0 : (tensor<1x4xf32>) -> tensor<4xf32>
      %u = enzymexla.jit_call @update (%s, %y) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      %w0 = stablehlo.reshape %u : (tensor<4xf32>) -> tensor<1x4xf32>
      %w = stablehlo.dynamic_update_slice %a, %w0, %j, %c0 : (tensor<8x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<8x4xf32>
      stablehlo.return %next, %w : tensor<i64>, tensor<8x4xf32>
    }
    return %r#1 : tensor<8x4xf32>
}

// Each iteration starts from %x again.
// CHECK-LABEL: func.func @reset(
// CHECK:         stablehlo.while
// CHECK:         enzymexla.jit_call @update (
func.func @reset(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %a = %x) : tensor<i64>, tensor<4xf32>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %u = enzymexla.jit_call @update (%x, %a) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      stablehlo.return %next, %u : tensor<i64>, tensor<4xf32>
    }
    return %r#1 : tensor<4xf32>
}

// The carried values are exchanged.
// CHECK-LABEL: func.func @swapped(
// CHECK:         stablehlo.while
// CHECK:         enzymexla.jit_call @update (
func.func @swapped(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:3 = stablehlo.while(%i = %c0, %a = %x, %b = %y) : tensor<i64>, tensor<4xf32>, tensor<4xf32>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %u = enzymexla.jit_call @update (%a, %b) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      stablehlo.return %next, %b, %u : tensor<i64>, tensor<4xf32>, tensor<4xf32>
    }
    return %r#1 : tensor<4xf32>
}

// The number of iterations is not constant.
// CHECK-LABEL: func.func @dynamic_limit(
// CHECK:         stablehlo.while
// CHECK:         enzymexla.jit_call @update (
func.func @dynamic_limit(%x: tensor<4xf32>, %y: tensor<4xf32>, %n: tensor<i64>) -> tensor<4xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %a = %x) : tensor<i64>, tensor<4xf32>
    cond {
      %p = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %u = enzymexla.jit_call @update (%a, %y) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      stablehlo.return %next, %u : tensor<i64>, tensor<4xf32>
    }
    return %r#1 : tensor<4xf32>
}

// The loop is checkpointed when differentiated.
// CHECK-LABEL: func.func @checkpointed(
// CHECK:         stablehlo.while
// CHECK:         enzymexla.jit_call @update (
func.func @checkpointed(%x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %a = %x) : tensor<i64>, tensor<4xf32> attributes {enzyme.enable_checkpointing = true}
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %u = enzymexla.jit_call @update (%a, %y) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      stablehlo.return %next, %u : tensor<i64>, tensor<4xf32>
    }
    return %r#1 : tensor<4xf32>
}

// The result of the call is also used by another op.
// CHECK-LABEL: func.func @used_outside(
// CHECK:         stablehlo.while
// CHECK:         enzymexla.jit_call @update (
func.func @used_outside(%x: tensor<4xf32>, %y: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:3 = stablehlo.while(%i = %c0, %a = %x, %b = %y) : tensor<i64>, tensor<4xf32>, tensor<4xf32>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %u = enzymexla.jit_call @update (%a, %y) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      %n = stablehlo.negate %u : tensor<4xf32>
      stablehlo.return %next, %u, %n : tensor<i64>, tensor<4xf32>, tensor<4xf32>
    }
    return %r#1, %r#2 : tensor<4xf32>, tensor<4xf32>
}

// -----

llvm.func @read_first(%x: !llvm.ptr, %y: !llvm.ptr) {
  %a = llvm.load %y : !llvm.ptr -> f32
  llvm.store %a, %x : f32, !llvm.ptr
  llvm.return
}

llvm.func @write_first(%x: !llvm.ptr, %y: !llvm.ptr) {
  %p = llvm.getelementptr %x[1] : (!llvm.ptr) -> !llvm.ptr, f32
  %zero = llvm.mlir.constant(0.0 : f32) : f32
  llvm.store %zero, %p : f32, !llvm.ptr
  %a = llvm.load %y : !llvm.ptr -> f32
  llvm.store %a, %x : f32, !llvm.ptr
  llvm.return
}

// The value is read before it is updated, so one buffer holds both.
// CHECK-LABEL: func.func @read_first_loop(
// CHECK-SAME:    %[[X:.+]]: tensor<4xf32>)
// CHECK:         enzymexla.jit_call @loop__read_first (%[[X]]) <
func.func @read_first_loop(%x: tensor<4xf32>) -> tensor<4xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %a = %x) : tensor<i64>, tensor<4xf32>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %u = enzymexla.jit_call @read_first (%a, %a) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      stablehlo.return %next, %u : tensor<i64>, tensor<4xf32>
    }
    return %r#1 : tensor<4xf32>
}

// %y holds the value from before the update.
// CHECK-LABEL: func.func @write_first_loop(
// CHECK:         stablehlo.while
// CHECK:         enzymexla.jit_call @write_first (
func.func @write_first_loop(%x: tensor<4xf32>) -> tensor<4xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %a = %x) : tensor<i64>, tensor<4xf32>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %u = enzymexla.jit_call @write_first (%a, %a) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      stablehlo.return %next, %u : tensor<i64>, tensor<4xf32>
    }
    return %r#1 : tensor<4xf32>
}

// -----

llvm.func @update_device(%x: !llvm.ptr<1>, %y: !llvm.ptr<1>) {
  %a = llvm.load %x : !llvm.ptr<1> -> f32
  %b = llvm.load %y : !llvm.ptr<1> -> f32
  %c = llvm.fadd %a, %b : f32
  llvm.store %c, %x : f32, !llvm.ptr<1>
  llvm.return
}

// CHECK-LABEL: llvm.func @loop__update_device(
// CHECK-SAME:    %[[X:.+]]: !llvm.ptr<1>, %[[Y:.+]]: !llvm.ptr<1>) {
// CHECK:         scf.for
// CHECK:           %[[ROW:.+]] = llvm.getelementptr %[[X]][%{{.+}}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, f32
// CHECK:           llvm.load %[[ROW]]
// CHECK:           llvm.load %[[Y]]
// CHECK:           llvm.store %{{.+}}, %[[ROW]]

// No iteration reads a row that an earlier one wrote, so the rows of %x are the
// ones of the carried value. The rows are contiguous in a row-major buffer only.
// CHECK-LABEL: func.func @slice_of_init(
// CHECK-SAME:    %[[X:.+]]: tensor<8x4xf32>, %[[Y:.+]]: tensor<4xf32>)
// CHECK-NOT:     stablehlo.while
// CHECK:         enzymexla.jit_call @loop__update_device (%[[X]], %[[Y]])
// CHECK-SAME:      operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<0> : tensor<1xindex>]
func.func @slice_of_init(%x: tensor<8x4xf32>, %y: tensor<4xf32>) -> tensor<8x4xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %a = %x) : tensor<i64>, tensor<8x4xf32>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %s0 = stablehlo.dynamic_slice %x, %i, %c0, sizes = [1, 4] : (tensor<8x4xf32>, tensor<i64>, tensor<i64>) -> tensor<1x4xf32>
      %s = stablehlo.reshape %s0 : (tensor<1x4xf32>) -> tensor<4xf32>
      %u = enzymexla.jit_call @update_device (%s, %y) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      %w0 = stablehlo.reshape %u : (tensor<4xf32>) -> tensor<1x4xf32>
      %w = stablehlo.dynamic_update_slice %a, %w0, %i, %c0 : (tensor<8x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<8x4xf32>
      stablehlo.return %next, %w : tensor<i64>, tensor<8x4xf32>
    }
    return %r#1 : tensor<8x4xf32>
}

// Each iteration overwrites elements the next one reads from %x.
// CHECK-LABEL: func.func @overlapping_slices_of_init(
// CHECK:         stablehlo.while
// CHECK:         enzymexla.jit_call @update_device
func.func @overlapping_slices_of_init(%x: tensor<11xf32>, %y: tensor<4xf32>) -> tensor<11xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %a = %x) : tensor<i64>, tensor<11xf32>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %s = stablehlo.dynamic_slice %x, %i, sizes = [4] : (tensor<11xf32>, tensor<i64>) -> tensor<4xf32>
      %u = enzymexla.jit_call @update_device (%s, %y) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      %w = stablehlo.dynamic_update_slice %a, %u, %i : (tensor<11xf32>, tensor<4xf32>, tensor<i64>) -> tensor<11xf32>
      stablehlo.return %next, %w : tensor<i64>, tensor<11xf32>
    }
    return %r#1 : tensor<11xf32>
}

// -----

llvm.func @update_two(%x: !llvm.ptr, %y: !llvm.ptr) {
  %a = llvm.load %x : !llvm.ptr -> f32
  %b = llvm.load %y : !llvm.ptr -> f32
  %c = llvm.fadd %a, %b : f32
  %d = llvm.fmul %a, %b : f32
  llvm.store %c, %x : f32, !llvm.ptr
  llvm.store %d, %y : f32, !llvm.ptr
  llvm.return
}

// Each carried value needs its own buffer even if they start from the same one.
// CHECK-LABEL: llvm.func @loop__update_two(
// CHECK-SAME:    %[[X:.+]]: !llvm.ptr, %[[Y:.+]]: !llvm.ptr) {
// CHECK:           llvm.load %[[X]]
// CHECK:           llvm.load %[[Y]]
// CHECK:           llvm.store %{{.+}}, %[[X]]
// CHECK:           llvm.store %{{.+}}, %[[Y]]

// CHECK-LABEL: func.func @same_init(
// CHECK:         %[[INIT:.+]] = stablehlo.constant dense<5.000000e-01>
// CHECK:         %[[R:.+]]:2 = enzymexla.jit_call @loop__update_two (%[[INIT]], %[[INIT]])
// CHECK-SAME:      output_tuple_indices = [0], operand_index = 0,
// CHECK-SAME:      output_tuple_indices = [1], operand_index = 1,
// CHECK:         return %[[R]]#0, %[[R]]#1
func.func @same_init() -> (tensor<4xf32>, tensor<4xf32>) {
    %init = stablehlo.constant dense<0.5> : tensor<4xf32>
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:3 = stablehlo.while(%i = %c0, %a = %init, %b = %init) : tensor<i64>, tensor<4xf32>, tensor<4xf32>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %u:2 = enzymexla.jit_call @update_two (%a, %b) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 0, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 1, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
      stablehlo.return %next, %u#0, %u#1 : tensor<i64>, tensor<4xf32>, tensor<4xf32>
    }
    return %r#1, %r#2 : tensor<4xf32>, tensor<4xf32>
}

// -----

llvm.func @update(%x: !llvm.ptr, %y: !llvm.ptr) {
  %a = llvm.load %x : !llvm.ptr -> f32
  %b = llvm.load %y : !llvm.ptr -> f32
  %c = llvm.fadd %a, %b : f32
  llvm.store %c, %x : f32, !llvm.ptr
  llvm.return
}

// The call reads the initial value at each iteration, not the updated one.
// CHECK-LABEL: llvm.func @loop__update(
// CHECK-SAME:    %[[X:.+]]: !llvm.ptr, %[[Y:.+]]: !llvm.ptr) {
// CHECK:           llvm.load %[[X]]
// CHECK:           llvm.load %[[Y]]
// CHECK:           llvm.store %{{.+}}, %[[X]]

// CHECK-LABEL: func.func @reads_init(
// CHECK-SAME:    %[[INIT:.+]]: tensor<4xf32>)
// CHECK:         enzymexla.jit_call @loop__update (%[[INIT]], %[[INIT]])
// CHECK-SAME:      output_tuple_indices = [], operand_index = 0,
func.func @reads_init(%init: tensor<4xf32>) -> tensor<4xf32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r:2 = stablehlo.while(%i = %c0, %a = %init) : tensor<i64>, tensor<4xf32>
    cond {
      %p = stablehlo.compare LT, %i, %c8 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %p : tensor<i1>
    } do {
      %next = stablehlo.add %i, %c1 : tensor<i64>
      %u = enzymexla.jit_call @update (%a, %init) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
      stablehlo.return %next, %u : tensor<i64>, tensor<4xf32>
    }
    return %r#1 : tensor<4xf32>
}
