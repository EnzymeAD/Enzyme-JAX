// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=while_dus" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=while_dus;concat_to_onedim_dus" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s --check-prefix=CONCAT

// The body writes row 1 and rows 2 to 15 of the tensor the loop carries, in
// two updates. That is one update of rows 1 to 15 by their concatenation, and
// the loop carries those rows.
func.func @adjacent(%a: tensor<16x4xf32>, %p: tensor<1x4xf32>, %q: tensor<14x4xf32>, %n: tensor<i64>) -> tensor<16x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %w:2 = stablehlo.while(%i = %c0, %x = %a) : tensor<i64>, tensor<16x4xf32>
  cond {
    %cmp = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  } do {
    %u1 = stablehlo.add %p, %p : tensor<1x4xf32>
    %u2 = stablehlo.add %q, %q : tensor<14x4xf32>
    %d1 = stablehlo.dynamic_update_slice %x, %u1, %c1, %c0 : (tensor<16x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c2, %c0 : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2 : tensor<i64>, tensor<16x4xf32>
  }
  return %w#1 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @adjacent
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK: %[[INIT:.+]] = stablehlo.dynamic_slice %arg0, %[[C1]], %[[C0]], sizes = [15, 4] : (tensor<16x4xf32>, tensor<i64>, tensor<i64>) -> tensor<15x4xf32>
// CHECK-NEXT: %[[W:.+]]:2 = stablehlo.while(%iterArg = %[[C0]], %iterArg_{{.+}} = %[[INIT]]) : tensor<i64>, tensor<15x4xf32>
// CHECK: %[[U1:.+]] = stablehlo.add %arg1, %arg1 : tensor<1x4xf32>
// CHECK-NEXT: %[[U2:.+]] = stablehlo.add %arg2, %arg2 : tensor<14x4xf32>
// CHECK-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[U1]], %[[U2]], dim = 0 : (tensor<1x4xf32>, tensor<14x4xf32>) -> tensor<15x4xf32>
// CHECK: stablehlo.return %{{.+}}, %[[CAT]] : tensor<i64>, tensor<15x4xf32>
// CHECK: %[[R:.+]] = stablehlo.dynamic_update_slice %arg0, %[[W]]#1, %[[C1]], %[[C0]] : (tensor<16x4xf32>, tensor<15x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: return %[[R]]

// -----

// The same with rows 2 to 15 written first.
func.func @written_from_the_end(%a: tensor<16x4xf32>, %p: tensor<1x4xf32>, %q: tensor<14x4xf32>, %n: tensor<i64>) -> tensor<16x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %w:2 = stablehlo.while(%i = %c0, %x = %a) : tensor<i64>, tensor<16x4xf32>
  cond {
    %cmp = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  } do {
    %u1 = stablehlo.add %p, %p : tensor<1x4xf32>
    %u2 = stablehlo.add %q, %q : tensor<14x4xf32>
    %d1 = stablehlo.dynamic_update_slice %x, %u2, %c2, %c0 : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %d2 = stablehlo.dynamic_update_slice %d1, %u1, %c1, %c0 : (tensor<16x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2 : tensor<i64>, tensor<16x4xf32>
  }
  return %w#1 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @written_from_the_end
// CHECK: %[[W:.+]]:2 = stablehlo.while(%iterArg = %{{.+}}, %iterArg_{{.+}} = %{{.+}}) : tensor<i64>, tensor<15x4xf32>
// CHECK: %[[U1:.+]] = stablehlo.add %arg1, %arg1 : tensor<1x4xf32>
// CHECK-NEXT: %[[U2:.+]] = stablehlo.add %arg2, %arg2 : tensor<14x4xf32>
// CHECK-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[U1]], %[[U2]], dim = 0 : (tensor<1x4xf32>, tensor<14x4xf32>) -> tensor<15x4xf32>
// CHECK: stablehlo.return %{{.+}}, %[[CAT]] : tensor<i64>, tensor<15x4xf32>

// -----

// Three updates of rows 1 and 2 that are adjacent along the columns, 2 to 13,
// written in no particular order. The first of them reads the tensor the loop
// carries.
func.func @three_along_columns(%a: tensor<4x16xf32>, %pb: tensor<2x5xf32>, %pc: tensor<2x4xf32>, %n: tensor<i64>) -> tensor<4x16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %c5 = stablehlo.constant dense<5> : tensor<i64>
  %c10 = stablehlo.constant dense<10> : tensor<i64>
  %w:2 = stablehlo.while(%i = %c0, %x = %a) : tensor<i64>, tensor<4x16xf32>
  cond {
    %cmp = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  } do {
    %s = stablehlo.slice %x [1:3, 2:5] : (tensor<4x16xf32>) -> tensor<2x3xf32>
    %ua = stablehlo.add %s, %s : tensor<2x3xf32>
    %d1 = stablehlo.dynamic_update_slice %x, %pb, %c1, %c5 : (tensor<4x16xf32>, tensor<2x5xf32>, tensor<i64>, tensor<i64>) -> tensor<4x16xf32>
    %d2 = stablehlo.dynamic_update_slice %d1, %pc, %c1, %c10 : (tensor<4x16xf32>, tensor<2x4xf32>, tensor<i64>, tensor<i64>) -> tensor<4x16xf32>
    %d3 = stablehlo.dynamic_update_slice %d2, %ua, %c1, %c2 : (tensor<4x16xf32>, tensor<2x3xf32>, tensor<i64>, tensor<i64>) -> tensor<4x16xf32>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d3 : tensor<i64>, tensor<4x16xf32>
  }
  return %w#1 : tensor<4x16xf32>
}

// CHECK-LABEL: func.func @three_along_columns
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-DAG: %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: %[[INIT:.+]] = stablehlo.dynamic_slice %arg0, %[[C1]], %[[C2]], sizes = [2, 12] : (tensor<4x16xf32>, tensor<i64>, tensor<i64>) -> tensor<2x12xf32>
// CHECK-NEXT: %[[W:.+]]:2 = stablehlo.while(%iterArg = %{{.+}}, %[[X:[^ ]+]] = %[[INIT]]) : tensor<i64>, tensor<2x12xf32>
// CHECK: %[[FULL:.+]] = stablehlo.dynamic_update_slice %arg0, %[[X]], %[[C1]], %[[C2]] : (tensor<4x16xf32>, tensor<2x12xf32>, tensor<i64>, tensor<i64>) -> tensor<4x16xf32>
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[FULL]] [1:3, 2:5]
// CHECK-NEXT: %[[UA:.+]] = stablehlo.add %[[S]], %[[S]] : tensor<2x3xf32>
// CHECK-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[UA]], %arg1, %arg2, dim = 1 : (tensor<2x3xf32>, tensor<2x5xf32>, tensor<2x4xf32>) -> tensor<2x12xf32>
// CHECK: stablehlo.return %{{.+}}, %[[CAT]] : tensor<i64>, tensor<2x12xf32>
// CHECK: %[[R:.+]] = stablehlo.dynamic_update_slice %arg0, %[[W]]#1, %[[C1]], %[[C2]] : (tensor<4x16xf32>, tensor<2x12xf32>, tensor<i64>, tensor<i64>) -> tensor<4x16xf32>
// CHECK-NEXT: return %[[R]]

// -----

// The updates are of a tensor defined outside the loop, which is itself an
// update, and the loop does not read what it carries. That update stays where
// it is, and the result is its tensor with rows 1 to 15 written if the loop
// runs, and the initial tensor otherwise.
func.func @of_update_outside_the_loop(%a: tensor<16x4xf32>, %b: tensor<16x4xf32>, %p: tensor<1x4xf32>, %q: tensor<14x4xf32>, %n: tensor<i64>) -> tensor<16x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %b0 = stablehlo.dynamic_update_slice %b, %p, %c0, %c0 : (tensor<16x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
  %w:2 = stablehlo.while(%i = %c0, %x = %a) : tensor<i64>, tensor<16x4xf32>
  cond {
    %cmp = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  } do {
    %d1 = stablehlo.dynamic_update_slice %b0, %p, %c1, %c0 : (tensor<16x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %d2 = stablehlo.dynamic_update_slice %d1, %q, %c2, %c0 : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2 : tensor<i64>, tensor<16x4xf32>
  }
  return %w#1 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @of_update_outside_the_loop
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK: %[[B0:.+]] = stablehlo.dynamic_update_slice %arg1, %arg2, %[[C0]], %[[C0]] : (tensor<16x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: %[[INIT:.+]] = stablehlo.dynamic_slice %arg0, %[[C1]], %[[C0]], sizes = [15, 4] : (tensor<16x4xf32>, tensor<i64>, tensor<i64>) -> tensor<15x4xf32>
// CHECK-NEXT: %[[W:.+]]:2 = stablehlo.while(%iterArg = %[[C0]], %iterArg_{{.+}} = %[[INIT]]) : tensor<i64>, tensor<15x4xf32>
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %arg2, %arg3, dim = 0 : (tensor<1x4xf32>, tensor<14x4xf32>) -> tensor<15x4xf32>
// CHECK: stablehlo.return %{{.+}}, %[[CAT]] : tensor<i64>, tensor<15x4xf32>
// CHECK: %[[RUNS:.+]] = stablehlo.compare LT, %[[C0]], %arg4
// CHECK-NEXT: %[[BASE:.+]] = stablehlo.select %[[RUNS]], %[[B0]], %arg0
// CHECK-NEXT: %[[R:.+]] = stablehlo.dynamic_update_slice %[[BASE]], %[[W]]#1, %[[C1]], %[[C0]] : (tensor<16x4xf32>, tensor<15x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: return %[[R]]

// -----

// Row 2 is not written: the two updates are not one.
func.func @gap(%a: tensor<16x4xf32>, %p: tensor<1x4xf32>, %q: tensor<13x4xf32>, %n: tensor<i64>) -> tensor<16x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %w:2 = stablehlo.while(%i = %c0, %x = %a) : tensor<i64>, tensor<16x4xf32>
  cond {
    %cmp = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  } do {
    %d1 = stablehlo.dynamic_update_slice %x, %p, %c1, %c0 : (tensor<16x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %d2 = stablehlo.dynamic_update_slice %d1, %q, %c3, %c0 : (tensor<16x4xf32>, tensor<13x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2 : tensor<i64>, tensor<16x4xf32>
  }
  return %w#1 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @gap
// CHECK: %[[W:.+]]:2 = stablehlo.while(%iterArg = %{{.+}}, %iterArg_{{.+}} = %arg0) : tensor<i64>, tensor<16x4xf32>
// CHECK: return %[[W]]#1

// -----

// Row 2 is written twice.
func.func @overlap(%a: tensor<16x4xf32>, %p: tensor<2x4xf32>, %q: tensor<14x4xf32>, %n: tensor<i64>) -> tensor<16x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %w:2 = stablehlo.while(%i = %c0, %x = %a) : tensor<i64>, tensor<16x4xf32>
  cond {
    %cmp = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  } do {
    %d1 = stablehlo.dynamic_update_slice %x, %p, %c1, %c0 : (tensor<16x4xf32>, tensor<2x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %d2 = stablehlo.dynamic_update_slice %d1, %q, %c2, %c0 : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2 : tensor<i64>, tensor<16x4xf32>
  }
  return %w#1 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @overlap
// CHECK: %[[W:.+]]:2 = stablehlo.while(%iterArg = %{{.+}}, %iterArg_{{.+}} = %arg0) : tensor<i64>, tensor<16x4xf32>
// CHECK: return %[[W]]#1

// -----

// The same rows are written twice: there is no dimension along which the
// updates are adjacent.
func.func @same_window(%a: tensor<16x4xf32>, %p: tensor<14x4xf32>, %q: tensor<14x4xf32>, %n: tensor<i64>) -> tensor<16x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %w:2 = stablehlo.while(%i = %c0, %x = %a) : tensor<i64>, tensor<16x4xf32>
  cond {
    %cmp = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  } do {
    %d1 = stablehlo.dynamic_update_slice %x, %p, %c2, %c0 : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %d2 = stablehlo.dynamic_update_slice %d1, %q, %c2, %c0 : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2 : tensor<i64>, tensor<16x4xf32>
  }
  return %w#1 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @same_window
// CHECK: %[[W:.+]]:2 = stablehlo.while(%iterArg = %{{.+}}, %iterArg_{{.+}} = %arg0) : tensor<i64>, tensor<16x4xf32>
// CHECK: return %[[W]]#1

// -----

// The rows are adjacent, but the second update only writes three of the four
// columns.
func.func @other_columns(%a: tensor<16x4xf32>, %p: tensor<1x4xf32>, %q: tensor<14x3xf32>, %n: tensor<i64>) -> tensor<16x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %w:2 = stablehlo.while(%i = %c0, %x = %a) : tensor<i64>, tensor<16x4xf32>
  cond {
    %cmp = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  } do {
    %d1 = stablehlo.dynamic_update_slice %x, %p, %c1, %c0 : (tensor<16x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %d2 = stablehlo.dynamic_update_slice %d1, %q, %c2, %c0 : (tensor<16x4xf32>, tensor<14x3xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2 : tensor<i64>, tensor<16x4xf32>
  }
  return %w#1 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @other_columns
// CHECK: %[[W:.+]]:2 = stablehlo.while(%iterArg = %{{.+}}, %iterArg_{{.+}} = %arg0) : tensor<i64>, tensor<16x4xf32>
// CHECK: return %[[W]]#1

// -----

// The row the first update starts at is not a constant.
func.func @start_not_constant(%a: tensor<16x4xf32>, %p: tensor<1x4xf32>, %q: tensor<14x4xf32>, %row: tensor<i64>, %n: tensor<i64>) -> tensor<16x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %w:2 = stablehlo.while(%i = %c0, %x = %a) : tensor<i64>, tensor<16x4xf32>
  cond {
    %cmp = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  } do {
    %d1 = stablehlo.dynamic_update_slice %x, %p, %row, %c0 : (tensor<16x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %d2 = stablehlo.dynamic_update_slice %d1, %q, %c2, %c0 : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2 : tensor<i64>, tensor<16x4xf32>
  }
  return %w#1 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @start_not_constant
// CHECK: %[[W:.+]]:2 = stablehlo.while(%iterArg = %{{.+}}, %iterArg_{{.+}} = %arg0) : tensor<i64>, tensor<16x4xf32>
// CHECK: return %[[W]]#1

// -----

// Fourteen rows from row 3 on would end past the tensor. Such a start index is
// clamped, to row 2 here, which is the row the first update writes.
func.func @start_past_the_end(%a: tensor<16x4xf32>, %p: tensor<1x4xf32>, %q: tensor<14x4xf32>, %n: tensor<i64>) -> tensor<16x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c2 = stablehlo.constant dense<2> : tensor<i64>
  %c3 = stablehlo.constant dense<3> : tensor<i64>
  %w:2 = stablehlo.while(%i = %c0, %x = %a) : tensor<i64>, tensor<16x4xf32>
  cond {
    %cmp = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  } do {
    %d1 = stablehlo.dynamic_update_slice %x, %p, %c2, %c0 : (tensor<16x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %d2 = stablehlo.dynamic_update_slice %d1, %q, %c3, %c0 : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %d2 : tensor<i64>, tensor<16x4xf32>
  }
  return %w#1 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @start_past_the_end
// CHECK: %[[W:.+]]:2 = stablehlo.while(%iterArg = %{{.+}}, %iterArg_{{.+}} = %arg0) : tensor<i64>, tensor<16x4xf32>
// CHECK: return %[[W]]#1

// -----

// A concatenate that keeps the first row of the tensor the loop carries.
// Whether `while_dus` sees it, or the updates `concat_to_onedim_dus` makes of
// it, the loop carries the fifteen rows that are written.
func.func @concat_of_slices(%a: tensor<16x4xf32>, %p: tensor<15x4xf32>, %q: tensor<14x4xf32>, %n: tensor<i64>) -> tensor<16x4xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %w:2 = stablehlo.while(%i = %c0, %x = %a) : tensor<i64>, tensor<16x4xf32>
  cond {
    %cmp = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %cmp : tensor<i1>
  } do {
    %b = stablehlo.add %p, %p : tensor<15x4xf32>
    %body = stablehlo.add %q, %q : tensor<14x4xf32>
    %sx = stablehlo.slice %x [0:1, 0:4] : (tensor<16x4xf32>) -> tensor<1x4xf32>
    %sb = stablehlo.slice %b [0:1, 0:4] : (tensor<15x4xf32>) -> tensor<1x4xf32>
    %r = stablehlo.concatenate %sx, %sb, %body, dim = 0 : (tensor<1x4xf32>, tensor<1x4xf32>, tensor<14x4xf32>) -> tensor<16x4xf32>
    %next = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %next, %r : tensor<i64>, tensor<16x4xf32>
  }
  return %w#1 : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @concat_of_slices
// CHECK: stablehlo.while(%iterArg = %{{.+}}, %iterArg_{{.+}} = %{{.+}}) : tensor<i64>, tensor<15x4xf32>

// CONCAT-LABEL: func.func @concat_of_slices
// CONCAT: stablehlo.while(%iterArg = %{{.+}}, %iterArg_{{.+}} = %{{.+}}) : tensor<i64>, tensor<15x4xf32>
// CONCAT: %[[B:.+]] = stablehlo.add %arg1, %arg1 : tensor<15x4xf32>
// CONCAT-NEXT: %[[BODY:.+]] = stablehlo.add %arg2, %arg2 : tensor<14x4xf32>
// CONCAT-NEXT: %[[U:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[BODY]], %{{.+}}, %{{.+}} : (tensor<15x4xf32>, tensor<14x4xf32>, tensor<i64>, tensor<i64>) -> tensor<15x4xf32>
// CONCAT: stablehlo.return %{{.+}}, %[[U]] : tensor<i64>, tensor<15x4xf32>
