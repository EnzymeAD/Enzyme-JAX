// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=concat_to_onedim_dus" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=while_dus" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s --check-prefix=WHILE

// After the kept first row of `%a`, the operands keep the first row of `%b`, a
// tensor of their own extent. That row and `%body` are written to `%a` rather
// than `%body` to `%b` and the result to `%a`.
func.func @kept_start_of_inner(%a: tensor<16x4xf32>, %b: tensor<15x4xf32>, %body: tensor<14x4xf32>) -> tensor<16x4xf32> {
  %sa = stablehlo.slice %a [0:1, 0:4] : (tensor<16x4xf32>) -> tensor<1x4xf32>
  %sb = stablehlo.slice %b [0:1, 0:4] : (tensor<15x4xf32>) -> tensor<1x4xf32>
  %r = stablehlo.concatenate %sa, %sb, %body, dim = 0 : (tensor<1x4xf32>, tensor<1x4xf32>, tensor<14x4xf32>) -> tensor<16x4xf32>
  return %r : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @kept_start_of_inner
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-DAG: %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK: %[[SB:.+]] = stablehlo.slice %arg1 [0:1, 0:4]
// CHECK-NEXT: %[[D0:.+]] = stablehlo.dynamic_update_slice %arg0, %[[SB]], %[[C1]], %[[C0]] : (tensor<16x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: %[[D1:.+]] = stablehlo.dynamic_update_slice %[[D0]], %arg2, %[[C2]], %[[C0]] : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: return %[[D1]]

// -----

// The same for operands that keep the last row of `%b`, between the kept first
// and last rows of `%a`.
func.func @kept_end_of_inner(%a: tensor<16x4xf32>, %b: tensor<14x4xf32>, %body: tensor<13x4xf32>) -> tensor<16x4xf32> {
  %la = stablehlo.slice %a [0:1, 0:4] : (tensor<16x4xf32>) -> tensor<1x4xf32>
  %sb = stablehlo.slice %b [13:14, 0:4] : (tensor<14x4xf32>) -> tensor<1x4xf32>
  %ra = stablehlo.slice %a [15:16, 0:4] : (tensor<16x4xf32>) -> tensor<1x4xf32>
  %r = stablehlo.concatenate %la, %body, %sb, %ra, dim = 0 : (tensor<1x4xf32>, tensor<13x4xf32>, tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<16x4xf32>
  return %r : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @kept_end_of_inner
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-DAG: %[[C14:.+]] = stablehlo.constant dense<14> : tensor<i64>
// CHECK: %[[SB:.+]] = stablehlo.slice %arg1 [13:14, 0:4]
// CHECK-NEXT: %[[D0:.+]] = stablehlo.dynamic_update_slice %arg0, %arg2, %[[C1]], %[[C0]] : (tensor<16x4xf32>, tensor<13x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: %[[D1:.+]] = stablehlo.dynamic_update_slice %[[D0]], %[[SB]], %[[C14]], %[[C0]] : (tensor<16x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: return %[[D1]]

// -----

// What is left after the kept row of `%b` keeps the first row of `%c`, a
// tensor of that extent: each kept row is an update of `%a` of its own.
func.func @kept_start_twice(%a: tensor<16x4xf32>, %b: tensor<15x4xf32>, %c: tensor<14x4xf32>, %body: tensor<13x4xf32>) -> tensor<16x4xf32> {
  %sa = stablehlo.slice %a [0:1, 0:4] : (tensor<16x4xf32>) -> tensor<1x4xf32>
  %sb = stablehlo.slice %b [0:1, 0:4] : (tensor<15x4xf32>) -> tensor<1x4xf32>
  %sc = stablehlo.slice %c [0:1, 0:4] : (tensor<14x4xf32>) -> tensor<1x4xf32>
  %r = stablehlo.concatenate %sa, %sb, %sc, %body, dim = 0 : (tensor<1x4xf32>, tensor<1x4xf32>, tensor<1x4xf32>, tensor<13x4xf32>) -> tensor<16x4xf32>
  return %r : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @kept_start_twice
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i64>
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i64>
// CHECK-DAG: %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i64>
// CHECK-DAG: %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i64>
// CHECK: %[[SB:.+]] = stablehlo.slice %arg1 [0:1, 0:4]
// CHECK-NEXT: %[[SC:.+]] = stablehlo.slice %arg2 [0:1, 0:4]
// CHECK-NEXT: %[[D0:.+]] = stablehlo.dynamic_update_slice %arg0, %[[SB]], %[[C1]], %[[C0]]
// CHECK-NEXT: %[[D1:.+]] = stablehlo.dynamic_update_slice %[[D0]], %[[SC]], %[[C2]], %[[C0]]
// CHECK-NEXT: %[[D2:.+]] = stablehlo.dynamic_update_slice %[[D1]], %arg3, %[[C3]], %[[C0]] : (tensor<16x4xf32>, tensor<13x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: return %[[D2]]

// -----

// The operands keep both ends of `%b`: they are still written to `%b`, and
// `%b` to `%a`.
func.func @kept_both_ends_of_inner(%a: tensor<16x4xf32>, %b: tensor<14x4xf32>, %body: tensor<12x4xf32>) -> tensor<16x4xf32> {
  %la = stablehlo.slice %a [0:1, 0:4] : (tensor<16x4xf32>) -> tensor<1x4xf32>
  %lb = stablehlo.slice %b [0:1, 0:4] : (tensor<14x4xf32>) -> tensor<1x4xf32>
  %rb = stablehlo.slice %b [13:14, 0:4] : (tensor<14x4xf32>) -> tensor<1x4xf32>
  %ra = stablehlo.slice %a [15:16, 0:4] : (tensor<16x4xf32>) -> tensor<1x4xf32>
  %r = stablehlo.concatenate %la, %lb, %body, %rb, %ra, dim = 0 : (tensor<1x4xf32>, tensor<1x4xf32>, tensor<12x4xf32>, tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<16x4xf32>
  return %r : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @kept_both_ends_of_inner
// CHECK: %[[INNER:.+]] = stablehlo.dynamic_update_slice %arg1, %arg2, %{{.+}}, %{{.+}} : (tensor<14x4xf32>, tensor<12x4xf32>, tensor<i64>, tensor<i64>) -> tensor<14x4xf32>
// CHECK-NEXT: %[[OUTER:.+]] = stablehlo.dynamic_update_slice %arg0, %[[INNER]], %{{.+}}, %{{.+}} : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: return %[[OUTER]]

// -----

// Only the end of `%a` is kept: `%b` is written to `%a` at its start, where
// its rows are those of `%a`, and the operands are still written to `%b`.
func.func @kept_end_of_outer_only(%a: tensor<16x4xf32>, %b: tensor<14x4xf32>, %body: tensor<13x4xf32>) -> tensor<16x4xf32> {
  %sb = stablehlo.slice %b [13:14, 0:4] : (tensor<14x4xf32>) -> tensor<1x4xf32>
  %sa = stablehlo.slice %a [14:16, 0:4] : (tensor<16x4xf32>) -> tensor<2x4xf32>
  %r = stablehlo.concatenate %body, %sb, %sa, dim = 0 : (tensor<13x4xf32>, tensor<1x4xf32>, tensor<2x4xf32>) -> tensor<16x4xf32>
  return %r : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @kept_end_of_outer_only
// CHECK: %[[INNER:.+]] = stablehlo.dynamic_update_slice %arg1, %arg2, %{{.+}}, %{{.+}} : (tensor<14x4xf32>, tensor<13x4xf32>, tensor<i64>, tensor<i64>) -> tensor<14x4xf32>
// CHECK-NEXT: %[[OUTER:.+]] = stablehlo.dynamic_update_slice %arg0, %[[INNER]], %{{.+}}, %{{.+}} : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: return %[[OUTER]]

// -----

// None of the operands in between is a kept slice of a tensor of their
// extent: they stay one update.
func.func @no_kept_slice_in_between(%a: tensor<16x4xf32>, %r1: tensor<1x4xf32>, %r2: tensor<1x4xf32>, %body: tensor<13x4xf32>) -> tensor<16x4xf32> {
  %sa = stablehlo.slice %a [0:1, 0:4] : (tensor<16x4xf32>) -> tensor<1x4xf32>
  %r = stablehlo.concatenate %sa, %r1, %r2, %body, dim = 0 : (tensor<1x4xf32>, tensor<1x4xf32>, tensor<1x4xf32>, tensor<13x4xf32>) -> tensor<16x4xf32>
  return %r : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @no_kept_slice_in_between
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %arg1, %arg2, %arg3, dim = 0 : (tensor<1x4xf32>, tensor<1x4xf32>, tensor<13x4xf32>) -> tensor<15x4xf32>
// CHECK-NEXT: %[[DUS:.+]] = stablehlo.dynamic_update_slice %arg0, %[[CAT]], %{{.+}}, %{{.+}} : (tensor<16x4xf32>, tensor<15x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: return %[[DUS]]

// -----

// A slice of `%b` that is not of the extent of the operands in between is an
// operand like any other.
func.func @slice_of_other_extent(%a: tensor<16x4xf32>, %b: tensor<16x4xf32>, %body: tensor<14x4xf32>) -> tensor<16x4xf32> {
  %sa = stablehlo.slice %a [0:1, 0:4] : (tensor<16x4xf32>) -> tensor<1x4xf32>
  %sb = stablehlo.slice %b [0:1, 0:4] : (tensor<16x4xf32>) -> tensor<1x4xf32>
  %r = stablehlo.concatenate %sa, %sb, %body, dim = 0 : (tensor<1x4xf32>, tensor<1x4xf32>, tensor<14x4xf32>) -> tensor<16x4xf32>
  return %r : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @slice_of_other_extent
// CHECK: %[[SB:.+]] = stablehlo.slice %arg1 [0:1, 0:4]
// CHECK-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[SB]], %arg2, dim = 0 : (tensor<1x4xf32>, tensor<14x4xf32>) -> tensor<15x4xf32>
// CHECK-NEXT: %[[DUS:.+]] = stablehlo.dynamic_update_slice %arg0, %[[CAT]], %{{.+}}, %{{.+}} : (tensor<16x4xf32>, tensor<15x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: return %[[DUS]]

// -----

// Each update carries the sharding of the concatenate.
sdy.mesh @mesh = <["x"=2]>
func.func @sharded(%a: tensor<16x4xf32>, %b: tensor<15x4xf32>, %body: tensor<14x4xf32>) -> tensor<16x4xf32> {
  %sa = stablehlo.slice %a [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x4xf32>) -> tensor<1x4xf32>
  %sb = stablehlo.slice %b [0:1, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<15x4xf32>) -> tensor<1x4xf32>
  %r = stablehlo.concatenate %sa, %sb, %body, dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<1x4xf32>, tensor<1x4xf32>, tensor<14x4xf32>) -> tensor<16x4xf32>
  return %r : tensor<16x4xf32>
}

// CHECK-LABEL: func.func @sharded
// CHECK: %[[D0:.+]] = stablehlo.dynamic_update_slice %arg0, %{{.+}}, %{{.+}}, %{{.+}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x4xf32>, tensor<1x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: %[[D1:.+]] = stablehlo.dynamic_update_slice %[[D0]], %arg2, %{{.+}}, %{{.+}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {}]>]>} : (tensor<16x4xf32>, tensor<14x4xf32>, tensor<i64>, tensor<i64>) -> tensor<16x4xf32>
// CHECK-NEXT: return %[[D1]]

// -----

// `while_dus` takes the update of the tensor a loop carries out of the loop. It
// gets a single update from the same rewrite, so the loop carries the fifteen
// rows that it writes.
func.func @while_result(%a: tensor<16x4xf32>, %p: tensor<15x4xf32>, %q: tensor<14x4xf32>, %n: tensor<i64>) -> tensor<16x4xf32> {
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

// WHILE-LABEL: func.func @while_result
// WHILE: stablehlo.while(%iterArg = %{{.+}}, %iterArg_{{.+}} = %{{.+}}) : tensor<i64>, tensor<15x4xf32>
// WHILE: %[[SB:.+]] = stablehlo.slice %{{.+}} [0:1, 0:4] : (tensor<15x4xf32>) -> tensor<1x4xf32>
// WHILE: %[[CAT:.+]] = stablehlo.concatenate %[[SB]], %{{.+}}, dim = 0 : (tensor<1x4xf32>, tensor<14x4xf32>) -> tensor<15x4xf32>
// WHILE: stablehlo.return %{{.+}}, %[[CAT]] : tensor<i64>, tensor<15x4xf32>
