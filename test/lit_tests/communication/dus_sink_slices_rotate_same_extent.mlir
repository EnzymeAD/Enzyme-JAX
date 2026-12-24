// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// A multi-level narrow DUS stencil where each level is sliced at two shifted
// offsets: each DUS widens once and the second shifted read reuses the widened
// DUS via rotate instead of cloning shifted DUS copies.
sdy.mesh @mesh = <["x"=2]>
func.func @reuse_widened_dus_via_rotate(
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %c: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %u0 = stablehlo.slice %a [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %u0n = stablehlo.negate %u0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %b0 = stablehlo.slice %b [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %d0 = stablehlo.dynamic_update_slice %b0, %u0n, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<13xf32>, tensor<i32>) -> tensor<14xf32>
  %s0l = stablehlo.slice %d0 [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %s0r = stablehlo.slice %d0 [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %u1 = stablehlo.add %s0l, %s0r {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %b1 = stablehlo.slice %c [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<14xf32>
  %d1 = stablehlo.dynamic_update_slice %b1, %u1, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>, tensor<13xf32>, tensor<i32>) -> tensor<14xf32>
  %s1l = stablehlo.slice %d1 [0:13] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %s1r = stablehlo.slice %d1 [1:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xf32>) -> tensor<13xf32>
  %u2 = stablehlo.multiply %s1l, %s1r {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<13xf32>
  %d2 = stablehlo.dynamic_update_slice %c, %u2, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
  return %d2 : tensor<16xf32>
}

// CHECK-LABEL: func.func @reuse_widened_dus_via_rotate
// CHECK: %[[D0:.+]] = stablehlo.dynamic_update_slice %arg1, %{{.+}}, %{{.+}} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK: %[[R0:.+]] = "enzymexla.rotate"(%[[D0]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: %[[ADD:.+]] = stablehlo.add %[[D0]], %[[R0]]
// CHECK: %[[D1:.+]] = stablehlo.dynamic_update_slice %arg2, %{{.+}}, %{{.+}} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK: %[[R1:.+]] = "enzymexla.rotate"(%[[D1]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: %[[MUL:.+]] = stablehlo.multiply %[[D1]], %[[R1]]
// CHECK: %[[D2:.+]] = stablehlo.dynamic_update_slice %arg2, %{{.+}}, %{{.+}} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: return %[[D2]]

// -----

// The DUS is read at two offsets again, and the second read moved no data:
// each device already holds its rows of `%sr`. The rotation that serves it
// still pays: the first read and the slice of `%b`, which each moved a row,
// no longer move any.
sdy.mesh @mesh = <["x"=2]>
func.func @rotate_for_read_that_moved_no_data(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %u0 = stablehlo.slice %a [2:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<13xf32>
  %b0 = stablehlo.slice %b [1:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %d0 = stablehlo.dynamic_update_slice %b0, %u0, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<15xf32>, tensor<13xf32>, tensor<i32>) -> tensor<15xf32>
  %sl = stablehlo.slice %d0 [0:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<15xf32>) -> tensor<14xf32>
  %sr = stablehlo.slice %d0 [1:15] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<15xf32>) -> tensor<14xf32>
  %sum = stablehlo.add %sl, %sr {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xf32>
  %d1 = stablehlo.dynamic_update_slice %dst, %sum, %c1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<14xf32>, tensor<i32>) -> tensor<16xf32>
  return %d1 : tensor<16xf32>
}

// CHECK-LABEL: func.func @rotate_for_read_that_moved_no_data
// CHECK: %[[U0:.+]] = stablehlo.slice %arg1 [2:15]
// CHECK-NEXT: %[[D0:.+]] = stablehlo.dynamic_update_slice %arg2, %[[U0]], %{{.+}} : (tensor<16xf32>, tensor<13xf32>, tensor<i32>) -> tensor<16xf32>
// CHECK-NEXT: %[[R:.+]] = "enzymexla.rotate"(%[[D0]]) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK-NEXT: %[[SUM:.+]] = stablehlo.add %[[D0]], %[[R]]
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[SUM]] [1:15]
// CHECK-NEXT: %[[D1:.+]] = stablehlo.dynamic_update_slice %arg0, %[[S]]
// CHECK-NEXT: return %[[D1]]

// -----

// A pure constant expression (here a mask built from `iota` and a constant) is
// excluded via `isConstantExpression` and recomputed on each window instead of
// rotating across devices.
sdy.mesh @mesh = <["x"=2]>
func.func @constant_mask_two_windows(
    %dst: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
    %b: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %c5 = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<5> : tensor<14xi32>
  %iota = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<14xi32>
  %mask = stablehlo.compare LT, %iota, %c5 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xi32>, tensor<14xi32>) -> tensor<14xi1>
  %m0 = stablehlo.slice %mask [0:12] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xi1>) -> tensor<12xi1>
  %m1 = stablehlo.slice %mask [2:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<14xi1>) -> tensor<12xi1>
  %sa = stablehlo.slice %a [2:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<12xf32>
  %sb = stablehlo.slice %b [2:14] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<12xf32>
  %t = stablehlo.select %m0, %sa, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<12xi1>, tensor<12xf32>, tensor<12xf32>) -> tensor<12xf32>
  %u = stablehlo.select %m1, %t, %sb {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<12xi1>, tensor<12xf32>, tensor<12xf32>) -> tensor<12xf32>
  %d = stablehlo.dynamic_update_slice %dst, %u, %c2 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<12xf32>, tensor<i32>) -> tensor<16xf32>
  return %d : tensor<16xf32>
}

// CHECK-LABEL: func.func @constant_mask_two_windows
// CHECK-NOT: enzymexla.rotate
// CHECK: stablehlo.compare LT
// CHECK: stablehlo.compare LT
// CHECK: stablehlo.slice %{{.+}} [2:14]
// CHECK: stablehlo.dynamic_update_slice %arg0
