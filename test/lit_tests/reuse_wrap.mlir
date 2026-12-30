// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=slice_extend;reuse_wrap" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s

// Boundary extend-of-slice and narrow wrap-of-slice reuse the full extend and
// full wrap of the same field instead of emitting redundant narrow wraps.
func.func @reuse_wrap_through_extend(%x: tensor<4x16x32xf32>) -> (tensor<4x18x34xf32>, tensor<4x5x34xf32>, tensor<4x4x34xf32>, tensor<4x4x34xf32>) {
  %full_ext = "enzymexla.extend"(%x) <{dimension = 1 : i64, lhs = 1 : i64, rhs = 1 : i64}> : (tensor<4x16x32xf32>) -> tensor<4x18x32xf32>
  %full_wrap = "enzymexla.wrap"(%full_ext) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> : (tensor<4x18x32xf32>) -> tensor<4x18x34xf32>

  %sl_lo = stablehlo.slice %x [0:4, 0:4, 0:32] : (tensor<4x16x32xf32>) -> tensor<4x4x32xf32>
  %ext_lo = "enzymexla.extend"(%sl_lo) <{dimension = 1 : i64, lhs = 1 : i64, rhs = 0 : i64}> : (tensor<4x4x32xf32>) -> tensor<4x5x32xf32>
  %w_lo = "enzymexla.wrap"(%ext_lo) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> : (tensor<4x5x32xf32>) -> tensor<4x5x34xf32>

  %sl_hi = stablehlo.slice %x [0:4, 13:16, 0:32] : (tensor<4x16x32xf32>) -> tensor<4x3x32xf32>
  %ext_hi = "enzymexla.extend"(%sl_hi) <{dimension = 1 : i64, lhs = 0 : i64, rhs = 1 : i64}> : (tensor<4x3x32xf32>) -> tensor<4x4x32xf32>
  %w_hi = "enzymexla.wrap"(%ext_hi) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> : (tensor<4x4x32xf32>) -> tensor<4x4x34xf32>

  %w_inner = "enzymexla.wrap"(%sl_lo) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> : (tensor<4x4x32xf32>) -> tensor<4x4x34xf32>

  return %full_wrap, %w_lo, %w_hi, %w_inner : tensor<4x18x34xf32>, tensor<4x5x34xf32>, tensor<4x4x34xf32>, tensor<4x4x34xf32>
}

// CHECK-LABEL: func.func @reuse_wrap_through_extend
// CHECK-SAME: (%[[X:.+]]: tensor<4x16x32xf32>)
// CHECK: %[[EXT:.+]] = "enzymexla.extend"(%[[X]]) <{dimension = 1 : i64, lhs = 1 : i64, rhs = 1 : i64}>
// CHECK: %[[W:.+]] = "enzymexla.wrap"(%[[EXT]]) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}>
// CHECK-NOT: enzymexla.extend
// CHECK-NOT: enzymexla.wrap
// CHECK-DAG: %[[S_LO:.+]] = stablehlo.slice %[[W]] [0:4, 0:5, 0:34]
// CHECK-DAG: %[[S_HI:.+]] = stablehlo.slice %[[W]] [0:4, 14:18, 0:34]
// CHECK-DAG: %[[S_IN:.+]] = stablehlo.slice %[[W]] [0:4, 1:5, 0:34]
// CHECK: return %[[W]], %[[S_LO]], %[[S_HI]], %[[S_IN]]

// -----

// A narrow wrap whose operand slice is contained in a wider wrapped slice
// reuses the wider wrap directly without hoisting to the un-sliced root.
func.func @reuse_wrap_from_containing_slice(%x: tensor<68x20x32xf32>) -> (tensor<64x18x34xf32>, tensor<64x5x34xf32>) {
  %narrow_sl = stablehlo.slice %x [2:66, 14:19, 0:32] : (tensor<68x20x32xf32>) -> tensor<64x5x32xf32>
  %narrow_w = "enzymexla.wrap"(%narrow_sl) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> : (tensor<64x5x32xf32>) -> tensor<64x5x34xf32>
  %wide_sl = stablehlo.slice %x [2:66, 1:19, 0:32] : (tensor<68x20x32xf32>) -> tensor<64x18x32xf32>
  %wide_w = "enzymexla.wrap"(%wide_sl) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> : (tensor<64x18x32xf32>) -> tensor<64x18x34xf32>
  return %wide_w, %narrow_w : tensor<64x18x34xf32>, tensor<64x5x34xf32>
}

// CHECK-LABEL: func.func @reuse_wrap_from_containing_slice
// CHECK-SAME: (%[[X:.+]]: tensor<68x20x32xf32>)
// CHECK: %[[WIDE_SL:.+]] = stablehlo.slice %[[X]] [2:66, 1:19, 0:32]
// CHECK: %[[WIDE_W:.+]] = "enzymexla.wrap"(%[[WIDE_SL]]) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}>
// CHECK-NOT: enzymexla.wrap
// CHECK: %[[NARROW:.+]] = stablehlo.slice %[[WIDE_W]] [0:64, 13:18, 0:34]
// CHECK: return %[[WIDE_W]], %[[NARROW]]

// -----

// Mismatched extend amounts (lhs=1 vs lhs=2) are not equivalent because
// extend(T, lhs) prepends T[0:lhs], so T[1] != T[0].
func.func @mismatched_extend_lhs_not_reused(%x: tensor<4x16x32xf32>) -> (tensor<4x18x32xf32>, tensor<4x5x32xf32>) {
  %full = "enzymexla.extend"(%x) <{dimension = 1 : i64, lhs = 2 : i64, rhs = 0 : i64}> : (tensor<4x16x32xf32>) -> tensor<4x18x32xf32>
  %sl = stablehlo.slice %x [0:4, 0:4, 0:32] : (tensor<4x16x32xf32>) -> tensor<4x4x32xf32>
  %sub = "enzymexla.extend"(%sl) <{dimension = 1 : i64, lhs = 1 : i64, rhs = 0 : i64}> : (tensor<4x4x32xf32>) -> tensor<4x5x32xf32>
  return %full, %sub : tensor<4x18x32xf32>, tensor<4x5x32xf32>
}

// CHECK-LABEL: func.func @mismatched_extend_lhs_not_reused
// CHECK: "enzymexla.extend"(%{{.+}}) <{dimension = 1 : i64, lhs = 2 : i64, rhs = 0 : i64}>
// CHECK: "enzymexla.extend"(%{{.+}}) <{dimension = 1 : i64, lhs = 1 : i64, rhs = 0 : i64}>

// -----

// Two disjoint narrow wraps without an existing full wrap are left untouched
// rather than hoisting a larger wrap onto the root.
func.func @no_hoist_without_containing_wrap(%x: tensor<4x16x32xf32>) -> (tensor<4x2x34xf32>, tensor<4x2x34xf32>) {
  %s0 = stablehlo.slice %x [0:4, 0:2, 0:32] : (tensor<4x16x32xf32>) -> tensor<4x2x32xf32>
  %s1 = stablehlo.slice %x [0:4, 14:16, 0:32] : (tensor<4x16x32xf32>) -> tensor<4x2x32xf32>
  %w0 = "enzymexla.wrap"(%s0) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> : (tensor<4x2x32xf32>) -> tensor<4x2x34xf32>
  %w1 = "enzymexla.wrap"(%s1) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> : (tensor<4x2x32xf32>) -> tensor<4x2x34xf32>
  return %w0, %w1 : tensor<4x2x34xf32>, tensor<4x2x34xf32>
}

// CHECK-LABEL: func.func @no_hoist_without_containing_wrap
// CHECK: "enzymexla.wrap"(%{{.+}}) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> : (tensor<4x2x32xf32>) -> tensor<4x2x34xf32>
// CHECK: "enzymexla.wrap"(%{{.+}}) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> : (tensor<4x2x32xf32>) -> tensor<4x2x34xf32>

// -----

// Preserves sdy.sharding when reusing a sharded wrap.
sdy.mesh @mesh = <["y"=2, "x"=2]>
func.func @reuse_wrap_preserves_sharding(%x: tensor<4x16x32xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}, {"x"}]>}) -> (tensor<4x16x34xf32>, tensor<4x4x34xf32>) {
  %w_full = "enzymexla.wrap"(%x) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x16x32xf32>) -> tensor<4x16x34xf32>
  %sl = stablehlo.slice %x [0:4, 0:4, 0:32] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x16x32xf32>) -> tensor<4x4x32xf32>
  %w_sub = "enzymexla.wrap"(%sl) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>} : (tensor<4x4x32xf32>) -> tensor<4x4x34xf32>
  return %w_full, %w_sub : tensor<4x16x34xf32>, tensor<4x4x34xf32>
}

// CHECK-LABEL: func.func @reuse_wrap_preserves_sharding
// CHECK-SAME: (%[[X:.+]]: tensor<4x16x32xf32>
// CHECK: %[[W:.+]] = "enzymexla.wrap"(%[[X]]) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
// CHECK-NOT: enzymexla.wrap
// CHECK: %[[S:.+]] = stablehlo.slice %[[W]] [0:4, 0:4, 0:34] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"y"}, {"x"}]>]>}
// CHECK: return %[[W]], %[[S]]

// -----

// A wrap with smaller (lhs, rhs) reuses a wider existing wrap on the same root.
func.func @reuse_wider_wrap_halo(%x: tensor<4x16x32xf32>) -> (tensor<4x16x36xf32>, tensor<4x4x33xf32>) {
  %w_full = "enzymexla.wrap"(%x) <{dimension = 2 : i64, lhs = 2 : i64, rhs = 2 : i64}> : (tensor<4x16x32xf32>) -> tensor<4x16x36xf32>
  %sl = stablehlo.slice %x [0:4, 0:4, 0:32] : (tensor<4x16x32xf32>) -> tensor<4x4x32xf32>
  %w_sub = "enzymexla.wrap"(%sl) <{dimension = 2 : i64, lhs = 1 : i64, rhs = 0 : i64}> : (tensor<4x4x32xf32>) -> tensor<4x4x33xf32>
  return %w_full, %w_sub : tensor<4x16x36xf32>, tensor<4x4x33xf32>
}

// CHECK-LABEL: func.func @reuse_wider_wrap_halo
// CHECK-SAME: (%[[X:.+]]: tensor<4x16x32xf32>)
// CHECK: %[[W:.+]] = "enzymexla.wrap"(%[[X]]) <{dimension = 2 : i64, lhs = 2 : i64, rhs = 2 : i64}>
// CHECK-NOT: enzymexla.wrap
// CHECK: %[[S:.+]] = stablehlo.slice %[[W]] [0:4, 0:4, 1:34]
// CHECK: return %[[W]], %[[S]]
