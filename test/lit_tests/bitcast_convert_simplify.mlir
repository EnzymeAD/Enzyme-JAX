// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=bitcast_convert_simplify;bitcast_convert_const_prop" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=bitcast_convert_simplify;bitcast_convert_const_prop(4)" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefix=REUSE
// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | FileCheck %s --check-prefix=HLOOPT

module {
  sdy.mesh @mesh = <["x"=2]>

  // Identity bitcast folds to its operand (static and dynamic, including complex).
  func.func @identity_static(%x: tensor<4xi64>) -> tensor<4xi64> {
    %0 = stablehlo.bitcast_convert %x : (tensor<4xi64>) -> tensor<4xi64>
    return %0 : tensor<4xi64>
  }
  // CHECK-LABEL: func.func @identity_static(
  // CHECK-SAME: %[[X:.+]]: tensor<4xi64>)
  // CHECK-NEXT: return %[[X]] : tensor<4xi64>
  // HLOOPT-LABEL: func.func @identity_static(
  // HLOOPT-SAME: %[[X:.+]]: tensor<4xi64>)
  // HLOOPT-NEXT: return %[[X]] : tensor<4xi64>

  func.func @identity_dynamic(%x: tensor<?xcomplex<f32>>) -> tensor<?xcomplex<f32>> {
    %0 = stablehlo.bitcast_convert %x : (tensor<?xcomplex<f32>>) -> tensor<?xcomplex<f32>>
    return %0 : tensor<?xcomplex<f32>>
  }
  // CHECK-LABEL: func.func @identity_dynamic(
  // CHECK-SAME: %[[X:.+]]: tensor<?xcomplex<f32>>)
  // CHECK-NEXT: return %[[X]] : tensor<?xcomplex<f32>>

  // Identity bitcast with incompatible sharding is preserved.
  func.func @identity_sharding_kept(%x: tensor<8xi64>) -> tensor<8xi64> {
    %0 = stablehlo.bitcast_convert %x {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xi64>) -> tensor<8xi64>
    return %0 : tensor<8xi64>
  }
  // CHECK-LABEL: func.func @identity_sharding_kept(
  // CHECK-SAME: %[[X:.+]]: tensor<8xi64>)
  // CHECK-NEXT: %[[R:.+]] = stablehlo.bitcast_convert %[[X]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
  // CHECK-NEXT: return %[[R]]

  // Chained same-width bitcasts collapse: i64 -> ui64 -> f64 => i64 -> f64.
  func.func @chain_same_width(%x: tensor<4xi64>) -> tensor<4xf64> {
    %u = stablehlo.bitcast_convert %x : (tensor<4xi64>) -> tensor<4xui64>
    %f = stablehlo.bitcast_convert %u {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4xui64>) -> tensor<4xf64>
    return %f : tensor<4xf64>
  }
  // CHECK-LABEL: func.func @chain_same_width(
  // CHECK-SAME: %[[X:.+]]: tensor<4xi64>)
  // CHECK-NEXT: %[[F:.+]] = stablehlo.bitcast_convert %[[X]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<4xi64>) -> tensor<4xf64>
  // CHECK-NEXT: return %[[F]]

  // Chained same-width then narrowing collapses: i64 -> ui64 -> 2xi32 => i64 -> 2xi32.
  func.func @chain_same_then_narrow(%x: tensor<4xi64>) -> tensor<4x2xi32> {
    %u = stablehlo.bitcast_convert %x : (tensor<4xi64>) -> tensor<4xui64>
    %n = stablehlo.bitcast_convert %u : (tensor<4xui64>) -> tensor<4x2xi32>
    return %n : tensor<4x2xi32>
  }
  // CHECK-LABEL: func.func @chain_same_then_narrow(
  // CHECK-SAME: %[[X:.+]]: tensor<4xi64>)
  // CHECK-NEXT: %[[N:.+]] = stablehlo.bitcast_convert %[[X]] : (tensor<4xi64>) -> tensor<4x2xi32>
  // CHECK-NEXT: return %[[N]]

  // Chained widening then same-width collapses: 2xi32 -> ui64 -> f64 => 2xi32 -> f64.
  func.func @chain_widen_then_same(%x: tensor<4x2xi32>) -> tensor<4xf64> {
    %u = stablehlo.bitcast_convert %x : (tensor<4x2xi32>) -> tensor<4xui64>
    %f = stablehlo.bitcast_convert %u : (tensor<4xui64>) -> tensor<4xf64>
    return %f : tensor<4xf64>
  }
  // CHECK-LABEL: func.func @chain_widen_then_same(
  // CHECK-SAME: %[[X:.+]]: tensor<4x2xi32>)
  // CHECK-NEXT: %[[F:.+]] = stablehlo.bitcast_convert %[[X]] : (tensor<4x2xi32>) -> tensor<4xf64>
  // CHECK-NEXT: return %[[F]]

  // Chained widen-then-narrow (2xi32 -> i64 -> 4xi16) cannot be a single bitcast.
  func.func @chain_widen_then_narrow_kept(%x: tensor<4x2xi32>) -> tensor<4x4xi16> {
    %w = stablehlo.bitcast_convert %x : (tensor<4x2xi32>) -> tensor<4xi64>
    %n = stablehlo.bitcast_convert %w : (tensor<4xi64>) -> tensor<4x4xi16>
    return %n : tensor<4x4xi16>
  }
  // CHECK-LABEL: func.func @chain_widen_then_narrow_kept(
  // CHECK-SAME: %[[X:.+]]: tensor<4x2xi32>)
  // CHECK-NEXT: %[[W:.+]] = stablehlo.bitcast_convert %[[X]] : (tensor<4x2xi32>) -> tensor<4xi64>
  // CHECK-NEXT: %[[N:.+]] = stablehlo.bitcast_convert %[[W]] : (tensor<4xi64>) -> tensor<4x4xi16>
  // CHECK-NEXT: return %[[N]]

  // Chained bitcast with inner sharding incompatible with src is preserved.
  func.func @chain_inner_sharding_kept(%x: tensor<8xi64>) -> tensor<8xf64> {
    %u = stablehlo.bitcast_convert %x {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xi64>) -> tensor<8xui64>
    %f = stablehlo.bitcast_convert %u : (tensor<8xui64>) -> tensor<8xf64>
    return %f : tensor<8xf64>
  }
  // CHECK-LABEL: func.func @chain_inner_sharding_kept(
  // CHECK-SAME: %[[X:.+]]: tensor<8xi64>)
  // CHECK-NEXT: %[[U:.+]] = stablehlo.bitcast_convert %[[X]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xi64>) -> tensor<8xui64>
  // CHECK-NEXT: %[[F:.+]] = stablehlo.bitcast_convert %[[U]] : (tensor<8xui64>) -> tensor<8xf64>
  // CHECK-NEXT: return %[[F]]

  // Same-width integer iota bitcast folds directly to target-type iota.
  func.func @iota_int_bitcast() -> tensor<8xui64> {
    %i = stablehlo.iota dim = 0 : tensor<8xi64>
    %u = stablehlo.bitcast_convert %i {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xi64>) -> tensor<8xui64>
    return %u : tensor<8xui64>
  }
  // CHECK-LABEL: func.func @iota_int_bitcast()
  // CHECK-NEXT: %[[I:.+]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<8xui64>
  // CHECK-NEXT: return %[[I]]

  // Float iota bitcast to int does not fold to integer iota.
  func.func @iota_float_bitcast_kept() -> tensor<4xi64> {
    %i = stablehlo.iota dim = 0 : tensor<4xf64>
    %b = stablehlo.bitcast_convert %i : (tensor<4xf64>) -> tensor<4xi64>
    return %b : tensor<4xi64>
  }
  // CHECK-LABEL: func.func @iota_float_bitcast_kept()
  // CHECK-NEXT: %[[I:.+]] = stablehlo.iota dim = 0 : tensor<4xf64>
  // CHECK-NEXT: %[[B:.+]] = stablehlo.bitcast_convert %[[I]] : (tensor<4xf64>) -> tensor<4xi64>
  // CHECK-NEXT: return %[[B]]

  // Sharded iota with unsharded bitcast is not folded.
  func.func @iota_sharding_kept() -> tensor<8xui64> {
    %i = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<8xi64>
    %u = stablehlo.bitcast_convert %i : (tensor<8xi64>) -> tensor<8xui64>
    return %u : tensor<8xui64>
  }
  // CHECK-LABEL: func.func @iota_sharding_kept()
  // CHECK-NEXT: %[[I:.+]] = stablehlo.iota dim = 0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<8xi64>
  // CHECK-NEXT: %[[U:.+]] = stablehlo.bitcast_convert %[[I]] : (tensor<8xi64>) -> tensor<8xui64>
  // CHECK-NEXT: return %[[U]]

  // Const-prop: signed -> unsigned splat and dense, float <-> int, sub-byte i4 -> ui4.
  func.func @const_prop_splat_int() -> tensor<8xui64> {
    %c = stablehlo.constant dense<-1> : tensor<8xi64>
    %u = stablehlo.bitcast_convert %c {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xi64>) -> tensor<8xui64>
    return %u : tensor<8xui64>
  }
  // CHECK-LABEL: func.func @const_prop_splat_int()
  // CHECK-NEXT: %[[C:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<18446744073709551615> : tensor<8xui64>
  // CHECK-NEXT: return %[[C]]
  // HLOOPT-LABEL: func.func @const_prop_splat_int()
  // HLOOPT-NEXT: %[[C:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<18446744073709551615> : tensor<8xui64>
  // HLOOPT-NEXT: return %[[C]]

  func.func @const_prop_dense_float_to_int() -> tensor<2xi32> {
    %c = stablehlo.constant dense<[1.0, -2.0]> : tensor<2xf32>
    %i = stablehlo.bitcast_convert %c : (tensor<2xf32>) -> tensor<2xi32>
    return %i : tensor<2xi32>
  }
  // CHECK-LABEL: func.func @const_prop_dense_float_to_int()
  // CHECK-NEXT: %[[C:.+]] = stablehlo.constant dense<[1065353216, -1073741824]> : tensor<2xi32>
  // CHECK-NEXT: return %[[C]]

  func.func @const_prop_i4_to_ui4() -> tensor<4xui4> {
    %c = stablehlo.constant dense<[0, 7, -8, -1]> : tensor<4xi4>
    %u = stablehlo.bitcast_convert %c : (tensor<4xi4>) -> tensor<4xui4>
    return %u : tensor<4xui4>
  }
  // CHECK-LABEL: func.func @const_prop_i4_to_ui4()
  // CHECK-NEXT: %[[C:.+]] = stablehlo.constant dense<[0, 7, 8, 15]> : tensor<4xui4>
  // CHECK-NEXT: return %[[C]]

  // Multi-use non-splat constant respects maxReusedResultElements.
  func.func @const_prop_reused_dense() -> (tensor<4xi32>, tensor<4xui32>) {
    %c = stablehlo.constant dense<[0, 1, -2, -1]> : tensor<4xi32>
    %u = stablehlo.bitcast_convert %c : (tensor<4xi32>) -> tensor<4xui32>
    return %c, %u : tensor<4xi32>, tensor<4xui32>
  }
  // CHECK-LABEL: func.func @const_prop_reused_dense()
  // CHECK-NEXT: %[[C:.+]] = stablehlo.constant dense<[0, 1, -2, -1]> : tensor<4xi32>
  // CHECK-NEXT: %[[U:.+]] = stablehlo.bitcast_convert %[[C]] : (tensor<4xi32>) -> tensor<4xui32>
  // CHECK-NEXT: return %[[C]], %[[U]]
  // REUSE-LABEL: func.func @const_prop_reused_dense()
  // REUSE-NEXT: %[[C:.+]] = stablehlo.constant dense<[0, 1, -2, -1]> : tensor<4xi32>
  // REUSE-NEXT: %[[U:.+]] = stablehlo.constant dense<[0, 1, 4294967294, 4294967295]> : tensor<4xui32>
  // REUSE-NEXT: return %[[C]], %[[U]]

  // Narrowing constant bitcast is not folded (endianness-dependent).
  func.func @const_prop_narrowing_kept() -> tensor<2x2xi32> {
    %c = stablehlo.constant dense<[1, 2]> : tensor<2xi64>
    %n = stablehlo.bitcast_convert %c : (tensor<2xi64>) -> tensor<2x2xi32>
    return %n : tensor<2x2xi32>
  }
  // CHECK-LABEL: func.func @const_prop_narrowing_kept()
  // CHECK-NEXT: %[[C:.+]] = stablehlo.constant dense<[1, 2]> : tensor<2xi64>
  // CHECK-NEXT: %[[N:.+]] = stablehlo.bitcast_convert %[[C]] : (tensor<2xi64>) -> tensor<2x2xi32>
  // CHECK-NEXT: return %[[N]]

  // Sharded constant with unsharded bitcast is not folded.
  func.func @const_prop_sharding_kept() -> tensor<8xui64> {
    %c = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<-1> : tensor<8xi64>
    %u = stablehlo.bitcast_convert %c : (tensor<8xi64>) -> tensor<8xui64>
    return %u : tensor<8xui64>
  }
  // CHECK-LABEL: func.func @const_prop_sharding_kept()
  // CHECK-NEXT: %[[C:.+]] = stablehlo.constant {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} dense<-1> : tensor<8xi64>
  // CHECK-NEXT: %[[U:.+]] = stablehlo.bitcast_convert %[[C]] : (tensor<8xi64>) -> tensor<8xui64>
  // CHECK-NEXT: return %[[U]]
}
