// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=bitcast_convert_cancellation" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefixes=CHECK,CANCEL

module {
  sdy.mesh @mesh = <["x"=2]>

  func.func @main(%arg0: tensor<369664x8xi8>) -> tensor<369664x8xi8> {
    %0 = stablehlo.bitcast_convert %arg0 : (tensor<369664x8xi8>) -> tensor<369664xf64>
    %1 = stablehlo.bitcast_convert %0 : (tensor<369664xf64>) -> tensor<369664x8xi8>
    return %1 : tensor<369664x8xi8>
  }
  // CHECK-LABEL: func.func @main
  // CHECK-SAME: (%[[ARG0:.+]]: tensor<369664x8xi8>)
  // CHECK-NOT: stablehlo.bitcast_convert
  // CHECK: return %[[ARG0]]

  func.func @sharding_compatible(%arg0: tensor<8xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<8xi64> {
    %0 = stablehlo.bitcast_convert %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xi64>) -> tensor<8xui64>
    %1 = stablehlo.bitcast_convert %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xui64>) -> tensor<8xi64>
    return %1 : tensor<8xi64>
  }
  // CHECK-LABEL: func.func @sharding_compatible
  // CHECK-SAME: (%[[ARG0:.+]]: tensor<8xi64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
  // CHECK-NOT: stablehlo.bitcast_convert
  // CHECK: return %[[ARG0]]

  func.func @sharding_outer_kept(%arg0: tensor<8xi64>) -> tensor<8xi64> {
    %0 = stablehlo.bitcast_convert %arg0 : (tensor<8xi64>) -> tensor<8xui64>
    %1 = stablehlo.bitcast_convert %0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xui64>) -> tensor<8xi64>
    return %1 : tensor<8xi64>
  }
  // CHECK-LABEL: func.func @sharding_outer_kept
  // CHECK-SAME: (%[[ARG0:.+]]: tensor<8xi64>)
  // CHECK: %[[U:.+]] = stablehlo.bitcast_convert %[[ARG0]] : (tensor<8xi64>) -> tensor<8xui64>
  // CHECK: %[[OUT:.+]] = stablehlo.bitcast_convert %[[U]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xui64>) -> tensor<8xi64>
  // CHECK: return %[[OUT]]

  func.func @sharding_inner_kept(%arg0: tensor<8xi64>) -> tensor<8xi64> {
    %0 = stablehlo.bitcast_convert %arg0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xi64>) -> tensor<8xui64>
    %1 = stablehlo.bitcast_convert %0 : (tensor<8xui64>) -> tensor<8xi64>
    return %1 : tensor<8xi64>
  }
  // CHECK-LABEL: func.func @sharding_inner_kept
  // CHECK-SAME: (%[[ARG0:.+]]: tensor<8xi64>)
  // CHECK: %[[U:.+]] = stablehlo.bitcast_convert %[[ARG0]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xi64>) -> tensor<8xui64>
  // CHECK: %[[OUT:.+]] = stablehlo.bitcast_convert %[[U]] : (tensor<8xui64>) -> tensor<8xi64>
  // CHECK: return %[[OUT]]

  func.func @mhlo_sharding_kept(%arg0: tensor<8xi64>) -> tensor<8xi64> {
    %0 = stablehlo.bitcast_convert %arg0 {mhlo.sharding = "{devices=[2]<=[2]}"} : (tensor<8xi64>) -> tensor<8xui64>
    %1 = stablehlo.bitcast_convert %0 : (tensor<8xui64>) -> tensor<8xi64>
    return %1 : tensor<8xi64>
  }
  // CHECK-LABEL: func.func @mhlo_sharding_kept
  // CHECK-SAME: (%[[ARG0:.+]]: tensor<8xi64>)
  // CHECK: %[[U:.+]] = stablehlo.bitcast_convert %[[ARG0]] {mhlo.sharding = "{devices=[2]<=[2]}"} : (tensor<8xi64>) -> tensor<8xui64>
  // CHECK: %[[OUT:.+]] = stablehlo.bitcast_convert %[[U]] : (tensor<8xui64>) -> tensor<8xi64>
  // CHECK: return %[[OUT]]

  func.func @chained_unsigned_delinearize(%a: tensor<8xi64> {enzymexla.bounds = [0 : i64, 10000 : i64]}, %b: tensor<8xi64> {enzymexla.bounds = [1 : i64, 64 : i64]}) -> (tensor<8xi64>, tensor<8xi64>, tensor<8xi64>) {
    %ua = stablehlo.bitcast_convert %a : (tensor<8xi64>) -> tensor<8xui64>
    %ub = stablehlo.bitcast_convert %b : (tensor<8xi64>) -> tensor<8xui64>
    %r0 = stablehlo.remainder %ua, %ub : tensor<8xui64>
    %i0 = stablehlo.bitcast_convert %r0 : (tensor<8xui64>) -> tensor<8xi64>
    %d1 = stablehlo.divide %ua, %ub : tensor<8xui64>
    %r1 = stablehlo.remainder %d1, %ub : tensor<8xui64>
    %i1 = stablehlo.bitcast_convert %r1 : (tensor<8xui64>) -> tensor<8xi64>
    %d2 = stablehlo.divide %d1, %ub : tensor<8xui64>
    %i2 = stablehlo.bitcast_convert %d2 : (tensor<8xui64>) -> tensor<8xi64>
    return %i0, %i1, %i2 : tensor<8xi64>, tensor<8xi64>, tensor<8xi64>
  }
  // CHECK-LABEL: func.func @chained_unsigned_delinearize
  // CHECK-SAME: (%[[A:.+]]: tensor<8xi64> {enzymexla.bounds = [0, 10000]}, %[[B:.+]]: tensor<8xi64> {enzymexla.bounds = [1, 64]})
  // CHECK-NEXT: %[[I0:.+]] = stablehlo.remainder %[[A]], %[[B]] : tensor<8xi64>
  // CHECK-NEXT: %[[D1:.+]] = stablehlo.divide %[[A]], %[[B]] : tensor<8xi64>
  // CHECK-NEXT: %[[I1:.+]] = stablehlo.remainder %[[D1]], %[[B]] : tensor<8xi64>
  // CHECK-NEXT: %[[I2:.+]] = stablehlo.divide %[[D1]], %[[B]] : tensor<8xi64>
  // CHECK-NEXT: return %[[I0]], %[[I1]], %[[I2]]

  // Does not rewrite an unsigned op whose operands are both constants with no
  // bitcast_convert operand.
  func.func @two_unsigned_constants() -> tensor<8xui64> {
    %c10 = stablehlo.constant dense<10> : tensor<8xui64>
    %c3 = stablehlo.constant dense<3> : tensor<8xui64>
    %q = stablehlo.divide %c10, %c3 : tensor<8xui64>
    return %q : tensor<8xui64>
  }
  // CANCEL-LABEL: func.func @two_unsigned_constants
  // CANCEL-NEXT: %[[C10:.+]] = stablehlo.constant dense<10> : tensor<8xui64>
  // CANCEL-NEXT: %[[C3:.+]] = stablehlo.constant dense<3> : tensor<8xui64>
  // CANCEL-NEXT: %[[Q:.+]] = stablehlo.divide %[[C10]], %[[C3]] : tensor<8xui64>
  // CANCEL-NEXT: return %[[Q]]
}
