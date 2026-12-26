// RUN: enzymexlamlir-opt %s --arith-raise="stablehlo=true" | FileCheck %s --check-prefixes=CHECK,SHLO
// RUN: enzymexlamlir-opt %s --arith-raise="stablehlo=false" | FileCheck %s --check-prefixes=CHECK,MHLO
// RUN: enzymexlamlir-opt %s --arith-raise --enzyme-hlo-opt | FileCheck %s --check-prefix=OPT

sdy.mesh @mesh = <["x"=2]>

// HLO reads signless integers as signed, so an unsigned arith op whose operands
// may have the sign bit set is computed on uiN and cast back.
func.func @unknown_operands(%a: tensor<4xi8>, %b: tensor<4xi8>) -> (tensor<4xi8>, tensor<4xi8>, tensor<4xi8>, tensor<4xi8>) {
  %0 = arith.divui %a, %b : tensor<4xi8>
  %1 = arith.remui %a, %b : tensor<4xi8>
  %2 = arith.maxui %a, %b : tensor<4xi8>
  %3 = arith.minui %a, %b : tensor<4xi8>
  return %0, %1, %2, %3 : tensor<4xi8>, tensor<4xi8>, tensor<4xi8>, tensor<4xi8>
}
// CHECK-LABEL: func.func @unknown_operands
// CHECK-SAME:    (%[[A:.+]]: tensor<4xi8>, %[[B:.+]]: tensor<4xi8>)
// SHLO:          %[[DIV_A:.+]] = [[$HLO:stablehlo]].bitcast_convert %[[A]] : (tensor<4xi8>) -> tensor<4xui8>
// MHLO:          %[[DIV_A:.+]] = [[$HLO:mhlo]].bitcast_convert %[[A]] : (tensor<4xi8>) -> tensor<4xui8>
// CHECK:         %[[DIV_B:.+]] = [[$HLO]].bitcast_convert %[[B]] : (tensor<4xi8>) -> tensor<4xui8>
// CHECK:         %[[UDIV:.+]] = [[$HLO]].divide %[[DIV_A]], %[[DIV_B]] : tensor<4xui8>
// CHECK:         %[[DIV:.+]] = [[$HLO]].bitcast_convert %[[UDIV]] : (tensor<4xui8>) -> tensor<4xi8>
// CHECK:         %[[REM_A:.+]] = [[$HLO]].bitcast_convert %[[A]] : (tensor<4xi8>) -> tensor<4xui8>
// CHECK:         %[[REM_B:.+]] = [[$HLO]].bitcast_convert %[[B]] : (tensor<4xi8>) -> tensor<4xui8>
// CHECK:         %[[UREM:.+]] = [[$HLO]].remainder %[[REM_A]], %[[REM_B]] : tensor<4xui8>
// CHECK:         %[[REM:.+]] = [[$HLO]].bitcast_convert %[[UREM]] : (tensor<4xui8>) -> tensor<4xi8>
// CHECK:         %[[MAX_A:.+]] = [[$HLO]].bitcast_convert %[[A]] : (tensor<4xi8>) -> tensor<4xui8>
// CHECK:         %[[MAX_B:.+]] = [[$HLO]].bitcast_convert %[[B]] : (tensor<4xi8>) -> tensor<4xui8>
// CHECK:         %[[UMAX:.+]] = [[$HLO]].maximum %[[MAX_A]], %[[MAX_B]] : tensor<4xui8>
// CHECK:         %[[MAX:.+]] = [[$HLO]].bitcast_convert %[[UMAX]] : (tensor<4xui8>) -> tensor<4xi8>
// CHECK:         %[[MIN_A:.+]] = [[$HLO]].bitcast_convert %[[A]] : (tensor<4xi8>) -> tensor<4xui8>
// CHECK:         %[[MIN_B:.+]] = [[$HLO]].bitcast_convert %[[B]] : (tensor<4xi8>) -> tensor<4xui8>
// CHECK:         %[[UMIN:.+]] = [[$HLO]].minimum %[[MIN_A]], %[[MIN_B]] : tensor<4xui8>
// CHECK:         %[[MIN:.+]] = [[$HLO]].bitcast_convert %[[UMIN]] : (tensor<4xui8>) -> tensor<4xi8>
// CHECK:         return %[[DIV]], %[[REM]], %[[MAX]], %[[MIN]]

// OPT-LABEL: func.func @unknown_operands
// OPT:         stablehlo.divide %{{.+}}, %{{.+}} : tensor<4xui8>
// OPT:         stablehlo.remainder %{{.+}}, %{{.+}} : tensor<4xui8>
// OPT:         stablehlo.maximum %{{.+}}, %{{.+}} : tensor<4xui8>
// OPT:         stablehlo.minimum %{{.+}}, %{{.+}} : tensor<4xui8>

// A repeated operand is cast once, so that folds on equal operands still apply
// to the unsigned op.
func.func @same_operand(%a: tensor<4xi8>) -> tensor<4xi8> {
  %0 = arith.maxui %a, %a : tensor<4xi8>
  return %0 : tensor<4xi8>
}
// CHECK-LABEL: func.func @same_operand
// CHECK-SAME:    (%[[A:.+]]: tensor<4xi8>)
// CHECK-NEXT:    %[[UA:.+]] = [[$HLO]].bitcast_convert %[[A]] : (tensor<4xi8>) -> tensor<4xui8>
// CHECK-NEXT:    %[[UMAX:.+]] = [[$HLO]].maximum %[[UA]], %[[UA]] : tensor<4xui8>
// CHECK-NEXT:    %[[MAX:.+]] = [[$HLO]].bitcast_convert %[[UMAX]] : (tensor<4xui8>) -> tensor<4xi8>
// CHECK-NEXT:    return %[[MAX]]

// OPT-LABEL: func.func @same_operand
// OPT-SAME:    (%[[A:.+]]: tensor<4xi8>)
// OPT-NEXT:    return %[[A]]

// HLO integers are 2, 4, 8, 16, 32 or 64 bits wide. Other widths have no
// unsigned type to compute on and stay unraised.
func.func @widths(%a2: tensor<2xi2>, %b2: tensor<2xi2>, %a3: tensor<2xi3>, %b3: tensor<2xi3>, %a128: tensor<2xi128>, %b128: tensor<2xi128>) -> (tensor<2xi2>, tensor<2xi3>, tensor<2xi128>) {
  %0 = arith.divui %a2, %b2 : tensor<2xi2>
  %1 = arith.divui %a3, %b3 : tensor<2xi3>
  %2 = arith.divui %a128, %b128 : tensor<2xi128>
  return %0, %1, %2 : tensor<2xi2>, tensor<2xi3>, tensor<2xi128>
}
// CHECK-LABEL: func.func @widths
// CHECK:         [[$HLO]].divide %{{.+}}, %{{.+}} : tensor<2xui2>
// CHECK:         arith.divui %{{.+}}, %{{.+}} : tensor<2xi3>
// CHECK:         arith.divui %{{.+}}, %{{.+}} : tensor<2xi128>

// The signed and unsigned ops agree when the sign bit of both operands is
// provably clear.
func.func @provably_nonneg(%a: tensor<8xi64> {enzymexla.bounds = [0 : i64, 1000 : i64]}, %b: tensor<8xi64> {enzymexla.bounds = [1 : i64, 64 : i64]}) -> (tensor<8xi64>, tensor<8xi64>, tensor<8xi64>, tensor<8xi64>) {
  %0 = arith.divui %a, %b : tensor<8xi64>
  %1 = arith.remui %a, %b : tensor<8xi64>
  %2 = arith.maxui %a, %b : tensor<8xi64>
  %3 = arith.minui %a, %b : tensor<8xi64>
  return %0, %1, %2, %3 : tensor<8xi64>, tensor<8xi64>, tensor<8xi64>, tensor<8xi64>
}
// CHECK-LABEL: func.func @provably_nonneg
// CHECK-SAME:    (%[[A:.+]]: tensor<8xi64> {enzymexla.bounds = [0, 1000]}, %[[B:.+]]: tensor<8xi64> {enzymexla.bounds = [1, 64]})
// CHECK-NEXT:    %[[DIV:.+]] = [[$HLO]].divide %[[A]], %[[B]] : tensor<8xi64>
// CHECK-NEXT:    %[[REM:.+]] = [[$HLO]].remainder %[[A]], %[[B]] : tensor<8xi64>
// CHECK-NEXT:    %[[MAX:.+]] = [[$HLO]].maximum %[[A]], %[[B]] : tensor<8xi64>
// CHECK-NEXT:    %[[MIN:.+]] = [[$HLO]].minimum %[[A]], %[[B]] : tensor<8xi64>
// CHECK-NEXT:    return %[[DIV]], %[[REM]], %[[MAX]], %[[MIN]]

// A sum that may wrap is not provably non-negative: 100 + 100 is 200 as ui8
// but -56 as i8.
func.func @may_wrap(%a: tensor<4xi8> {enzymexla.bounds = [0 : i8, 100 : i8]}, %b: tensor<4xi8> {enzymexla.bounds = [1 : i8, 10 : i8]}) -> tensor<4xi8> {
  %sum = stablehlo.add %a, %a : tensor<4xi8>
  %q = arith.divui %sum, %b : tensor<4xi8>
  return %q : tensor<4xi8>
}
// CHECK-LABEL: func.func @may_wrap
// CHECK:         %[[SUM:.+]] = stablehlo.add
// CHECK:         %[[USUM:.+]] = [[$HLO]].bitcast_convert %[[SUM]] : (tensor<4xi8>) -> tensor<4xui8>
// CHECK:         [[$HLO]].divide %[[USUM]], %{{.+}} : tensor<4xui8>

// OPT-LABEL: func.func @may_wrap
// OPT:         stablehlo.divide %{{.+}}, %{{.+}} : tensor<4xui8>

// i1 is a boolean in HLO: its maximum and minimum are already unsigned, and it
// can only be divided by 1.
func.func @boolean(%a: tensor<?xi1>, %b: tensor<?xi1>) -> (tensor<?xi1>, tensor<?xi1>, tensor<?xi1>, tensor<?xi1>) {
  %0 = arith.divui %a, %b : tensor<?xi1>
  %1 = arith.remui %a, %b : tensor<?xi1>
  %2 = arith.maxui %a, %b : tensor<?xi1>
  %3 = arith.minui %a, %b : tensor<?xi1>
  return %0, %1, %2, %3 : tensor<?xi1>, tensor<?xi1>, tensor<?xi1>, tensor<?xi1>
}
// CHECK-LABEL: func.func @boolean
// CHECK-SAME:    (%[[A:.+]]: tensor<?xi1>, %[[B:.+]]: tensor<?xi1>)
// CHECK-NEXT:    %[[ZERO:.+]] = [[$HLO]].xor %[[A]], %[[A]] : tensor<?xi1>
// CHECK-NEXT:    %[[MAX:.+]] = [[$HLO]].maximum %[[A]], %[[B]] : tensor<?xi1>
// CHECK-NEXT:    %[[MIN:.+]] = [[$HLO]].minimum %[[A]], %[[B]] : tensor<?xi1>
// CHECK-NEXT:    return %[[A]], %[[ZERO]], %[[MAX]], %[[MIN]]

// enzyme-hlo-opt folds the unsigned form back to the signed op once the sign
// bit of both operands is provably clear. A constant operand comes out of the
// raising as a cast constant.
func.func @fold_back(%a: tensor<8xi64> {enzymexla.bounds = [0 : i64, 1000 : i64]}, %b: tensor<8xi64> {enzymexla.bounds = [1 : i64, 64 : i64]}) -> (tensor<8xi64>, tensor<8xi64>, tensor<8xi64>, tensor<8xi64>) {
  %c3 = stablehlo.constant dense<3> : tensor<8xi64>
  %ua = stablehlo.bitcast_convert %a : (tensor<8xi64>) -> tensor<8xui64>
  %ub = stablehlo.bitcast_convert %b : (tensor<8xi64>) -> tensor<8xui64>
  %uc3 = stablehlo.bitcast_convert %c3 : (tensor<8xi64>) -> tensor<8xui64>
  %udiv = stablehlo.divide %ua, %ub : tensor<8xui64>
  %urem = stablehlo.remainder %ua, %uc3 : tensor<8xui64>
  %umax = stablehlo.maximum %ua, %ub : tensor<8xui64>
  %umin = stablehlo.minimum %ua, %ub : tensor<8xui64>
  %div = stablehlo.bitcast_convert %udiv : (tensor<8xui64>) -> tensor<8xi64>
  %rem = stablehlo.bitcast_convert %urem : (tensor<8xui64>) -> tensor<8xi64>
  %max = stablehlo.bitcast_convert %umax : (tensor<8xui64>) -> tensor<8xi64>
  %min = stablehlo.bitcast_convert %umin : (tensor<8xui64>) -> tensor<8xi64>
  return %div, %rem, %max, %min : tensor<8xi64>, tensor<8xi64>, tensor<8xi64>, tensor<8xi64>
}
// OPT-LABEL: func.func @fold_back
// OPT-SAME:    (%[[A:.+]]: tensor<8xi64> {enzymexla.bounds = [0, 1000]}, %[[B:.+]]: tensor<8xi64> {enzymexla.bounds = [1, 64]})
// OPT-DAG:     %[[C3:.+]] = stablehlo.constant dense<3> : tensor<8xi64>
// OPT-DAG:     %[[DIV:.+]] = stablehlo.divide %[[A]], %[[B]] : tensor<8xi64>
// OPT-DAG:     %[[REM:.+]] = stablehlo.remainder %[[A]], %[[C3]] : tensor<8xi64>
// OPT-DAG:     %[[MAX:.+]] = stablehlo.maximum %[[A]], %[[B]] : tensor<8xi64>
// OPT-DAG:     %[[MIN:.+]] = stablehlo.minimum %[[A]], %[[B]] : tensor<8xi64>
// OPT:         return %[[DIV]], %[[REM]], %[[MAX]], %[[MIN]]

// It keeps the unsigned form while an operand may have its sign bit set.
func.func @no_fold_back(%a: tensor<8xi64> {enzymexla.bounds = [0 : i64, 1000 : i64]}, %x: tensor<8xi64>) -> tensor<8xi64> {
  %ua = stablehlo.bitcast_convert %a : (tensor<8xi64>) -> tensor<8xui64>
  %ux = stablehlo.bitcast_convert %x : (tensor<8xi64>) -> tensor<8xui64>
  %udiv = stablehlo.divide %ua, %ux : tensor<8xui64>
  %div = stablehlo.bitcast_convert %udiv : (tensor<8xui64>) -> tensor<8xi64>
  return %div : tensor<8xi64>
}
// OPT-LABEL: func.func @no_fold_back
// OPT:         %[[UDIV:.+]] = stablehlo.divide %{{.+}}, %{{.+}} : tensor<8xui64>
// OPT:         %[[DIV:.+]] = stablehlo.bitcast_convert %[[UDIV]] : (tensor<8xui64>) -> tensor<8xi64>
// OPT:         return %[[DIV]]

// Folding preserves sharding on the outer bitcast and refuses to drop an
// incompatible sharding on the inner op or operand cast.
func.func @fold_back_sharding(%a: tensor<8xi64> {enzymexla.bounds = [0 : i64, 1000 : i64]}, %b: tensor<8xi64> {enzymexla.bounds = [1 : i64, 64 : i64]}) -> (tensor<8xi64>, tensor<8xi64>) {
  %ua = stablehlo.bitcast_convert %a : (tensor<8xi64>) -> tensor<8xui64>
  %ub = stablehlo.bitcast_convert %b : (tensor<8xi64>) -> tensor<8xui64>
  %udiv = stablehlo.divide %ua, %ub : tensor<8xui64>
  %div = stablehlo.bitcast_convert %udiv {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xui64>) -> tensor<8xi64>

  %ua_sharded = stablehlo.bitcast_convert %a {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<8xi64>) -> tensor<8xui64>
  %udiv2 = stablehlo.divide %ua_sharded, %ub : tensor<8xui64>
  %div2 = stablehlo.bitcast_convert %udiv2 : (tensor<8xui64>) -> tensor<8xi64>
  return %div, %div2 : tensor<8xi64>, tensor<8xi64>
}
// OPT-LABEL: func.func @fold_back_sharding
// OPT-SAME:    (%[[A:.+]]: tensor<8xi64> {enzymexla.bounds = [0, 1000]}, %[[B:.+]]: tensor<8xi64> {enzymexla.bounds = [1, 64]})
// OPT:         %[[DIV:.+]] = stablehlo.divide %[[A]], %[[B]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<8xi64>
// OPT:         %[[UDIV2:.+]] = stablehlo.divide %{{.+}}, %{{.+}} : tensor<8xui64>
// OPT:         %[[DIV2:.+]] = stablehlo.bitcast_convert %[[UDIV2]] : (tensor<8xui64>) -> tensor<8xi64>
// OPT:         return %[[DIV]], %[[DIV2]]
