// RUN: enzymexlamlir-opt --poseidon-rewrite="herbie-results=%S/Inputs/rewrite_results.json" %s | FileCheck %s

// Each chain output is replaced by a candidate Herbie returned, built from
// StableHLO and CHLO ops, and the old ops are erased, with the splat
// constants only they used.

// CHECK-LABEL: func.func @log_one_plus
// CHECK-NOT:     stablehlo.log %
// CHECK:         %[[R:.*]] = stablehlo.log_plus_one %arg0 : tensor<8xf64>
// CHECK-NEXT:    return %[[R]]
func.func @log_one_plus(%x: tensor<8xf64>) -> tensor<8xf64> {
  %one = stablehlo.constant dense<1.0> : tensor<8xf64>
  %0 = stablehlo.add %one, %x : tensor<8xf64>
  %1 = stablehlo.log %0 : tensor<8xf64>
  return %1 : tensor<8xf64>
}

// erfc exists only in CHLO.
// CHECK-LABEL: func.func @one_minus_erf
// CHECK:         %[[R:.*]] = chlo.erfc %arg0
// CHECK-NEXT:    return %[[R]]
func.func @one_minus_erf(%x: tensor<4xf64>) -> tensor<4xf64> {
  %one = stablehlo.constant dense<1.0> : tensor<4xf64>
  %0 = chlo.erf %x : tensor<4xf64> -> tensor<4xf64>
  %1 = stablehlo.subtract %one, %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}

// A branch becomes a comparison and a select, element by element, and a
// fraction becomes a splat constant rounded to the tensor's precision.
// CHECK-LABEL: func.func @branch
// CHECK:         %[[C:.*]] = stablehlo.constant dense<-1.000000e-01> : tensor<4xf64>
// CHECK-NEXT:    %[[LE:.*]] = stablehlo.compare LE, %arg0, %[[C]], FLOAT
// CHECK-NEXT:    %[[E:.*]] = stablehlo.exponential %arg0
// CHECK-NEXT:    %[[ONE:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<4xf64>
// CHECK-NEXT:    %[[SUB:.*]] = stablehlo.subtract %[[E]], %[[ONE]]
// CHECK-NEXT:    %[[M:.*]] = stablehlo.exponential_minus_one %arg0
// CHECK-NEXT:    %[[R:.*]] = stablehlo.select %[[LE]], %[[SUB]], %[[M]] : tensor<4xi1>, tensor<4xf64>
// CHECK-NEXT:    return %[[R]]
func.func @branch(%x: tensor<4xf64>) -> tensor<4xf64> {
  %one = stablehlo.constant dense<1.0> : tensor<4xf64>
  %0 = stablehlo.exponential %x : tensor<4xf64>
  %1 = stablehlo.subtract %0, %one : tensor<4xf64>
  return %1 : tensor<4xf64>
}

// Conditions joined by and and or, on 0-d tensors.
// CHECK-LABEL: func.func @regimes
// CHECK:         %[[LT:.*]] = stablehlo.compare LT, %arg0, %{{.*}}, FLOAT
// CHECK:         %[[GT:.*]] = stablehlo.compare GT, %arg0, %{{.*}}, FLOAT
// CHECK:         %[[NE:.*]] = stablehlo.compare NE, %arg0, %{{.*}}, FLOAT
// CHECK-NEXT:    %[[AND:.*]] = stablehlo.and %[[GT]], %[[NE]] : tensor<i1>
// CHECK-NEXT:    %[[OR:.*]] = stablehlo.or %[[LT]], %[[AND]] : tensor<i1>
// CHECK-NEXT:    %[[D:.*]] = stablehlo.divide %arg0, %arg1
// CHECK-NEXT:    %[[M:.*]] = stablehlo.multiply %arg0, %arg1
// CHECK-NEXT:    %[[R:.*]] = stablehlo.select %[[OR]], %[[D]], %[[M]] : tensor<i1>, tensor<f64>
// CHECK-NEXT:    return %[[R]]
func.func @regimes(%x: tensor<f64>, %y: tensor<f64>) -> tensor<f64> {
  %0 = stablehlo.multiply %x, %y : tensor<f64>
  %1 = stablehlo.sqrt %0 : tensor<f64>
  return %1 : tensor<f64>
}

// Neither fmax nor exp2 is a StableHLO op, so the third candidate is the only
// choice.
// CHECK-LABEL: func.func @no_op
// CHECK-NEXT:    %[[S:.*]] = stablehlo.add %arg1, %arg0
// CHECK-NEXT:    %[[A:.*]] = stablehlo.abs %[[S]]
// CHECK-NEXT:    return %[[A]]
func.func @no_op(%x: tensor<4xf64>, %y: tensor<4xf64>) -> tensor<4xf64> {
  %0 = stablehlo.add %x, %y : tensor<4xf64>
  %1 = stablehlo.abs %0 : tensor<4xf64>
  return %1 : tensor<4xf64>
}

// CHECK-LABEL: func.func @third
// CHECK:         %[[C:.*]] = stablehlo.constant dense<0.333333343> : tensor<4xf32>
// CHECK-NEXT:    %[[R:.*]] = stablehlo.multiply %arg0, %[[C]] : tensor<4xf32>
// CHECK-NEXT:    return %[[R]]
func.func @third(%x: tensor<4xf32>) -> tensor<4xf32> {
  %three = stablehlo.constant dense<3.0> : tensor<4xf32>
  %0 = stablehlo.divide %x, %three : tensor<4xf32>
  %1 = stablehlo.divide %0, %three : tensor<4xf32>
  return %1 : tensor<4xf32>
}

// Herbie writes negation as neg; FPCore's unary - reads the same.
// CHECK-LABEL: func.func @negation
// CHECK-NEXT:    %[[N:.*]] = stablehlo.negate %arg0
// CHECK-NEXT:    %[[E:.*]] = stablehlo.exponential_minus_one %[[N]]
// CHECK-NEXT:    %[[R:.*]] = stablehlo.negate %[[E]]
// CHECK-NEXT:    return %[[R]]
// CHECK-LABEL: func.func @unary_minus
// CHECK-NEXT:    %[[N:.*]] = stablehlo.negate %arg0
// CHECK-NEXT:    %[[E:.*]] = stablehlo.exponential_minus_one %[[N]]
// CHECK-NEXT:    %[[R:.*]] = stablehlo.negate %[[E]]
// CHECK-NEXT:    return %[[R]]
func.func @negation(%x: tensor<4xf64>) -> tensor<4xf64> {
  %one = stablehlo.constant dense<1.0> : tensor<4xf64>
  %0 = stablehlo.negate %x : tensor<4xf64>
  %1 = stablehlo.exponential %0 : tensor<4xf64>
  %2 = stablehlo.subtract %one, %1 : tensor<4xf64>
  return %2 : tensor<4xf64>
}
func.func @unary_minus(%x: tensor<4xf64>) -> tensor<4xf64> {
  %one = stablehlo.constant dense<1.0> : tensor<4xf64>
  %0 = stablehlo.negate %x : tensor<4xf64>
  %1 = stablehlo.exponential %0 : tensor<4xf64>
  %2 = stablehlo.subtract %one, %1 : tensor<4xf64>
  return %2 : tensor<4xf64>
}
