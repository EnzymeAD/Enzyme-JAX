// RUN: enzymexlamlir-opt --arith-raise %s | FileCheck %s

// An unordered inequality is true if an operand is NaN. Every StableHLO
// inequality is false in that case, so it is raised as a negated comparison.
func.func @unordered(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>) {
  %0 = arith.cmpf ugt, %a, %b : tensor<4xf32>
  %1 = arith.cmpf uge, %a, %b : tensor<4xf32>
  %2 = arith.cmpf ult, %a, %b : tensor<4xf32>
  %3 = arith.cmpf ule, %a, %b : tensor<4xf32>
  return %0, %1, %2, %3 : tensor<4xi1>, tensor<4xi1>, tensor<4xi1>, tensor<4xi1>
}

// CHECK-LABEL: func.func @unordered(
// CHECK-SAME:    %[[A:.+]]: tensor<4xf32>, %[[B:.+]]: tensor<4xf32>)
// CHECK-NEXT:    %[[LE:.+]] = stablehlo.compare LE, %[[A]], %[[B]], FLOAT
// CHECK-NEXT:    %[[UGT:.+]] = stablehlo.not %[[LE]]
// CHECK-NEXT:    %[[LT:.+]] = stablehlo.compare LT, %[[A]], %[[B]], FLOAT
// CHECK-NEXT:    %[[UGE:.+]] = stablehlo.not %[[LT]]
// CHECK-NEXT:    %[[GE:.+]] = stablehlo.compare GE, %[[A]], %[[B]], FLOAT
// CHECK-NEXT:    %[[ULT:.+]] = stablehlo.not %[[GE]]
// CHECK-NEXT:    %[[GT:.+]] = stablehlo.compare GT, %[[A]], %[[B]], FLOAT
// CHECK-NEXT:    %[[ULE:.+]] = stablehlo.not %[[GT]]
// CHECK-NEXT:    return %[[UGT]], %[[UGE]], %[[ULT]], %[[ULE]]

func.func @ordered(%a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xi1> {
  %0 = arith.cmpf olt, %a, %b : tensor<4xf32>
  return %0 : tensor<4xi1>
}

// CHECK-LABEL: func.func @ordered(
// CHECK-NEXT:    %[[LT:.+]] = stablehlo.compare LT, %{{.+}}, %{{.+}}, FLOAT
// CHECK-NEXT:    return %[[LT]]
