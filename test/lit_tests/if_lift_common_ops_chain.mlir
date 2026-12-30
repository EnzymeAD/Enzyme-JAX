// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=if_op_lift_common_ops max-iterations=2 max-num-rewrites=1" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

// The limits allow one application of the pattern per function, then an
// iteration that must find nothing left to do.

// A chain of common operations, each using the result of the previous one,
// is lifted whole (the constant too). The subtract differs from the add.
func.func @chain(%pred: tensor<i1>, %x: tensor<4xf32>, %y: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %0:2 = "stablehlo.if"(%pred) ({
    %cst = stablehlo.constant dense<2.000000e+00> : tensor<4xf32>
    %a = stablehlo.add %x, %y : tensor<4xf32>
    %b = stablehlo.multiply %a, %y : tensor<4xf32>
    %c = stablehlo.negate %b : tensor<4xf32>
    %d = stablehlo.add %c, %cst : tensor<4xf32>
    stablehlo.return %b, %d : tensor<4xf32>, tensor<4xf32>
  }, {
    %cst = stablehlo.constant dense<2.000000e+00> : tensor<4xf32>
    %a = stablehlo.add %x, %y : tensor<4xf32>
    %b = stablehlo.multiply %a, %y : tensor<4xf32>
    %c = stablehlo.negate %b : tensor<4xf32>
    %d = stablehlo.subtract %c, %cst : tensor<4xf32>
    stablehlo.return %b, %d : tensor<4xf32>, tensor<4xf32>
  }) : (tensor<i1>) -> (tensor<4xf32>, tensor<4xf32>)
  return %0#0, %0#1 : tensor<4xf32>, tensor<4xf32>
}

// CHECK-LABEL: func.func @chain
// CHECK-SAME: (%[[PRED:.+]]: tensor<i1>, %[[X:.+]]: tensor<4xf32>, %[[Y:.+]]: tensor<4xf32>)
// CHECK-NEXT:   %[[CST:.+]] = stablehlo.constant dense<2.000000e+00> : tensor<4xf32>
// CHECK-NEXT:   %[[A:.+]] = stablehlo.add %[[X]], %[[Y]] : tensor<4xf32>
// CHECK-NEXT:   %[[B:.+]] = stablehlo.multiply %[[A]], %[[Y]] : tensor<4xf32>
// CHECK-NEXT:   %[[C:.+]] = stablehlo.negate %[[B]] : tensor<4xf32>
// CHECK-NEXT:   %[[IF:.+]]:2 = "stablehlo.if"(%[[PRED]]) ({
// CHECK-NEXT:     %[[D:.+]] = stablehlo.add %[[C]], %[[CST]] : tensor<4xf32>
// CHECK-NEXT:     stablehlo.return %[[B]], %[[D]] : tensor<4xf32>, tensor<4xf32>
// CHECK-NEXT:   }, {
// CHECK-NEXT:     %[[E:.+]] = stablehlo.subtract %[[C]], %[[CST]] : tensor<4xf32>
// CHECK-NEXT:     stablehlo.return %[[B]], %[[E]] : tensor<4xf32>, tensor<4xf32>
// CHECK-NEXT:   })
// CHECK-NEXT:   return %[[IF]]#0, %[[IF]]#1

// Each copy of a duplicated operation is paired in order with its own
// counterpart: %a matches the first negate so %b lifts, and %c matches the
// second negate rather than re-lifting %a past %b.
func.func @duplicates(%pred: tensor<i1>, %x: tensor<4xf32>) -> tensor<4xf32> {
  %0 = "stablehlo.if"(%pred) ({
    %a = stablehlo.negate %x : tensor<4xf32>
    %b = stablehlo.abs %a : tensor<4xf32>
    %c = stablehlo.negate %x : tensor<4xf32>
    %d = stablehlo.add %b, %c : tensor<4xf32>
    stablehlo.return %d : tensor<4xf32>
  }, {
    %a = stablehlo.negate %x : tensor<4xf32>
    %b = stablehlo.abs %a : tensor<4xf32>
    %c = stablehlo.negate %x : tensor<4xf32>
    %d = stablehlo.subtract %b, %c : tensor<4xf32>
    stablehlo.return %d : tensor<4xf32>
  }) : (tensor<i1>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// CHECK-LABEL: func.func @duplicates
// CHECK-SAME: (%[[PRED:.+]]: tensor<i1>, %[[X:.+]]: tensor<4xf32>)
// CHECK-NEXT:   %[[A:.+]] = stablehlo.negate %[[X]] : tensor<4xf32>
// CHECK-NEXT:   %[[B:.+]] = stablehlo.abs %[[A]] : tensor<4xf32>
// CHECK-NEXT:   %[[C:.+]] = stablehlo.negate %[[X]] : tensor<4xf32>
// CHECK-NEXT:   %[[IF:.+]] = "stablehlo.if"(%[[PRED]]) ({
// CHECK-NEXT:     %[[D:.+]] = stablehlo.add %[[B]], %[[C]] : tensor<4xf32>
// CHECK-NEXT:     stablehlo.return %[[D]]
// CHECK-NEXT:   }, {
// CHECK-NEXT:     %[[E:.+]] = stablehlo.subtract %[[B]], %[[C]] : tensor<4xf32>
// CHECK-NEXT:     stablehlo.return %[[E]]
// CHECK-NEXT:   })
// CHECK-NEXT:   return %[[IF]]

// Operations hash alike whatever their regions: of the three reductions of
// %x, only the maximum is common. The subtracts are the same operation on
// operands computed differently, and are not common either.
func.func @region(%pred: tensor<i1>, %x: tensor<4x8xf32>) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %0 = "stablehlo.if"(%pred) ({
    %p = stablehlo.reduce(%x init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %q = stablehlo.reduce(%x init: %zero) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %s = stablehlo.subtract %p, %q : tensor<4xf32>
    stablehlo.return %s : tensor<4xf32>
  }, {
    %p = stablehlo.reduce(%x init: %zero) applies stablehlo.multiply across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %q = stablehlo.reduce(%x init: %zero) applies stablehlo.maximum across dimensions = [1] : (tensor<4x8xf32>, tensor<f32>) -> tensor<4xf32>
    %s = stablehlo.subtract %p, %q : tensor<4xf32>
    stablehlo.return %s : tensor<4xf32>
  }) : (tensor<i1>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// CHECK-LABEL: func.func @region
// CHECK-SAME: (%[[PRED:.+]]: tensor<i1>, %[[X:.+]]: tensor<4x8xf32>)
// CHECK-NEXT:   %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// CHECK-NEXT:   %[[Q:.+]] = stablehlo.reduce(%[[X]] init: %[[ZERO]]) applies stablehlo.maximum across dimensions = [1]
// CHECK-NEXT:   %[[IF:.+]] = "stablehlo.if"(%[[PRED]]) ({
// CHECK-NEXT:     %[[P:.+]] = stablehlo.reduce(%[[X]] init: %[[ZERO]]) applies stablehlo.add across dimensions = [1]
// CHECK-NEXT:     %[[S:.+]] = stablehlo.subtract %[[P]], %[[Q]] : tensor<4xf32>
// CHECK-NEXT:     stablehlo.return %[[S]]
// CHECK-NEXT:   }, {
// CHECK-NEXT:     %[[R:.+]] = stablehlo.reduce(%[[X]] init: %[[ZERO]]) applies stablehlo.multiply across dimensions = [1]
// CHECK-NEXT:     %[[T:.+]] = stablehlo.subtract %[[R]], %[[Q]] : tensor<4xf32>
// CHECK-NEXT:     stablehlo.return %[[T]]
// CHECK-NEXT:   })
// CHECK-NEXT:   return %[[IF]]

// A region-holding operation that implicitly captures a lifted value is also
// lifted in the same walk.
func.func @nested_capture(%p1: tensor<i1>, %p2: tensor<i1>, %x: tensor<4xf32>, %y: tensor<4xf32>) -> tensor<4xf32> {
  %0 = "stablehlo.if"(%p1) ({
    %a = stablehlo.add %x, %y : tensor<4xf32>
    %inner = "stablehlo.if"(%p2) ({
      %b = stablehlo.negate %a : tensor<4xf32>
      stablehlo.return %b : tensor<4xf32>
    }, {
      stablehlo.return %a : tensor<4xf32>
    }) : (tensor<i1>) -> tensor<4xf32>
    %c = stablehlo.add %inner, %x : tensor<4xf32>
    stablehlo.return %c : tensor<4xf32>
  }, {
    %a = stablehlo.add %x, %y : tensor<4xf32>
    %inner = "stablehlo.if"(%p2) ({
      %b = stablehlo.negate %a : tensor<4xf32>
      stablehlo.return %b : tensor<4xf32>
    }, {
      stablehlo.return %a : tensor<4xf32>
    }) : (tensor<i1>) -> tensor<4xf32>
    %c = stablehlo.subtract %inner, %x : tensor<4xf32>
    stablehlo.return %c : tensor<4xf32>
  }) : (tensor<i1>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// CHECK-LABEL: func.func @nested_capture
// CHECK-SAME: (%[[P1:.+]]: tensor<i1>, %[[P2:.+]]: tensor<i1>, %[[X:.+]]: tensor<4xf32>, %[[Y:.+]]: tensor<4xf32>)
// CHECK-NEXT:   %[[A:.+]] = stablehlo.add %[[X]], %[[Y]] : tensor<4xf32>
// CHECK-NEXT:   %[[INNER:.+]] = "stablehlo.if"(%[[P2]]) ({
// CHECK-NEXT:     %[[B:.+]] = stablehlo.negate %[[A]] : tensor<4xf32>
// CHECK-NEXT:     stablehlo.return %[[B]]
// CHECK-NEXT:   }, {
// CHECK-NEXT:     stablehlo.return %[[A]]
// CHECK-NEXT:   })
// CHECK-NEXT:   %[[IF:.+]] = "stablehlo.if"(%[[P1]]) ({
// CHECK-NEXT:     %[[C:.+]] = stablehlo.add %[[INNER]], %[[X]] : tensor<4xf32>
// CHECK-NEXT:     stablehlo.return %[[C]]
// CHECK-NEXT:   }, {
// CHECK-NEXT:     %[[D:.+]] = stablehlo.subtract %[[INNER]], %[[X]] : tensor<4xf32>
// CHECK-NEXT:     stablehlo.return %[[D]]
// CHECK-NEXT:   })
// CHECK-NEXT:   return %[[IF]]
