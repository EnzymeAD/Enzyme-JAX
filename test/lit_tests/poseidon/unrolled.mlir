// RUN: rm -rf %t && enzymexlamlir-opt --poseidon-rewrite="choice=measured candidates=%t" %s -o /dev/null
// RUN: FileCheck %s --check-prefix=WEIGHTED < %t/weighted.json
// RUN: enzymexlamlir-opt --poseidon-rewrite="choice=measured choices=%S/Inputs/unrolled_choices.json" %s | FileCheck %s
// RUN: enzymexlamlir-opt --poseidon-rewrite="choice=measured unrolled-sum-min-terms=4 choices=%S/Inputs/unrolled_limbs_choices.json" %s | FileCheck %s --check-prefix=LIMBS

// A weighted sum of eight rows, unrolled into multiplies and adds, is a sum
// unit over its eight products, in f64 or in limbs.
// WEIGHTED: {"weighted/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-3xf32"},{"cost":null,"error":null,"expr":"wide-accumulator-2xf64"}],"start":null}}

// The products are multiplied and added in f64, in the order written, and
// rounded once.
// CHECK-LABEL: func.func @weighted
// CHECK-NEXT:    %[[W0:.*]] = stablehlo.constant dense<5.000000e-01> : tensor<1x4xf32>
// CHECK-NEXT:    %[[W1:.*]] = stablehlo.constant dense<2.500000e-01> : tensor<1x4xf32>
// CHECK-NEXT:    %[[W2:.*]] = stablehlo.constant dense<-1.500000e+00> : tensor<1x4xf32>
// CHECK-NEXT:    %[[W3:.*]] = stablehlo.constant dense<2.000000e+00> : tensor<1x4xf32>
// CHECK-NEXT:    %[[W4:.*]] = stablehlo.constant dense<1.250000e-01> : tensor<1x4xf32>
// CHECK-NEXT:    %[[W5:.*]] = stablehlo.constant dense<-7.500000e-01> : tensor<1x4xf32>
// CHECK-NEXT:    %[[W6:.*]] = stablehlo.constant dense<3.000000e+00> : tensor<1x4xf32>
// CHECK-NEXT:    %[[W7:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<1x4xf32>
// CHECK-NEXT:    %[[X0:.*]] = stablehlo.slice %arg0 [0:1, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
// CHECK-NEXT:    %[[X1:.*]] = stablehlo.slice %arg0 [1:2, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
// CHECK-NEXT:    %[[X2:.*]] = stablehlo.slice %arg0 [2:3, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
// CHECK-NEXT:    %[[X3:.*]] = stablehlo.slice %arg0 [3:4, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
// CHECK-NEXT:    %[[X4:.*]] = stablehlo.slice %arg0 [4:5, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
// CHECK-NEXT:    %[[X5:.*]] = stablehlo.slice %arg0 [5:6, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
// CHECK-NEXT:    %[[X6:.*]] = stablehlo.slice %arg0 [6:7, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
// CHECK-NEXT:    %[[X7:.*]] = stablehlo.slice %arg0 [7:8, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
// CHECK-NEXT:    %[[V0:.*]] = stablehlo.convert %[[W0]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[Y0:.*]] = stablehlo.convert %[[X0]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[P0:.*]] = stablehlo.multiply %[[V0]], %[[Y0]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[V1:.*]] = stablehlo.convert %[[W1]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[Y1:.*]] = stablehlo.convert %[[X1]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[P1:.*]] = stablehlo.multiply %[[V1]], %[[Y1]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[S1:.*]] = stablehlo.add %[[P0]], %[[P1]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[V2:.*]] = stablehlo.convert %[[W2]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[Y2:.*]] = stablehlo.convert %[[X2]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[P2:.*]] = stablehlo.multiply %[[V2]], %[[Y2]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[S2:.*]] = stablehlo.add %[[S1]], %[[P2]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[V3:.*]] = stablehlo.convert %[[W3]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[Y3:.*]] = stablehlo.convert %[[X3]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[P3:.*]] = stablehlo.multiply %[[V3]], %[[Y3]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[S3:.*]] = stablehlo.add %[[S2]], %[[P3]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[V4:.*]] = stablehlo.convert %[[W4]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[Y4:.*]] = stablehlo.convert %[[X4]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[P4:.*]] = stablehlo.multiply %[[V4]], %[[Y4]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[S4:.*]] = stablehlo.add %[[S3]], %[[P4]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[V5:.*]] = stablehlo.convert %[[W5]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[Y5:.*]] = stablehlo.convert %[[X5]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[P5:.*]] = stablehlo.multiply %[[V5]], %[[Y5]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[S5:.*]] = stablehlo.add %[[S4]], %[[P5]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[V6:.*]] = stablehlo.convert %[[W6]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[Y6:.*]] = stablehlo.convert %[[X6]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[P6:.*]] = stablehlo.multiply %[[V6]], %[[Y6]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[S6:.*]] = stablehlo.add %[[S5]], %[[P6]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[V7:.*]] = stablehlo.convert %[[W7]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[Y7:.*]] = stablehlo.convert %[[X7]] : (tensor<1x4xf32>) -> tensor<1x4xf64>
// CHECK-NEXT:    %[[P7:.*]] = stablehlo.multiply %[[V7]], %[[Y7]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[S7:.*]] = stablehlo.add %[[S6]], %[[P7]] : tensor<1x4xf64>
// CHECK-NEXT:    %[[N:.*]] = stablehlo.convert %[[S7]] : (tensor<1x4xf64>) -> tensor<1x4xf32>
// CHECK-NEXT:    return %[[N]]
func.func @weighted(%x: tensor<8x4xf32>) -> tensor<1x4xf32> {
  %w0 = stablehlo.constant dense<0.5> : tensor<1x4xf32>
  %w1 = stablehlo.constant dense<0.25> : tensor<1x4xf32>
  %w2 = stablehlo.constant dense<-1.5> : tensor<1x4xf32>
  %w3 = stablehlo.constant dense<2.0> : tensor<1x4xf32>
  %w4 = stablehlo.constant dense<0.125> : tensor<1x4xf32>
  %w5 = stablehlo.constant dense<-0.75> : tensor<1x4xf32>
  %w6 = stablehlo.constant dense<3.0> : tensor<1x4xf32>
  %w7 = stablehlo.constant dense<1.0> : tensor<1x4xf32>
  %x0 = stablehlo.slice %x [0:1, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
  %p0 = stablehlo.multiply %w0, %x0 : tensor<1x4xf32>
  %x1 = stablehlo.slice %x [1:2, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
  %p1 = stablehlo.multiply %w1, %x1 : tensor<1x4xf32>
  %x2 = stablehlo.slice %x [2:3, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
  %p2 = stablehlo.multiply %w2, %x2 : tensor<1x4xf32>
  %x3 = stablehlo.slice %x [3:4, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
  %p3 = stablehlo.multiply %w3, %x3 : tensor<1x4xf32>
  %x4 = stablehlo.slice %x [4:5, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
  %p4 = stablehlo.multiply %w4, %x4 : tensor<1x4xf32>
  %x5 = stablehlo.slice %x [5:6, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
  %p5 = stablehlo.multiply %w5, %x5 : tensor<1x4xf32>
  %x6 = stablehlo.slice %x [6:7, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
  %p6 = stablehlo.multiply %w6, %x6 : tensor<1x4xf32>
  %x7 = stablehlo.slice %x [7:8, 0:4] : (tensor<8x4xf32>) -> tensor<1x4xf32>
  %p7 = stablehlo.multiply %w7, %x7 : tensor<1x4xf32>
  %s1 = stablehlo.add %p0, %p1 : tensor<1x4xf32>
  %s2 = stablehlo.add %s1, %p2 : tensor<1x4xf32>
  %s3 = stablehlo.add %s2, %p3 : tensor<1x4xf32>
  %s4 = stablehlo.add %s3, %p4 : tensor<1x4xf32>
  %s5 = stablehlo.add %s4, %p5 : tensor<1x4xf32>
  %s6 = stablehlo.add %s5, %p6 : tensor<1x4xf32>
  %s7 = stablehlo.add %s6, %p7 : tensor<1x4xf32>
  return %s7 : tensor<1x4xf32>
}

// With unrolled-sum-min-terms=4, wide-accumulator-2xf32: the product exact by
// two-product, Veltkamp's split by 2^12 + 1, each other term a pair (t, 0),
// added in pairs in the order written, and rounded once.
// LIMBS-LABEL: func.func @pairs
// LIMBS-NEXT:    %[[MULTIPLY_0:.*]] = stablehlo.multiply %arg0, %arg1 : tensor<4xf32>
// LIMBS-NEXT:    %[[CONSTANT_0:.*]] = stablehlo.constant dense<4.097000e+03> : tensor<4xf32>
// LIMBS-NEXT:    %[[MULTIPLY_1:.*]] = stablehlo.multiply %arg0, %[[CONSTANT_0]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_0:.*]] = stablehlo.subtract %[[MULTIPLY_1]], %arg0 : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_1:.*]] = stablehlo.subtract %[[MULTIPLY_1]], %[[SUBTRACT_0]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_2:.*]] = stablehlo.subtract %arg0, %[[SUBTRACT_1]] : tensor<4xf32>
// LIMBS-NEXT:    %[[MULTIPLY_2:.*]] = stablehlo.multiply %arg1, %[[CONSTANT_0]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_3:.*]] = stablehlo.subtract %[[MULTIPLY_2]], %arg1 : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_4:.*]] = stablehlo.subtract %[[MULTIPLY_2]], %[[SUBTRACT_3]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_5:.*]] = stablehlo.subtract %arg1, %[[SUBTRACT_4]] : tensor<4xf32>
// LIMBS-NEXT:    %[[MULTIPLY_3:.*]] = stablehlo.multiply %[[SUBTRACT_1]], %[[SUBTRACT_4]] : tensor<4xf32>
// LIMBS-NEXT:    %[[MULTIPLY_4:.*]] = stablehlo.multiply %[[SUBTRACT_1]], %[[SUBTRACT_5]] : tensor<4xf32>
// LIMBS-NEXT:    %[[MULTIPLY_5:.*]] = stablehlo.multiply %[[SUBTRACT_2]], %[[SUBTRACT_4]] : tensor<4xf32>
// LIMBS-NEXT:    %[[MULTIPLY_6:.*]] = stablehlo.multiply %[[SUBTRACT_2]], %[[SUBTRACT_5]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_6:.*]] = stablehlo.subtract %[[MULTIPLY_3]], %[[MULTIPLY_0]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_0:.*]] = stablehlo.add %[[MULTIPLY_4]], %[[MULTIPLY_5]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_1:.*]] = stablehlo.add %[[SUBTRACT_6]], %[[ADD_0]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_2:.*]] = stablehlo.add %[[ADD_1]], %[[MULTIPLY_6]] : tensor<4xf32>
// LIMBS-NEXT:    %[[CONSTANT_1:.*]] = stablehlo.constant dense<0.000000e+00> : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_3:.*]] = stablehlo.add %[[MULTIPLY_0]], %arg2 : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_7:.*]] = stablehlo.subtract %[[ADD_3]], %arg2 : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_8:.*]] = stablehlo.subtract %[[ADD_3]], %[[SUBTRACT_7]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_9:.*]] = stablehlo.subtract %[[MULTIPLY_0]], %[[SUBTRACT_7]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_10:.*]] = stablehlo.subtract %arg2, %[[SUBTRACT_8]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_4:.*]] = stablehlo.add %[[SUBTRACT_9]], %[[SUBTRACT_10]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_5:.*]] = stablehlo.add %[[ADD_2]], %[[CONSTANT_1]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_11:.*]] = stablehlo.subtract %[[ADD_5]], %[[CONSTANT_1]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_12:.*]] = stablehlo.subtract %[[ADD_5]], %[[SUBTRACT_11]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_13:.*]] = stablehlo.subtract %[[ADD_2]], %[[SUBTRACT_11]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_14:.*]] = stablehlo.subtract %[[CONSTANT_1]], %[[SUBTRACT_12]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_6:.*]] = stablehlo.add %[[SUBTRACT_13]], %[[SUBTRACT_14]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_7:.*]] = stablehlo.add %[[ADD_3]], %[[ADD_5]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_15:.*]] = stablehlo.subtract %[[ADD_7]], %[[ADD_3]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_16:.*]] = stablehlo.subtract %[[ADD_5]], %[[SUBTRACT_15]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_8:.*]] = stablehlo.add %[[ADD_4]], %[[ADD_6]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_9:.*]] = stablehlo.add %[[ADD_8]], %[[SUBTRACT_16]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_10:.*]] = stablehlo.add %[[ADD_7]], %[[ADD_9]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_17:.*]] = stablehlo.subtract %[[ADD_10]], %[[ADD_7]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_18:.*]] = stablehlo.subtract %[[ADD_9]], %[[SUBTRACT_17]] : tensor<4xf32>
// LIMBS-NEXT:    %[[NEGATE_0:.*]] = stablehlo.negate %arg3 : tensor<4xf32>
// LIMBS-NEXT:    %[[NEGATE_1:.*]] = stablehlo.negate %[[CONSTANT_1]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_11:.*]] = stablehlo.add %[[ADD_10]], %[[NEGATE_0]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_19:.*]] = stablehlo.subtract %[[ADD_11]], %[[NEGATE_0]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_20:.*]] = stablehlo.subtract %[[ADD_11]], %[[SUBTRACT_19]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_21:.*]] = stablehlo.subtract %[[ADD_10]], %[[SUBTRACT_19]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_22:.*]] = stablehlo.subtract %[[NEGATE_0]], %[[SUBTRACT_20]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_12:.*]] = stablehlo.add %[[SUBTRACT_21]], %[[SUBTRACT_22]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_13:.*]] = stablehlo.add %[[SUBTRACT_18]], %[[NEGATE_1]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_23:.*]] = stablehlo.subtract %[[ADD_13]], %[[NEGATE_1]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_24:.*]] = stablehlo.subtract %[[ADD_13]], %[[SUBTRACT_23]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_25:.*]] = stablehlo.subtract %[[SUBTRACT_18]], %[[SUBTRACT_23]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_26:.*]] = stablehlo.subtract %[[NEGATE_1]], %[[SUBTRACT_24]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_14:.*]] = stablehlo.add %[[SUBTRACT_25]], %[[SUBTRACT_26]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_15:.*]] = stablehlo.add %[[ADD_11]], %[[ADD_13]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_27:.*]] = stablehlo.subtract %[[ADD_15]], %[[ADD_11]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_28:.*]] = stablehlo.subtract %[[ADD_13]], %[[SUBTRACT_27]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_16:.*]] = stablehlo.add %[[ADD_12]], %[[ADD_14]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_17:.*]] = stablehlo.add %[[ADD_16]], %[[SUBTRACT_28]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_18:.*]] = stablehlo.add %[[ADD_15]], %[[ADD_17]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_29:.*]] = stablehlo.subtract %[[ADD_18]], %[[ADD_15]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_30:.*]] = stablehlo.subtract %[[ADD_17]], %[[SUBTRACT_29]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_19:.*]] = stablehlo.add %[[ADD_18]], %arg0 : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_31:.*]] = stablehlo.subtract %[[ADD_19]], %arg0 : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_32:.*]] = stablehlo.subtract %[[ADD_19]], %[[SUBTRACT_31]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_33:.*]] = stablehlo.subtract %[[ADD_18]], %[[SUBTRACT_31]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_34:.*]] = stablehlo.subtract %arg0, %[[SUBTRACT_32]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_20:.*]] = stablehlo.add %[[SUBTRACT_33]], %[[SUBTRACT_34]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_21:.*]] = stablehlo.add %[[SUBTRACT_30]], %[[CONSTANT_1]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_35:.*]] = stablehlo.subtract %[[ADD_21]], %[[CONSTANT_1]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_36:.*]] = stablehlo.subtract %[[ADD_21]], %[[SUBTRACT_35]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_37:.*]] = stablehlo.subtract %[[SUBTRACT_30]], %[[SUBTRACT_35]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_38:.*]] = stablehlo.subtract %[[CONSTANT_1]], %[[SUBTRACT_36]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_22:.*]] = stablehlo.add %[[SUBTRACT_37]], %[[SUBTRACT_38]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_23:.*]] = stablehlo.add %[[ADD_19]], %[[ADD_21]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_39:.*]] = stablehlo.subtract %[[ADD_23]], %[[ADD_19]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_40:.*]] = stablehlo.subtract %[[ADD_21]], %[[SUBTRACT_39]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_24:.*]] = stablehlo.add %[[ADD_20]], %[[ADD_22]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_25:.*]] = stablehlo.add %[[ADD_24]], %[[SUBTRACT_40]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_26:.*]] = stablehlo.add %[[ADD_23]], %[[ADD_25]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_41:.*]] = stablehlo.subtract %[[ADD_26]], %[[ADD_23]] : tensor<4xf32>
// LIMBS-NEXT:    %[[SUBTRACT_42:.*]] = stablehlo.subtract %[[ADD_25]], %[[SUBTRACT_41]] : tensor<4xf32>
// LIMBS-NEXT:    %[[ADD_27:.*]] = stablehlo.add %[[ADD_26]], %[[SUBTRACT_42]] : tensor<4xf32>
// LIMBS-NEXT:    return %[[ADD_27]] : tensor<4xf32>
func.func @pairs(%w: tensor<4xf32>, %x: tensor<4xf32>, %y: tensor<4xf32>, %z: tensor<4xf32>) -> tensor<4xf32> {
  %p = stablehlo.multiply %w, %x : tensor<4xf32>
  %0 = stablehlo.add %p, %y : tensor<4xf32>
  %1 = stablehlo.subtract %0, %z : tensor<4xf32>
  %2 = stablehlo.add %1, %w : tensor<4xf32>
  return %2 : tensor<4xf32>
}
