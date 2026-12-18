// RUN: rm -rf %t && enzymexlamlir-opt --poseidon-rewrite="choice=measured candidates=%t" %s -o /dev/null
// RUN: FileCheck %s --check-prefix=WEIGHTED < %t/weighted.json
// RUN: enzymexlamlir-opt --poseidon-rewrite="choice=measured choices=%S/Inputs/unrolled_choices.json" %s | FileCheck %s

// A weighted sum of eight rows, unrolled into multiplies and adds, is a sum
// unit over its eight products.
// WEIGHTED: {"weighted/r0":{"candidates":[{"cost":null,"error":null,"expr":"wide-accumulator"}],"start":null}}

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
