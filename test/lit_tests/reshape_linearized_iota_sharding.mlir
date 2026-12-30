// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=reshape_iota" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Of the ops replacing a reshape of a sum of linearized iotas, only the last
// one inherits its sdy.sharding.
func.func @reshape_iota_sum() -> tensor<4x4xi64> {
  %y0 = stablehlo.iota dim = 0 : tensor<2x2x2x2xi64>
  %y1 = stablehlo.iota dim = 1 : tensor<2x2x2x2xi64>
  %x0 = stablehlo.iota dim = 2 : tensor<2x2x2x2xi64>
  %x1 = stablehlo.iota dim = 3 : tensor<2x2x2x2xi64>
  %c2 = stablehlo.constant dense<2> : tensor<2x2x2x2xi64>
  %c10 = stablehlo.constant dense<10> : tensor<2x2x2x2xi64>
  %y0_2 = stablehlo.multiply %y0, %c2 : tensor<2x2x2x2xi64>
  %y = stablehlo.add %y0_2, %y1 : tensor<2x2x2x2xi64>
  %y10 = stablehlo.multiply %y, %c10 : tensor<2x2x2x2xi64>
  %x0_2 = stablehlo.multiply %x0, %c2 : tensor<2x2x2x2xi64>
  %x = stablehlo.add %x0_2, %x1 : tensor<2x2x2x2xi64>
  %sum = stablehlo.add %y10, %x : tensor<2x2x2x2xi64>
  %res = stablehlo.reshape %sum {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : (tensor<2x2x2x2xi64>) -> tensor<4x4xi64>
  return %res : tensor<4x4xi64>
}
// CHECK-LABEL: func.func @reshape_iota_sum()
// CHECK-NEXT:    %[[C10:.+]] = stablehlo.constant dense<10> : tensor<4x4xi64>
// CHECK-NEXT:    %[[Y:.+]] = stablehlo.iota dim = 0 : tensor<4x4xi64>
// CHECK-NEXT:    %[[Y10:.+]] = stablehlo.multiply %[[Y]], %[[C10]] : tensor<4x4xi64>
// CHECK-NEXT:    %[[X:.+]] = stablehlo.iota dim = 1 : tensor<4x4xi64>
// CHECK-NEXT:    %[[RES:.+]] = stablehlo.add %[[Y10]], %[[X]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x4xi64>
// CHECK-NEXT:    return %[[RES]]
