// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=dynamic_pad_to_pad" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

// The amounts became constants after shape refinement ran, so the pad kept
// its dynamic result and the loop yielded it to a static carried value. The
// pad's result is refined from the operand's shape as it becomes static.
func.func @yield_refined(%x: tensor<1xi8>, %n: tensor<i64>) -> tensor<1xi8> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %z = stablehlo.constant dense<0> : tensor<i8>
  %amount = stablehlo.constant dense<0> : tensor<1xi64>
  %0:2 = stablehlo.while(%i = %c0, %f = %x) : tensor<i64>, tensor<1xi8>
   cond {
    %c = stablehlo.compare LT, %i, %n : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %p = stablehlo.dynamic_pad %f, %z, %amount, %amount, %amount : (tensor<1xi8>, tensor<i8>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xi8>
    %m = stablehlo.add %i, %c1 : tensor<i64>
    stablehlo.return %m, %p : tensor<i64>, tensor<?xi8>
  }
  return %0#1 : tensor<1xi8>
}

// CHECK:  func.func @yield_refined(%arg0: tensor<1xi8>, %arg1: tensor<i64>) -> tensor<1xi8> {
// CHECK-NEXT:    %c = stablehlo.constant dense<0> : tensor<i64>
// CHECK-NEXT:    %c_0 = stablehlo.constant dense<1> : tensor<i64>
// CHECK-NEXT:    %c_1 = stablehlo.constant dense<0> : tensor<i8>
// CHECK-NEXT:    %0:2 = stablehlo.while(%iterArg = %c, %iterArg_2 = %arg0) : tensor<i64>, tensor<1xi8>
// CHECK-NEXT:    cond {
// CHECK-NEXT:      %1 = stablehlo.compare LT, %iterArg, %arg1 : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK-NEXT:      stablehlo.return %1 : tensor<i1>
// CHECK-NEXT:    } do {
// CHECK-NEXT:      %1 = stablehlo.pad %iterArg_2, %c_1, low = [0], high = [0], interior = [0] : (tensor<1xi8>, tensor<i8>) -> tensor<1xi8>
// CHECK-NEXT:      %2 = stablehlo.add %iterArg, %c_0 : tensor<i64>
// CHECK-NEXT:      stablehlo.return %2, %1 : tensor<i64>, tensor<1xi8>
// CHECK-NEXT:    }
// CHECK-NEXT:    return %0#1 : tensor<1xi8>
// CHECK-NEXT:  }

// When the refined dynamic_pad is returned directly by func.return,
// stablehlo::refineReturnTypes inserts an unrealized_conversion_cast after the
// op and leaves the rewriter insertion point after that cast. DynamicPadToPad
// must reset the insertion point to the op so stablehlo.pad precedes the cast.
func.func @return_refined(%x: tensor<2xi8>) -> tensor<?xi8> {
  %z = stablehlo.constant dense<0> : tensor<i8>
  %low = stablehlo.constant dense<1> : tensor<1xi64>
  %high = stablehlo.constant dense<2> : tensor<1xi64>
  %interior = stablehlo.constant dense<0> : tensor<1xi64>
  %p = stablehlo.dynamic_pad %x, %z, %low, %high, %interior : (tensor<2xi8>, tensor<i8>, tensor<1xi64>, tensor<1xi64>, tensor<1xi64>) -> tensor<?xi8>
  return %p : tensor<?xi8>
}

// CHECK-LABEL: func.func @return_refined(%arg0: tensor<2xi8>) -> tensor<?xi8> {
// CHECK-NEXT:    %[[Z:.+]] = stablehlo.constant dense<0> : tensor<i8>
// CHECK-NEXT:    %[[PAD:.+]] = stablehlo.pad %arg0, %[[Z]], low = [1], high = [2], interior = [0] : (tensor<2xi8>, tensor<i8>) -> tensor<5xi8>
// CHECK-NEXT:    %[[CAST:.+]] = builtin.unrealized_conversion_cast %[[PAD]] : tensor<5xi8> to tensor<?xi8>
// CHECK-NEXT:    return %[[CAST]] : tensor<?xi8>
// CHECK-NEXT:  }
