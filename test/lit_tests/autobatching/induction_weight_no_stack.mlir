// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=greedy_while_loop_batch_fission" --transform-interpreter --enzyme-hlo-remove-transform --inline --enzyme-hlo-opt %s | FileCheck %s

// The weight w(k) depends only on the induction variable, so it is computed
// for every iteration ahead of the loop as a [300] vector. `w(k) * %d` must
// not follow it: %d is loop invariant, and hoisting the product would stack a
// [300, 32, 64] array that the loop only ever reads one lane of, making its
// memory grow with the trip count. The product stays in the loop.

func.func @main(%x: tensor<32x64xf64>, %d: tensor<32x64xf64>) -> tensor<32x64xf64> {
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %cn = stablehlo.constant dense<300> : tensor<i64>
  %c100 = stablehlo.constant dense<100> : tensor<i64>
  %one = stablehlo.constant dense<1.000000e+00> : tensor<f64>
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f64>
  %dt = stablehlo.constant dense<1.000000e-02> : tensor<32x64xf64>
  %0:2 = stablehlo.while(%i = %c0, %xi = %x) : tensor<i64>, tensor<32x64xf64>
  cond {
    %c = stablehlo.compare LT, %i, %cn : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    %k = stablehlo.add %i, %c1 : tensor<i64>
    %cmp = stablehlo.compare LE, %k, %c100 : (tensor<i64>, tensor<i64>) -> tensor<i1>
    %w = stablehlo.select %cmp, %one, %zero : tensor<i1>, tensor<f64>
    %wb = stablehlo.broadcast_in_dim %w, dims = [] : (tensor<f64>) -> tensor<32x64xf64>
    %wd = stablehlo.multiply %wb, %d : tensor<32x64xf64>
    %xx = stablehlo.multiply %xi, %xi : tensor<32x64xf64>
    %s = stablehlo.subtract %wd, %xx : tensor<32x64xf64>
    %s2 = stablehlo.multiply %dt, %s : tensor<32x64xf64>
    %xn = stablehlo.add %xi, %s2 : tensor<32x64xf64>
    stablehlo.return %k, %xn : tensor<i64>, tensor<32x64xf64>
  }
  return %0#1 : tensor<32x64xf64>
}

// CHECK-NOT: tensor<300x32x64xf64>
// CHECK: %[[W:.+]] = stablehlo.constant dense<{{.*}}> : tensor<300xf64>
// CHECK-NOT: tensor<300x32x64xf64>
// CHECK: stablehlo.while
// CHECK: %[[WK:.+]] = stablehlo.dynamic_slice %[[W]], %iterArg, sizes = [1] : (tensor<300xf64>, tensor<i64>) -> tensor<1xf64>
// CHECK-NEXT: %[[WB:.+]] = stablehlo.broadcast_in_dim %[[WK]], dims = [0] : (tensor<1xf64>) -> tensor<32x64xf64>
// CHECK-NEXT: %[[WD:.+]] = stablehlo.multiply %[[WB]], %arg1 : tensor<32x64xf64>
// CHECK-NOT: tensor<300x32x64xf64>
