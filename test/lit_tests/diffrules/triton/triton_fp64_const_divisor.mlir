// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=divide gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true reassociate-gradient-products=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=divide gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=OFF
// RUN: sed 's/fastmath<arcp>/fastmath<reassoc>/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=divide gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true reassociate-gradient-products=true" | FileCheck %s --check-prefix=OFF
// A constant reciprocal may replace an arcp-enabled FP64 division if
// both divisor and reciprocal are normal. Preserve strict divisions,
// zero divisors and constants with an out-of-range inverse.
tt.func @divide(%p: !tt.ptr<f64>, %x: tensor<32xf64>) -> (tensor<32xf64>, tensor<32xf64>, tensor<32xf64>, tensor<32xf64>, tensor<32xf64>) {
  %three = arith.constant dense<-3.0> : tensor<32xf64>
  %tiny = arith.constant dense<0x0000000000000001> : tensor<32xf64>
  %large = arith.constant dense<0x7FEFFFFFFFFFFFFF> : tensor<32xf64>
  %zero = arith.constant dense<0.0> : tensor<32xf64>
  %a = arith.divf %x, %three fastmath<arcp> : tensor<32xf64>
  %b = arith.divf %x, %tiny fastmath<arcp> : tensor<32xf64>
  %c = arith.divf %x, %large fastmath<arcp> : tensor<32xf64>
  %d = arith.divf %x, %zero fastmath<arcp> : tensor<32xf64>
  %e = arith.divf %x, %three : tensor<32xf64>
  tt.return %a, %b, %c, %d, %e : tensor<32xf64>, tensor<32xf64>, tensor<32xf64>, tensor<32xf64>, tensor<32xf64>
}
// CHECK-LABEL: tt.func @divide(
// CHECK: %[[INV:.*]] = arith.constant dense<-0.333333
// CHECK: %[[PROD:.*]] = arith.mulf %arg1, %[[INV]]
// CHECK-COUNT-4: arith.divf
// CHECK: tt.return %[[PROD]],
// OFF-LABEL: tt.func @divide(
// OFF-COUNT-5: arith.divf
// OFF: tt.return
