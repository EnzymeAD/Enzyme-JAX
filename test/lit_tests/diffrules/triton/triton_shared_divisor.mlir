// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=divide gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true reassociate-gradient-products=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=divide gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=OFF
// RUN: sed 's/fastmath<arcp>/fastmath<reassoc>/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=divide gradient-args=0 gradient-grid=1,1,1 cuda-atomic-add=true reassociate-gradient-products=true" | FileCheck %s --check-prefix=OFF

// Two gradients can share a reciprocal. A strict division on the same
// input and a division with a distinct denominator keep their precision.
// A repeated primal quotient can reuse the exact result directly.
tt.func @divide(%dx: !tt.ptr<f64>, %x: tensor<32xf64>, %y: tensor<32xf64>, %d: tensor<32xf64>) -> (tensor<32xf64>, tensor<32xf64>, tensor<32xf64>, tensor<32xf64>, tensor<32xf64>, tensor<32xf64>) {
  %a = arith.divf %x, %d fastmath<arcp> : tensor<32xf64>
  %b = arith.divf %y, %d fastmath<arcp> : tensor<32xf64>
  %c = arith.divf %d, %x : tensor<32xf64>
  %e = arith.divf %x, %y fastmath<arcp> : tensor<32xf64>
  %f = arith.divf %d, %x fastmath<arcp> : tensor<32xf64>
  %g = arith.divf %x, %y fastmath<arcp> : tensor<32xf64>
  tt.return %a, %b, %c, %e, %f, %g : tensor<32xf64>, tensor<32xf64>, tensor<32xf64>, tensor<32xf64>, tensor<32xf64>, tensor<32xf64>
}
// CHECK-LABEL: tt.func @divide(
// CHECK: %[[ABS:.+]] = math.absf %arg3
// CHECK: %[[TINY:.+]] = arith.cmpf olt, %[[ABS]],
// CHECK: %[[SCALE:.+]] = arith.select %[[TINY]],
// CHECK: %[[DEN:.+]] = arith.mulf %arg3, %[[SCALE]]
// CHECK: %[[INV:.+]] = arith.divf {{.*}}, %[[DEN]]
// CHECK: %[[X:.+]] = arith.mulf %arg1, %[[SCALE]]
// CHECK: arith.mulf %[[X]], %[[INV]]
// CHECK: %[[Y:.+]] = arith.mulf %arg2, %[[SCALE]]
// CHECK: arith.mulf %[[Y]], %[[INV]]
// CHECK: %[[STRICT:.+]] = arith.divf %arg3, %arg1 :
// CHECK: arith.divf %arg1, %arg2 fastmath<arcp>
// CHECK-NEXT: arith.divf %arg1, %arg2 fastmath<arcp>
// CHECK-NEXT: tt.return {{.*}}, %[[STRICT]], {{.*}}, %[[STRICT]],
// OFF-LABEL: tt.func @divide(
// OFF-COUNT-6: arith.divf
// OFF-NEXT: tt.return
