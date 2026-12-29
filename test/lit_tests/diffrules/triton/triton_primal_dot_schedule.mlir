// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s
// RUN: sed 's/%%a, %%b, %%carry/%%da, %%b, %%carry/' %s | enzymexlamlir-opt --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%a, %%b, %%carry/%%a, %%b, %%first/' %s | enzymexlamlir-opt --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%a, %%b, %%carry/%%a, %%b, %%tangent/' %s | enzymexlamlir-opt --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP

// Only move the independent primal product. In particular the two
// tangent products stay chained in the original accumulation order.
// CHECK-LABEL: tt.func @dots(
// CHECK: scf.for
// CHECK: %[[P:.*]] = tt.dot %arg0, %arg1,
// CHECK-NEXT: %[[T:.*]] = tt.dot %arg2, %arg1,
// CHECK-NEXT: %[[D:.*]] = tt.dot %arg0, %arg3, %[[T]]
// CHECK-NEXT: scf.yield %[[P]], %[[D]]
// KEEP-LABEL: tt.func @dots(
// KEEP: scf.for
// KEEP: %[[T:.*]] = tt.dot %arg2, %arg1,
// KEEP-NEXT: %[[D:.*]] = tt.dot %arg0, %arg3, %[[T]]
// KEEP-NEXT: %[[P:.*]] = tt.dot
// KEEP-NEXT: scf.yield %[[P]], %[[D]]
tt.func @dots(%a: tensor<16x16xbf16>, %b: tensor<16x16xbf16>,
              %da: tensor<16x16xbf16>, %db: tensor<16x16xbf16>, %n: i32)
    -> (tensor<16x16xf32>, tensor<16x16xf32>) {
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %tiles:2 = scf.for %i = %c0 to %n step %c1 iter_args(%carry = %zero, %grad = %zero) -> (tensor<16x16xf32>, tensor<16x16xf32>) : i32 {
    %first = tt.dot %da, %b, %grad : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
    %tangent = tt.dot %a, %db, %first : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
    %primal = tt.dot %a, %b, %carry : tensor<16x16xbf16> * tensor<16x16xbf16> -> tensor<16x16xf32>
    scf.yield %primal, %tangent : tensor<16x16xf32>, tensor<16x16xf32>
  }
  tt.return %tiles#0, %tiles#1 : tensor<16x16xf32>, tensor<16x16xf32>
}
