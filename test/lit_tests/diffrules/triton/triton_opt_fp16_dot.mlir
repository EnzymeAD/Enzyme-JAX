// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=dot outfn=rev argTys=enzyme_active,enzyme_active,enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=rev allow-fp16-dot=true" --canonicalize | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=promoted" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=dot allow-fp16-dot=true" | FileCheck %s --check-prefix=KEEP
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="allow-fp16-dot=true" 2>&1 | FileCheck %s --check-prefix=ERROR

// ERROR: allow-fp16-dot requires a function name
tt.func @dot(%a: tensor<16x32xf16>, %b: tensor<32x64xf16>, %c: tensor<16x64xf32>) -> tensor<16x64xf32> {
  %d = tt.dot %a, %b, %c, inputPrecision = tf32 : tensor<16x32xf16> * tensor<32x64xf16> -> tensor<16x64xf32>
  tt.return %d : tensor<16x64xf32>
}
// CHECK-LABEL: tt.func private @rev(
// CHECK: arith.truncf {{.*}} : tensor<16x64xf32> to tensor<16x64xf16>
// CHECK: tt.dot {{.*}} : tensor<16x64xf16> * tensor<64x32xf16> -> tensor<16x32xf32>
// CHECK: tt.dot {{.*}} : tensor<32x16xf16> * tensor<16x64xf16> -> tensor<32x64xf32>

tt.func @promoted(%a: tensor<16x32xf16>, %b: tensor<32x64xf32>, %acc: tensor<16x64xf32>) -> tensor<16x64xf16> {
  %x = arith.extf %a : tensor<16x32xf16> to tensor<16x32xf32>
  %y = tt.dot %x, %b, %acc : tensor<16x32xf32> * tensor<32x64xf32> -> tensor<16x64xf32>
  %z = arith.truncf %y : tensor<16x64xf32> to tensor<16x64xf16>
  tt.return %z : tensor<16x64xf16>
}
// KEEP-LABEL: tt.func @promoted(
// KEEP: tt.dot {{.*}} : tensor<16x32xf32> * tensor<32x64xf32> -> tensor<16x64xf32>

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=shared_dot allow-fp16-dot=true" | FileCheck %s --check-prefix=SHARED
// The FP32 sum observes the same dot that feeds the FP16 result.
tt.func @shared_dot(%a: tensor<16x32xf16>, %b: tensor<32x64xf32>, %acc: tensor<16x64xf32>) -> (tensor<16x64xf16>, tensor<16x64xf32>) {
  %x = arith.extf %a : tensor<16x32xf16> to tensor<16x32xf32>
  %y = tt.dot %x, %b, %acc : tensor<16x32xf32> * tensor<32x64xf32> -> tensor<16x64xf32>
  %sum = arith.addf %y, %acc : tensor<16x64xf32>
  %z = arith.truncf %y : tensor<16x64xf32> to tensor<16x64xf16>
  tt.return %z, %sum : tensor<16x64xf16>, tensor<16x64xf32>
}
// SHARED-LABEL: tt.func @shared_dot(
// SHARED: %[[DOT:.*]] = tt.dot {{.*}} : tensor<16x32xf32> * tensor<32x64xf32> -> tensor<16x64xf32>
// SHARED: arith.addf %[[DOT]],
// SHARED: arith.truncf %[[DOT]] :
