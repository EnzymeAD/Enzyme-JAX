// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=interleave outfn=rev argTys=enzyme_active,enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=JOIN
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=interleave outfn=rev argTys=enzyme_const,enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=RIGHT
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=first outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=FIRST
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=repeat outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=BOTH

tt.func @interleave(%x: tensor<8xf32>, %y: tensor<8xf32>) -> tensor<8x2xf32> {
  %v = tt.join %x, %y : tensor<8xf32> -> tensor<8x2xf32>
  tt.return %v : tensor<8x2xf32>
}

tt.func @first(%x: tensor<8x2xf32>) -> tensor<8xf32> {
  %a, %b = tt.split %x : tensor<8x2xf32> -> tensor<8xf32>
  tt.return %a : tensor<8xf32>
}

tt.func @repeat(%x: tensor<8xf32>) -> tensor<8x2xf32> {
  %v = tt.join %x, %x : tensor<8xf32> -> tensor<8x2xf32>
  tt.return %v : tensor<8x2xf32>
}

// JOIN-LABEL: tt.func private @rev(
// JOIN: %[[A:.*]], %[[B:.*]] = tt.split %arg2
// JOIN-NEXT: tt.return %[[A]], %[[B]]

// RIGHT-LABEL: tt.func private @rev(
// RIGHT: %{{.*}}, %[[B:.*]] = tt.split %arg2
// RIGHT-NEXT: tt.return %[[B]] :

// FIRST-LABEL: tt.func private @rev(
// FIRST: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<8xf32>
// FIRST: %[[PAIR:.*]] = tt.join %arg1, %[[ZERO]]
// FIRST-NEXT: tt.return %[[PAIR]]

// BOTH-LABEL: tt.func private @rev(
// BOTH: %[[A:.*]], %[[B:.*]] = tt.split %arg1
// BOTH: %[[SUM:.*]] = arith.addf %[[A]], %[[B]]
// BOTH-NEXT: tt.return %[[SUM]]

// Pointer tensors carry addresses through the primal sweep. Permute their
// shadows identically and apply the seed to the resulting addresses.
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=packed outfn=rev argTys=enzyme_dup retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=PTR
// PTR-LABEL: tt.func private @rev(
// PTR: %[[A:.*]], %[[B:.*]] = tt.split %arg1
// PTR-NEXT: %[[PACK:.*]] = tt.join %[[B]], %[[A]]
// PTR-NEXT: tt.atomic_rmw fadd, relaxed, gpu, %[[PACK]], %arg2
tt.func @packed(%x: tensor<8x2x!tt.ptr<f32>>) -> tensor<8x2xf32> {
  %a, %b = tt.split %x : tensor<8x2x!tt.ptr<f32>> -> tensor<8x!tt.ptr<f32>>
  %p = tt.join %b, %a : tensor<8x!tt.ptr<f32>> -> tensor<8x2x!tt.ptr<f32>>
  %v = tt.load %p : tensor<8x2x!tt.ptr<f32>>
  tt.return %v : tensor<8x2xf32>
}

// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=mixed outfn=rev argTys=enzyme_const,enzyme_dup retTys=enzyme_active mode=ReverseModeCombined" 2>&1 | FileCheck %s --check-prefix=MIXED
// MIXED: cannot join active and inactive pointer tensors
tt.func @mixed(%x: tensor<8x!tt.ptr<f32>>, %y: tensor<8x!tt.ptr<f32>>) -> tensor<8x2xf32> {
  %p = tt.join %x, %y : tensor<8x!tt.ptr<f32>> -> tensor<8x2x!tt.ptr<f32>>
  %v = tt.load %p : tensor<8x2x!tt.ptr<f32>>
  tt.return %v : tensor<8x2xf32>
}
