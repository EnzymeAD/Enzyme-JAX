// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=prefix outfn=suffix_adj argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=SUFFIX
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=suffix outfn=prefix_adj argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=PREFIX
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=unsupported outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" 2>&1 | FileCheck %s --check-prefix=ERROR

tt.func @prefix(%x: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %s = "tt.scan"(%x) <{axis = 1 : i32, reverse = false}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.addf %a, %b : f32
    tt.scan.return %v : f32
  }) : (tensor<4x8xf32>) -> tensor<4x8xf32>
  tt.return %s : tensor<4x8xf32>
}
// SUFFIX-LABEL: tt.func private @suffix_adj(
// SUFFIX: %[[SUM:.*]] = "tt.scan"(%arg1) <{axis = 1 : i32, reverse = true}>
// SUFFIX: arith.addf
// SUFFIX: tt.scan.return
// SUFFIX: tt.return %[[SUM]]

tt.func @suffix(%x: tensor<8xf32>) -> tensor<8xf32> {
  %s = "tt.scan"(%x) <{axis = 0 : i32, reverse = true}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.addf %a, %b : f32
    tt.scan.return %v : f32
  }) : (tensor<8xf32>) -> tensor<8xf32>
  tt.return %s : tensor<8xf32>
}
// PREFIX-LABEL: tt.func private @prefix_adj(
// PREFIX: %[[SUM:.*]] = "tt.scan"(%arg1) <{axis = 0 : i32, reverse = false}>
// PREFIX: tt.return %[[SUM]]

tt.func @unsupported(%x: tensor<8xf32>) -> tensor<8xf32> {
  %s = "tt.scan"(%x) <{axis = 0 : i32, reverse = false}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.maxnumf %a, %b : f32
    tt.scan.return %v : f32
  }) : (tensor<8xf32>) -> tensor<8xf32>
  tt.return %s : tensor<8xf32>
}
// ERROR: reverse autodiff supports single-input addf/mulf scans

// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=product outfn=product_adj argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=PROD
tt.func @product(%x: tensor<8xf32>) -> tensor<8xf32> {
  %s = "tt.scan"(%x) <{axis = 0 : i32, reverse = true}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.mulf %a, %b : f32
    tt.scan.return %v : f32
  }) : (tensor<8xf32>) -> tensor<8xf32>
  tt.return %s : tensor<8xf32>
}
// PROD-LABEL: tt.func private @product_adj(
// PROD: %[[ONE:.*]] = arith.constant dense<1.000000e+00>
// PROD: %[[BACK:.*]]:3 = "tt.scan"(%[[ONE]], %arg0, %arg1) <{axis = 0 : i32, reverse = false}>
// PROD: arith.addf
// PROD: tt.scan.return
// PROD: %[[FWD:.*]]:2 = "tt.scan"(%arg0, %[[ONE]]) <{axis = 0 : i32, reverse = true}>
// PROD: %[[GRAD:.*]] = arith.mulf %[[FWD]]#1, %[[BACK]]#2
// PROD: tt.return %[[GRAD]]
