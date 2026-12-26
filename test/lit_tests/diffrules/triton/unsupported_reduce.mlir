// REQUIRES: triton
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=product outfn=diff argTys=enzyme_dup retTys=enzyme_dup mode=ForwardMode" 2>&1 | FileCheck %s
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=square_left outfn=diff argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" 2>&1 | FileCheck %s --check-prefix=REV

// CHECK: autodiff supports single-input addf/maxnumf/minnumf reductions
// Product pullbacks are implemented in reverse mode only.
tt.func @product(%x: tensor<8xf32>) -> f32 {
  %s = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.mulf %a, %b : f32
    tt.reduce.return %v : f32
  }) : (tensor<8xf32>) -> f32
  tt.return %s : f32
}

// This is a mulf combiner but it does not multiply the two inputs.
// REV: reverse mode supports single-input addf/mulf/maxnumf/minnumf reductions
tt.func @square_left(%x: tensor<8xf32>) -> f32 {
  %s = "tt.reduce"(%x) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %v = arith.mulf %a, %a : f32
    tt.reduce.return %v : f32
  }) : (tensor<8xf32>) -> f32
  tt.return %s : f32
}
