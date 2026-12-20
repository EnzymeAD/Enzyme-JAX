// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt --canonicalize --enzyme-triton-opt | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt --enzyme-wrap="infn=broadcast outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt --canonicalize | FileCheck %s --check-prefix=REV
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="top_down=true max_iterations=8" | FileCheck %s --check-prefix=GREEDY
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="fold-expanded-sum=false" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=other_axis" | FileCheck %s --check-prefix=KEEP
// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="max_iterations=0" 2>&1 | FileCheck %s --check-prefix=LIMIT

// LIMIT: max_iterations must be positive or -1
// KEEP-LABEL: tt.func @sum(
// KEEP: "tt.reduce"
// GREEDY-LABEL: tt.func @sum(
// GREEDY-NEXT: tt.return %arg0
tt.func @sum(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = tt.expand_dims %x {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
  %b = "tt.reduce"(%a) <{axis = 1 : i32}> ({
  ^bb0(%l: f32, %r: f32):
    %sum = arith.addf %l, %r : f32
    tt.reduce.return %sum : f32
  }) : (tensor<4x1xf32>) -> tensor<4xf32>
  tt.return %b : tensor<4xf32>
}
// CHECK-LABEL: tt.func @sum(
// CHECK-NEXT: tt.return %arg0

tt.func @other_axis(%x: tensor<4xf32>) -> tensor<1xf32> {
  %a = tt.expand_dims %x {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
  %b = "tt.reduce"(%a) <{axis = 0 : i32}> ({
  ^bb0(%l: f32, %r: f32):
    %sum = arith.addf %l, %r : f32
    tt.reduce.return %sum : f32
  }) : (tensor<4x1xf32>) -> tensor<1xf32>
  tt.return %b : tensor<1xf32>
}
// CHECK-LABEL: tt.func @other_axis(
// CHECK: "tt.reduce"
// CHECK: tt.return

tt.func @broadcast(%x: tensor<4xf32>) -> tensor<4x8xf32> {
  %a = tt.expand_dims %x {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
  %b = tt.broadcast %a : tensor<4x1xf32> -> tensor<4x8xf32>
  tt.return %b : tensor<4x8xf32>
}
// REV-LABEL: tt.func private @rev(
// REV: %[[ROW:.*]] = "tt.reduce"
// REV-NOT: "tt.reduce"
// REV: tt.return %[[ROW]] : tensor<4xf32>

// A greedy driver on the enclosing module would fold the unrelated host add.
// GREEDY-LABEL: func.func @host(
// GREEDY: arith.addi
func.func @host(%x: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %result = arith.addi %x, %zero : i32
  return %result : i32
}
