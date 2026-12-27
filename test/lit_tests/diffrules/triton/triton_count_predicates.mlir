// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=count cuda-atomic-add=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=count" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/8xi1/8xi8/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=count cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.addf/arith.mulf/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=count cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/f32/f16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=count cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP

// A tied maximum counts binary flags. Preserve the FP32 flags for all
// other users. Reject wider integer values and inexact reductions.
// CHECK-LABEL: tt.func @count(
// CHECK: %[[BITS:.*]] = arith.extui %arg0 : tensor<8xi1> to tensor<8xi32>
// CHECK: %[[TOTAL:.*]] = "tt.reduce"(%[[BITS]])
// CHECK: arith.addi
// CHECK: tt.reduce.return
// CHECK-DAG: %[[SCALAR:.*]] = arith.uitofp %[[TOTAL]] : i32 to f32
// CHECK-DAG: %[[FLAGS:.*]] = arith.uitofp %arg0 : tensor<8xi1> to tensor<8xf32>
// CHECK: tt.return %[[SCALAR]], %[[FLAGS]]
// KEEP-LABEL: tt.func @count(
// KEEP-NOT: arith.extui
// KEEP: %[[FLOAT:.*]] = arith.uitofp
// KEEP: "tt.reduce"(%[[FLOAT]])
tt.func @count(%mask: tensor<8xi1>) -> (f32, tensor<8xf32>) {
  %flags = arith.uitofp %mask : tensor<8xi1> to tensor<8xf32>
  %sum = "tt.reduce"(%flags) <{axis = 0 : i32}> ({
  ^bb0(%x: f32, %y: f32):
    %v = arith.addf %x, %y : f32
    tt.reduce.return %v : f32
  }) : (tensor<8xf32>) -> f32
  tt.return %sum, %flags : f32, tensor<8xf32>
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rows cuda-atomic-add=true" | FileCheck %s --check-prefix=ROWS
// Earlier users prevent sinking the conversion. Count across the selected
// axis and convert the tensor result, leaving that earlier use in place.
// ROWS-LABEL: tt.func @rows(
// ROWS: %[[ORIG:.*]] = arith.uitofp
// ROWS: arith.addf %[[ORIG]],
// ROWS: %[[BITS:.*]] = arith.extui
// ROWS: %[[COUNT:.*]] = "tt.reduce"(%[[BITS]]) <{axis = 1
// ROWS: arith.uitofp %[[COUNT]] : tensor<4xi32> to tensor<4xf32>
tt.func @rows(%mask: tensor<4x8xi1>, %prev: tensor<4x8xf32>) -> (tensor<4xf32>, tensor<4x8xf32>) {
  %flags = arith.uitofp %mask : tensor<4x8xi1> to tensor<4x8xf32>
  %extra = arith.addf %flags, %prev : tensor<4x8xf32>
  %sum = "tt.reduce"(%flags) <{axis = 1 : i32}> ({
  ^bb0(%x: f32, %y: f32):
    %v = arith.addf %x, %y : f32
    tt.reduce.return %v : f32
  }) : (tensor<4x8xf32>) -> tensor<4xf32>
  tt.return %sum, %extra : tensor<4xf32>, tensor<4x8xf32>
}
