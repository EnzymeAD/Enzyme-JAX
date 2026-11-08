// RUN: enzymexlamlir-opt --convert-main-to-distributed-function="dump-value-axes=true" -split-input-file -o /dev/null %s 2>&1 | FileCheck %s

// In both cases the concatenate's operands share their row axis, but %small's
// rows are %x's dim 0 and %large's rows are %x's dim 1 (through the
// transpose). The concatenate visits last, with both edges ready, and %small's
// producer comes first in the block, so the edge order alone would merge
// %small first and break %large.

// A conflict between a small and a large operand breaks the small one.
module @break_smaller_operand {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main(
      %x: tensor<8x8x64xf32>)
      -> tensor<8x72xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %small = stablehlo.reduce(%x init: %zero) applies stablehlo.add across dimensions = [2] : (tensor<8x8x64xf32>, tensor<f32>) -> tensor<8x8xf32>
    %xt = stablehlo.transpose %x, dims = [1, 0, 2] : (tensor<8x8x64xf32>) -> tensor<8x8x64xf32>
    %large = stablehlo.reduce(%xt init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<8x8x64xf32>, tensor<f32>) -> tensor<8x64xf32>
    %out = stablehlo.concatenate %small, %large, dim = 1 : (tensor<8x8xf32>, tensor<8x64xf32>) -> tensor<8x72xf32>
    return %out : tensor<8x72xf32>
  }
}

// CHECK-LABEL: ===== Logical Axes per Value =====
// CHECK: %arg0 : {{\[}}[[DIM0:a[0-9]+]]{{[^ ]*}} {{\[}}[[DIM1:a[0-9]+]]{{[](]}}
// CHECK: %0 : {{\[}}[[DIM0]]{{[](]}}
// CHECK: %2 : {{\[}}[[DIM1]]{{[](]}}
// CHECK: %3 : {{\[}}[[DIM1]]{{[](]}}

// -----

// The same with the concatenate's operands swapped: operand order doesn't
// change which tensor breaks.
module @break_smaller_operand_swapped {
  distributed.PhysicalMesh @physical_mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main(
      %x: tensor<8x8x64xf32>)
      -> tensor<8x72xf32> {
    %zero = stablehlo.constant dense<0.0> : tensor<f32>
    %small = stablehlo.reduce(%x init: %zero) applies stablehlo.add across dimensions = [2] : (tensor<8x8x64xf32>, tensor<f32>) -> tensor<8x8xf32>
    %xt = stablehlo.transpose %x, dims = [1, 0, 2] : (tensor<8x8x64xf32>) -> tensor<8x8x64xf32>
    %large = stablehlo.reduce(%xt init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<8x8x64xf32>, tensor<f32>) -> tensor<8x64xf32>
    %out = stablehlo.concatenate %large, %small, dim = 1 : (tensor<8x64xf32>, tensor<8x8xf32>) -> tensor<8x72xf32>
    return %out : tensor<8x72xf32>
  }
}

// CHECK-LABEL: ===== Logical Axes per Value =====
// CHECK: %arg0 : {{\[}}[[DIM0:a[0-9]+]]{{[^ ]*}} {{\[}}[[DIM1:a[0-9]+]]{{[](]}}
// CHECK: %0 : {{\[}}[[DIM0]]{{[](]}}
// CHECK: %2 : {{\[}}[[DIM1]]{{[](]}}
// CHECK: %3 : {{\[}}[[DIM1]]{{[](]}}
