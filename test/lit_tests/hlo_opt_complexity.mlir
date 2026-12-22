// RUN: enzymexlamlir-opt --enzyme-hlo-opt %s | FileCheck %s

// Regression tests for polynomial-time guards in EnzymeHLOOpt.

// 1. lanesReadBySlices: 30-level add diamond feeding a slice must terminate quickly.
// CHECK-LABEL: func.func @lanes_read_by_slices_diamond(
// CHECK:         stablehlo.slice
func.func @lanes_read_by_slices_diamond(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<2xf32> {
  %c0 = stablehlo.constant dense<0.0> : tensor<f32>
  %p = stablehlo.pad %arg0, %c0, low = [0], high = [0], interior = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<4xf32>
  %0 = stablehlo.add %p, %arg1 : tensor<4xf32>
  %1 = stablehlo.add %0, %0 : tensor<4xf32>
  %2 = stablehlo.add %1, %1 : tensor<4xf32>
  %3 = stablehlo.add %2, %2 : tensor<4xf32>
  %4 = stablehlo.add %3, %3 : tensor<4xf32>
  %5 = stablehlo.add %4, %4 : tensor<4xf32>
  %6 = stablehlo.add %5, %5 : tensor<4xf32>
  %7 = stablehlo.add %6, %6 : tensor<4xf32>
  %8 = stablehlo.add %7, %7 : tensor<4xf32>
  %9 = stablehlo.add %8, %8 : tensor<4xf32>
  %10 = stablehlo.add %9, %9 : tensor<4xf32>
  %11 = stablehlo.add %10, %10 : tensor<4xf32>
  %12 = stablehlo.add %11, %11 : tensor<4xf32>
  %13 = stablehlo.add %12, %12 : tensor<4xf32>
  %14 = stablehlo.add %13, %13 : tensor<4xf32>
  %15 = stablehlo.add %14, %14 : tensor<4xf32>
  %16 = stablehlo.add %15, %15 : tensor<4xf32>
  %17 = stablehlo.add %16, %16 : tensor<4xf32>
  %18 = stablehlo.add %17, %17 : tensor<4xf32>
  %19 = stablehlo.add %18, %18 : tensor<4xf32>
  %20 = stablehlo.add %19, %19 : tensor<4xf32>
  %21 = stablehlo.add %20, %20 : tensor<4xf32>
  %22 = stablehlo.add %21, %21 : tensor<4xf32>
  %23 = stablehlo.add %22, %22 : tensor<4xf32>
  %24 = stablehlo.add %23, %23 : tensor<4xf32>
  %25 = stablehlo.add %24, %24 : tensor<4xf32>
  %26 = stablehlo.add %25, %25 : tensor<4xf32>
  %27 = stablehlo.add %26, %26 : tensor<4xf32>
  %28 = stablehlo.add %27, %27 : tensor<4xf32>
  %29 = stablehlo.add %28, %28 : tensor<4xf32>
  %s = stablehlo.slice %29 [0:2] : (tensor<4xf32>) -> tensor<2xf32>
  return %s : tensor<2xf32>
}

// 2. ConcatFuse: 12-level concatenate diamond (4096 flattened operands > 1024 cap)
// must not explode IR or hang.
// CHECK-LABEL: func.func @concat_fuse_diamond(
// CHECK:         return %{{.+}} : tensor<4096xf32>
func.func @concat_fuse_diamond(%arg0: tensor<1xf32>) -> tensor<4096xf32> {
  %0 = stablehlo.concatenate %arg0, %arg0, dim = 0 : (tensor<1xf32>, tensor<1xf32>) -> tensor<2xf32>
  %1 = stablehlo.concatenate %0, %0, dim = 0 : (tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>
  %2 = stablehlo.concatenate %1, %1, dim = 0 : (tensor<4xf32>, tensor<4xf32>) -> tensor<8xf32>
  %3 = stablehlo.concatenate %2, %2, dim = 0 : (tensor<8xf32>, tensor<8xf32>) -> tensor<16xf32>
  %4 = stablehlo.concatenate %3, %3, dim = 0 : (tensor<16xf32>, tensor<16xf32>) -> tensor<32xf32>
  %5 = stablehlo.concatenate %4, %4, dim = 0 : (tensor<32xf32>, tensor<32xf32>) -> tensor<64xf32>
  %6 = stablehlo.concatenate %5, %5, dim = 0 : (tensor<64xf32>, tensor<64xf32>) -> tensor<128xf32>
  %7 = stablehlo.concatenate %6, %6, dim = 0 : (tensor<128xf32>, tensor<128xf32>) -> tensor<256xf32>
  %8 = stablehlo.concatenate %7, %7, dim = 0 : (tensor<256xf32>, tensor<256xf32>) -> tensor<512xf32>
  %9 = stablehlo.concatenate %8, %8, dim = 0 : (tensor<512xf32>, tensor<512xf32>) -> tensor<1024xf32>
  %10 = stablehlo.concatenate %9, %9, dim = 0 : (tensor<1024xf32>, tensor<1024xf32>) -> tensor<2048xf32>
  %11 = stablehlo.concatenate %10, %10, dim = 0 : (tensor<2048xf32>, tensor<2048xf32>) -> tensor<4096xf32>
  return %11 : tensor<4096xf32>
}

// 3a. is_broadcastable_compare: 30-level and diamond feeding broadcast_in_dim.
// CHECK-LABEL: func.func @broadcast_compare_diamond(
// CHECK:         return %{{.+}} : tensor<4x2xi1>
func.func @broadcast_compare_diamond(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>) -> tensor<4x2xi1> {
  %c = stablehlo.compare LT, %arg0, %arg1 : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
  %0 = stablehlo.and %c, %c : tensor<4xi1>
  %1 = stablehlo.and %0, %0 : tensor<4xi1>
  %2 = stablehlo.and %1, %1 : tensor<4xi1>
  %3 = stablehlo.and %2, %2 : tensor<4xi1>
  %4 = stablehlo.and %3, %3 : tensor<4xi1>
  %5 = stablehlo.and %4, %4 : tensor<4xi1>
  %6 = stablehlo.and %5, %5 : tensor<4xi1>
  %7 = stablehlo.and %6, %6 : tensor<4xi1>
  %8 = stablehlo.and %7, %7 : tensor<4xi1>
  %9 = stablehlo.and %8, %8 : tensor<4xi1>
  %10 = stablehlo.and %9, %9 : tensor<4xi1>
  %11 = stablehlo.and %10, %10 : tensor<4xi1>
  %12 = stablehlo.and %11, %11 : tensor<4xi1>
  %13 = stablehlo.and %12, %12 : tensor<4xi1>
  %14 = stablehlo.and %13, %13 : tensor<4xi1>
  %15 = stablehlo.and %14, %14 : tensor<4xi1>
  %16 = stablehlo.and %15, %15 : tensor<4xi1>
  %17 = stablehlo.and %16, %16 : tensor<4xi1>
  %18 = stablehlo.and %17, %17 : tensor<4xi1>
  %19 = stablehlo.and %18, %18 : tensor<4xi1>
  %20 = stablehlo.and %19, %19 : tensor<4xi1>
  %21 = stablehlo.and %20, %20 : tensor<4xi1>
  %22 = stablehlo.and %21, %21 : tensor<4xi1>
  %23 = stablehlo.and %22, %22 : tensor<4xi1>
  %24 = stablehlo.and %23, %23 : tensor<4xi1>
  %25 = stablehlo.and %24, %24 : tensor<4xi1>
  %26 = stablehlo.and %25, %25 : tensor<4xi1>
  %27 = stablehlo.and %26, %26 : tensor<4xi1>
  %28 = stablehlo.and %27, %27 : tensor<4xi1>
  %29 = stablehlo.and %28, %28 : tensor<4xi1>
  %b = stablehlo.broadcast_in_dim %29, dims = [0] : (tensor<4xi1>) -> tensor<4x2xi1>
  return %b : tensor<4x2xi1>
}

// 3b. BroadcastCompare: multi-use compare is not duplicated (and constant-folds).
// CHECK-LABEL: func.func @broadcast_compare_multi_use(
// CHECK-NEXT:    %[[C0:.+]] = stablehlo.constant dense<[true, true, false, false]> : tensor<4xi1>
// CHECK-NEXT:    %[[C1:.+]] = stablehlo.constant dense<{{\[\[true, true\], \[true, true\], \[false, false\], \[false, false\]\]}}> : tensor<4x2xi1>
// CHECK-NEXT:    return %[[C0]], %[[C1]] : tensor<4xi1>, tensor<4x2xi1>
func.func @broadcast_compare_multi_use() -> (tensor<4xi1>, tensor<4x2xi1>) {
  %i = stablehlo.iota dim = 0 : tensor<4xi32>
  %c2 = stablehlo.constant dense<2> : tensor<4xi32>
  %cmp = stablehlo.compare LT, %i, %c2 : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi1>
  %b = stablehlo.broadcast_in_dim %cmp, dims = [0] : (tensor<4xi1>) -> tensor<4x2xi1>
  return %cmp, %b : tensor<4xi1>, tensor<4x2xi1>
}

// 4. UnaryPadPush: multi-use pad is not duplicated across unary ops.
// CHECK-LABEL: func.func @unary_pad_push_multi_use(
// CHECK:         %[[PAD:.+]] = stablehlo.pad
// CHECK:         stablehlo.exponential %[[PAD]]
// CHECK:         stablehlo.negate %[[PAD]]
// CHECK-NOT:     stablehlo.pad
func.func @unary_pad_push_multi_use(%arg0: tensor<4xf32>) -> (tensor<6xf32>, tensor<6xf32>) {
  %c0 = stablehlo.constant dense<0.0> : tensor<f32>
  %p = stablehlo.pad %arg0, %c0, low = [1], high = [1], interior = [0] : (tensor<4xf32>, tensor<f32>) -> tensor<6xf32>
  %e = stablehlo.exponential %p : tensor<6xf32>
  %n = stablehlo.negate %p : tensor<6xf32>
  return %e, %n : tensor<6xf32>, tensor<6xf32>
}

// 5. ConcatPushBinop: multi-use binops are not duplicated out of concatenate.
// CHECK-LABEL: func.func @concat_push_binop_multi_use(
// CHECK:         %[[A0:.+]] = stablehlo.add %arg0, %arg1
// CHECK:         %[[A1:.+]] = stablehlo.add %arg2, %arg3
// CHECK:         stablehlo.concatenate %[[A0]], %[[A1]]
func.func @concat_push_binop_multi_use(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>, %arg3: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>, tensor<4xf32>) {
  %a0 = stablehlo.add %arg0, %arg1 : tensor<2xf32>
  %a1 = stablehlo.add %arg2, %arg3 : tensor<2xf32>
  %cat = stablehlo.concatenate %a0, %a1, dim = 0 : (tensor<2xf32>, tensor<2xf32>) -> tensor<4xf32>
  return %a0, %a1, %cat : tensor<2xf32>, tensor<2xf32>, tensor<4xf32>
}

// 6. WhileIdempotentDUS: diamond of dynamic_update_slice inside while loop
// must terminate instantaneously.
// CHECK-LABEL: func.func @while_idempotent_dus_diamond(
// CHECK:         stablehlo.while
func.func @while_idempotent_dus_diamond(%arg0: tensor<8xf32>, %arg1: tensor<1xf32>) -> tensor<8xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %res:2 = stablehlo.while(%iterArg = %c0, %iterArg_0 = %arg0) : tensor<i32>, tensor<8xf32>
  cond {
    %cond = stablehlo.compare LT, %iterArg, %c4 : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %cond : tensor<i1>
  } do {
    %next = stablehlo.add %iterArg, %c1 : tensor<i32>
    %d0 = stablehlo.dynamic_update_slice %iterArg_0, %arg1, %iterArg : (tensor<8xf32>, tensor<1xf32>, tensor<i32>) -> tensor<8xf32>
    %d1 = stablehlo.dynamic_update_slice %d0, %arg1, %c0 : (tensor<8xf32>, tensor<1xf32>, tensor<i32>) -> tensor<8xf32>
    %d2 = stablehlo.dynamic_update_slice %d1, %arg1, %c1 : (tensor<8xf32>, tensor<1xf32>, tensor<i32>) -> tensor<8xf32>
    stablehlo.return %next, %d2 : tensor<i32>, tensor<8xf32>
  }
  return %res#1 : tensor<8xf32>
}
