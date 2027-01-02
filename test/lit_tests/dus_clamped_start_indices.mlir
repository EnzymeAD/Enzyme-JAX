// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=noop_slice;dus_pad<2>;dus_to_concat;slice_dus_to_concat;dus_slice_simplify;slice_of_dynamic_update;dus_concat;dus_dus_concat;dusdus_to_duspad;dusdus_to_dusextend;dus_dynamic_slice_simplify;dus_dus;dynamic_update_to_concat;dynamic_update_slice_elim" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s

// Out-of-range constant start indices in StableHLO dynamic_update_slice and
// dynamic_slice clamp to [0, dimSize - sliceSize] (using unsigned interpretation
// for ui* index types).

// dus_to_concat: start = -2 clamps to 0, start = 10 on dim 6 with update 2 clamps to 4.
func.func @dus_to_concat_clamped(%base: tensor<6xf32>, %u: tensor<2xf32>) -> (tensor<6xf32>, tensor<6xf32>) {
  %c_neg = stablehlo.constant dense<-2> : tensor<i32>
  %c_big = stablehlo.constant dense<10> : tensor<i32>
  %0 = stablehlo.dynamic_update_slice %base, %u, %c_neg : (tensor<6xf32>, tensor<2xf32>, tensor<i32>) -> tensor<6xf32>
  %1 = stablehlo.dynamic_update_slice %base, %u, %c_big : (tensor<6xf32>, tensor<2xf32>, tensor<i32>) -> tensor<6xf32>
  return %0, %1 : tensor<6xf32>, tensor<6xf32>
}

// CHECK-LABEL: func.func @dus_to_concat_clamped
// CHECK: %[[S0:.+]] = stablehlo.slice %arg0 [2:6] : (tensor<6xf32>) -> tensor<4xf32>
// CHECK: %[[C0:.+]] = stablehlo.concatenate %arg1, %[[S0]], dim = 0 : (tensor<2xf32>, tensor<4xf32>) -> tensor<6xf32>
// CHECK: %[[S1:.+]] = stablehlo.slice %arg0 [0:4] : (tensor<6xf32>) -> tensor<4xf32>
// CHECK: %[[C1:.+]] = stablehlo.concatenate %[[S1]], %arg1, dim = 0 : (tensor<4xf32>, tensor<2xf32>) -> tensor<6xf32>
// CHECK: return %[[C0]], %[[C1]]

// -----

// slice_of_dynamic_update with unsigned ui32 start = 4294967295 (0xffffffff):
// must clamp to 6 - 2 = 4 (NOT signed -1 -> 0). 2D partial update keeps
// dus_to_concat out of the way so slice_of_dynamic_update / dus_slice_simplify fire.
func.func @slice_of_dus_unsigned_start(%base: tensor<6x4xf32>, %u: tensor<2x2xf32>) -> (tensor<2x2xf32>, tensor<2x2xf32>) {
  %c_umax = stablehlo.constant dense<4294967295> : tensor<ui32>
  %c0 = stablehlo.constant dense<0> : tensor<ui32>
  %d = stablehlo.dynamic_update_slice %base, %u, %c_umax, %c0 : (tensor<6x4xf32>, tensor<2x2xf32>, tensor<ui32>, tensor<ui32>) -> tensor<6x4xf32>
  %s_lo = stablehlo.slice %d [0:2, 0:2] : (tensor<6x4xf32>) -> tensor<2x2xf32>
  %s_hi = stablehlo.slice %d [4:6, 0:2] : (tensor<6x4xf32>) -> tensor<2x2xf32>
  return %s_lo, %s_hi : tensor<2x2xf32>, tensor<2x2xf32>
}

// CHECK-LABEL: func.func @slice_of_dus_unsigned_start
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: %[[LO:.+]] = stablehlo.slice %arg0 [0:2, 0:2] : (tensor<6x4xf32>) -> tensor<2x2xf32>
// CHECK: return %[[LO]], %arg1

// -----

// slice_dus_to_concat: 2D update (2x2) with oversized start = (10, 0) clamps to
// ([4:6], [0:2]); slice [3:6, 0:2] splits into base[3:4, 0:2] and u.
func.func @slice_dus_to_concat_clamped(%base: tensor<6x4xf32>, %u: tensor<2x2xf32>) -> tensor<3x2xf32> {
  %c_big = stablehlo.constant dense<10> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %d = stablehlo.dynamic_update_slice %base, %u, %c_big, %c0 : (tensor<6x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
  %s = stablehlo.slice %d [3:6, 0:2] : (tensor<6x4xf32>) -> tensor<3x2xf32>
  return %s : tensor<3x2xf32>
}

// CHECK-LABEL: func.func @slice_dus_to_concat_clamped
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: %[[B:.+]] = stablehlo.slice %arg0 [3:4, 0:2] : (tensor<6x4xf32>) -> tensor<1x2xf32>
// CHECK: %[[R:.+]] = stablehlo.concatenate %[[B]], %arg1, dim = 0 : (tensor<1x2xf32>, tensor<2x2xf32>) -> tensor<3x2xf32>
// CHECK: return %[[R]]

// -----

// dus_concat: oversized start = 10 on dim 0 (size 6, update 2) clamps to 4,
// falling entirely within the second concat operand [3:6] at local offset 1.
func.func @dus_concat_clamped(%a: tensor<3x4xf32>, %b: tensor<3x4xf32>, %u: tensor<2x2xf32>, %dyn: tensor<i32>) -> tensor<6x4xf32> {
  %cat = stablehlo.concatenate %a, %b, dim = 0 : (tensor<3x4xf32>, tensor<3x4xf32>) -> tensor<6x4xf32>
  %c10 = stablehlo.constant dense<10> : tensor<i32>
  %d = stablehlo.dynamic_update_slice %cat, %u, %c10, %dyn : (tensor<6x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
  return %d : tensor<6x4xf32>
}

// CHECK-LABEL: func.func @dus_concat_clamped
// CHECK: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i32>
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg1, %arg2, %[[C1]], %arg3 : (tensor<3x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<3x4xf32>
// CHECK: %[[R:.+]] = stablehlo.concatenate %arg0, %[[D]], dim = 0 : (tensor<3x4xf32>, tensor<3x4xf32>) -> tensor<6x4xf32>
// CHECK: return %[[R]]

// -----

// dus_pad: oversized start = 10 on dim 0 (size 6, update 2) clamps to 4,
// which lies inside the padded data region [2:6] at inner offset 2.
func.func @dus_pad_clamped(%a: tensor<4x4xf32>, %u: tensor<2x2xf32>) -> tensor<6x4xf32> {
  %z = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %p = stablehlo.pad %a, %z, low = [2, 0], high = [0, 0], interior = [0, 0] : (tensor<4x4xf32>, tensor<f32>) -> tensor<6x4xf32>
  %c10 = stablehlo.constant dense<10> : tensor<i32>
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %d = stablehlo.dynamic_update_slice %p, %u, %c10, %c0 : (tensor<6x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
  return %d : tensor<6x4xf32>
}

// CHECK-LABEL: func.func @dus_pad_clamped
// CHECK: %[[CAT0:.+]] = stablehlo.concatenate %{{.+}}, %arg1, dim = 0 : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
// CHECK: %[[CAT1:.+]] = stablehlo.concatenate %[[CAT0]], %{{.+}}, dim = 1 : (tensor<4x2xf32>, tensor<4x2xf32>) -> tensor<4x4xf32>
// CHECK: %[[P:.+]] = stablehlo.pad %[[CAT1]], %{{.+}}, low = [2, 0], high = [0, 0], interior = [0, 0] : (tensor<4x4xf32>, tensor<f32>) -> tensor<6x4xf32>
// CHECK: return %[[P]]

// -----

// dus_dus_concat: negative start = -3 clamps to 0, adjacent to start = 2.
func.func @dus_dus_concat_clamped(%base: tensor<6x4xf32>, %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>, %dyn: tensor<i32>) -> tensor<6x4xf32> {
  %c_neg = stablehlo.constant dense<-3> : tensor<i32>
  %c2 = stablehlo.constant dense<2> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c_neg, %dyn : (tensor<6x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c2, %dyn : (tensor<6x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
  return %d2 : tensor<6x4xf32>
}

// CHECK-LABEL: func.func @dus_dus_concat_clamped
// CHECK: %[[CAT:.+]] = stablehlo.concatenate %arg1, %arg2, dim = 0 : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %[[CAT]], %{{.+}}, %arg3 : (tensor<6x4xf32>, tensor<4x2xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
// CHECK: return %[[D]]

// -----

// dus_dynamic_slice_simplify: start = 10 on dim 6 with update 2 clamps to 4,
// while ds start = 9 with slice size 3 clamps to 3 (partial overlap [4:6] in [3:6]).
func.func @dus_ds_clamped_overlap(%u: tensor<2x2xf32>, %dyn: tensor<i32>) -> tensor<3x2xf32> {
  %cst = stablehlo.constant dense<2.000000e+00> : tensor<6x4xf32>
  %c10 = stablehlo.constant dense<10> : tensor<i32>
  %c9 = stablehlo.constant dense<9> : tensor<i32>
  %d = stablehlo.dynamic_update_slice %cst, %u, %c10, %dyn : (tensor<6x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
  %r = stablehlo.dynamic_slice %d, %c9, %dyn, sizes = [3, 2] : (tensor<6x4xf32>, tensor<i32>, tensor<i32>) -> tensor<3x2xf32>
  return %r : tensor<3x2xf32>
}

// CHECK-LABEL: func.func @dus_ds_clamped_overlap
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK-NOT: stablehlo.dynamic_slice
// CHECK: %[[P:.+]] = stablehlo.pad %arg0, %{{.+}}, low = [1, 0], high = [0, 0], interior = [0, 0] : (tensor<2x2xf32>, tensor<f32>) -> tensor<3x2xf32>
// CHECK: return %[[P]]

// -----

// dus_dynamic_slice_simplify (no overlap): dus start = 10 clamps to 4 ([4:6]),
// ds start = -3 clamps to 0 ([0:2]) -> disjoint, returns base slice.
func.func @dus_ds_clamped_no_overlap(%base: tensor<6x4xf32>, %u: tensor<2x2xf32>, %dyn: tensor<i32>) -> tensor<2x2xf32> {
  %c10 = stablehlo.constant dense<10> : tensor<i32>
  %c_neg = stablehlo.constant dense<-3> : tensor<i32>
  %d = stablehlo.dynamic_update_slice %base, %u, %c10, %dyn : (tensor<6x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
  %r = stablehlo.dynamic_slice %d, %c_neg, %dyn, sizes = [2, 2] : (tensor<6x4xf32>, tensor<i32>, tensor<i32>) -> tensor<2x2xf32>
  return %r : tensor<2x2xf32>
}

// CHECK-LABEL: func.func @dus_ds_clamped_no_overlap
// CHECK-NOT: stablehlo.dynamic_update_slice
// CHECK: %[[R:.+]] = stablehlo.dynamic_slice %arg0, %{{.+}}, %arg2, sizes = [2, 2]
// CHECK: return %[[R]]

// -----

// dus_dus: outer DUS with oversized start = 10 clamps to 4 ([4:6]), completely
// overwriting inner DUS at 4 ([4:6]).
func.func @dus_dus_clamped_overwrite(%base: tensor<6x4xf32>, %u1: tensor<2x2xf32>, %u2: tensor<2x2xf32>, %dyn: tensor<i32>) -> tensor<6x4xf32> {
  %c4 = stablehlo.constant dense<4> : tensor<i32>
  %c10 = stablehlo.constant dense<10> : tensor<i32>
  %d1 = stablehlo.dynamic_update_slice %base, %u1, %c4, %dyn : (tensor<6x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
  %d2 = stablehlo.dynamic_update_slice %d1, %u2, %c10, %dyn : (tensor<6x4xf32>, tensor<2x2xf32>, tensor<i32>, tensor<i32>) -> tensor<6x4xf32>
  return %d2 : tensor<6x4xf32>
}

// CHECK-LABEL: func.func @dus_dus_clamped_overwrite(
// CHECK-SAME: ) -> tensor<6x4xf32> {
// CHECK-NOT: %arg1
// CHECK: %[[D:.+]] = stablehlo.dynamic_update_slice %arg0, %arg2, %{{.+}}, %arg3
// CHECK: return %[[D]]

// -----

// dynamic_update_slice_elim: full-size update with negative / oversized starts
// clamps to 0 and replaces with the update directly.
func.func @dus_elim_clamped(%base: tensor<4x6xf32>, %u: tensor<4x6xf32>) -> tensor<4x6xf32> {
  %c_neg = stablehlo.constant dense<-3> : tensor<i32>
  %c_big = stablehlo.constant dense<99> : tensor<i32>
  %d = stablehlo.dynamic_update_slice %base, %u, %c_neg, %c_big : (tensor<4x6xf32>, tensor<4x6xf32>, tensor<i32>, tensor<i32>) -> tensor<4x6xf32>
  return %d : tensor<4x6xf32>
}

// CHECK-LABEL: func.func @dus_elim_clamped
// CHECK-NEXT: return %arg1 : tensor<4x6xf32>
