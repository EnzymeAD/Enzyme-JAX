// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt="backend=tpu" | FileCheck %s --check-prefixes=COMMON,PADCAT,SELCAT
// RUN: enzymexlamlir-opt %s --enzyme-hlo-opt="backend=cuda" | FileCheck %s --check-prefixes=COMMON,PADSKIP,SELKEEP
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=add_pad_pad_to_concat(1);binop_pad_to_concat_add(1);binop_pad_to_concat_mul(1)" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefixes=COMMON,PADSKIP

// Minor-dimension add(pad, pad) concatenates on TPU and stays add(pad, pad) on
// GPU / skipMinorDim=1 (both AddPadPadToConcat and BinopPadToConcat<AddOp>
// respect skipMinorDim).

// COMMON-LABEL: func.func @add_pad_pad_minor_dim
// COMMON-SAME: (%[[LHS:.+]]: tensor<4x2xf32>, %[[RHS:.+]]: tensor<4x2xf32>)
// PADCAT-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[LHS]], %[[RHS]], dim = 1
// PADCAT-NEXT: return %[[CAT]]
// PADSKIP-NEXT: %[[CST:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// PADSKIP-NEXT: %[[P0:.+]] = stablehlo.pad %[[LHS]], %[[CST]]
// PADSKIP-NEXT: %[[P1:.+]] = stablehlo.pad %[[RHS]], %[[CST]]
// PADSKIP-NEXT: %[[SUM:.+]] = stablehlo.add %[[P0]], %[[P1]]
// PADSKIP-NEXT: return %[[SUM]]
func.func @add_pad_pad_minor_dim(%lhs: tensor<4x2xf32>, %rhs: tensor<4x2xf32>) -> tensor<4x4xf32> {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %p0 = stablehlo.pad %lhs, %zero, low = [0, 0], high = [0, 2], interior = [0, 0] : (tensor<4x2xf32>, tensor<f32>) -> tensor<4x4xf32>
  %p1 = stablehlo.pad %rhs, %zero, low = [0, 2], high = [0, 0], interior = [0, 0] : (tensor<4x2xf32>, tensor<f32>) -> tensor<4x4xf32>
  %sum = stablehlo.add %p0, %p1 : tensor<4x4xf32>
  return %sum : tensor<4x4xf32>
}

// Rank-1 tensors treat dimension 0 as innermost non-unit.

// COMMON-LABEL: func.func @add_pad_pad_minor_dim_1d
// COMMON-SAME: (%[[LHS:.+]]: tensor<2xf32>, %[[RHS:.+]]: tensor<2xf32>)
// PADCAT-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[LHS]], %[[RHS]], dim = 0
// PADCAT-NEXT: return %[[CAT]]
// PADSKIP-NEXT: %[[CST:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// PADSKIP-NEXT: %[[P0:.+]] = stablehlo.pad %[[LHS]], %[[CST]]
// PADSKIP-NEXT: %[[P1:.+]] = stablehlo.pad %[[RHS]], %[[CST]]
// PADSKIP-NEXT: %[[SUM:.+]] = stablehlo.add %[[P0]], %[[P1]]
// PADSKIP-NEXT: return %[[SUM]]
func.func @add_pad_pad_minor_dim_1d(%lhs: tensor<2xf32>, %rhs: tensor<2xf32>) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %p0 = stablehlo.pad %lhs, %zero, low = [0], high = [2], interior = [0] : (tensor<2xf32>, tensor<f32>) -> tensor<4xf32>
  %p1 = stablehlo.pad %rhs, %zero, low = [2], high = [0], interior = [0] : (tensor<2xf32>, tensor<f32>) -> tensor<4xf32>
  %sum = stablehlo.add %p0, %p1 : tensor<4xf32>
  return %sum : tensor<4xf32>
}

// Nx1 and 1xN share the same contiguous memory layout as rank-1 tensors, so
// both are skipped when skipMinorDim=1.

// COMMON-LABEL: func.func @add_pad_pad_minor_dim_nx1
// COMMON-SAME: (%[[LHS:.+]]: tensor<2x1xf32>, %[[RHS:.+]]: tensor<2x1xf32>)
// PADCAT-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[LHS]], %[[RHS]], dim = 0
// PADCAT-NEXT: return %[[CAT]]
// PADSKIP-NEXT: %[[CST:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// PADSKIP-NEXT: %[[P0:.+]] = stablehlo.pad %[[LHS]], %[[CST]]
// PADSKIP-NEXT: %[[P1:.+]] = stablehlo.pad %[[RHS]], %[[CST]]
// PADSKIP-NEXT: %[[SUM:.+]] = stablehlo.add %[[P0]], %[[P1]]
// PADSKIP-NEXT: return %[[SUM]]
func.func @add_pad_pad_minor_dim_nx1(%lhs: tensor<2x1xf32>, %rhs: tensor<2x1xf32>) -> tensor<4x1xf32> {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %p0 = stablehlo.pad %lhs, %zero, low = [0, 0], high = [2, 0], interior = [0, 0] : (tensor<2x1xf32>, tensor<f32>) -> tensor<4x1xf32>
  %p1 = stablehlo.pad %rhs, %zero, low = [2, 0], high = [0, 0], interior = [0, 0] : (tensor<2x1xf32>, tensor<f32>) -> tensor<4x1xf32>
  %sum = stablehlo.add %p0, %p1 : tensor<4x1xf32>
  return %sum : tensor<4x1xf32>
}

// COMMON-LABEL: func.func @add_pad_pad_minor_dim_1xn
// COMMON-SAME: (%[[LHS:.+]]: tensor<1x2xf32>, %[[RHS:.+]]: tensor<1x2xf32>)
// PADCAT-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[LHS]], %[[RHS]], dim = 1
// PADCAT-NEXT: return %[[CAT]]
// PADSKIP-NEXT: %[[CST:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// PADSKIP-NEXT: %[[P0:.+]] = stablehlo.pad %[[LHS]], %[[CST]]
// PADSKIP-NEXT: %[[P1:.+]] = stablehlo.pad %[[RHS]], %[[CST]]
// PADSKIP-NEXT: %[[SUM:.+]] = stablehlo.add %[[P0]], %[[P1]]
// PADSKIP-NEXT: return %[[SUM]]
func.func @add_pad_pad_minor_dim_1xn(%lhs: tensor<1x2xf32>, %rhs: tensor<1x2xf32>) -> tensor<1x4xf32> {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %p0 = stablehlo.pad %lhs, %zero, low = [0, 0], high = [0, 2], interior = [0, 0] : (tensor<1x2xf32>, tensor<f32>) -> tensor<1x4xf32>
  %p1 = stablehlo.pad %rhs, %zero, low = [0, 2], high = [0, 0], interior = [0, 0] : (tensor<1x2xf32>, tensor<f32>) -> tensor<1x4xf32>
  %sum = stablehlo.add %p0, %p1 : tensor<1x4xf32>
  return %sum : tensor<1x4xf32>
}

// Overlapping containment along the minor dimension still rewrites to
// pad(add(pad(...), ...)) without concatenate even when skipMinorDim=1.

// COMMON-LABEL: func.func @add_pad_pad_minor_dim_contained
// COMMON-SAME: (%[[OUTER:.+]]: tensor<4x5xf32>, %[[INNER:.+]]: tensor<4x4xf32>)
// COMMON-NEXT: %[[CST:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// COMMON-NEXT: %[[INPAD:.+]] = stablehlo.pad %[[INNER]], %[[CST]], low = [0, 1], high = [0, 0], interior = [0, 0] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4x5xf32>
// COMMON-NEXT: %[[ADD:.+]] = stablehlo.add %[[INPAD]], %[[OUTER]] : tensor<4x5xf32>
// COMMON-NEXT: %[[OUTPAD:.+]] = stablehlo.pad %[[ADD]], %[[CST]], low = [0, 0], high = [0, 1], interior = [0, 0] : (tensor<4x5xf32>, tensor<f32>) -> tensor<4x6xf32>
// COMMON-NEXT: return %[[OUTPAD]]
func.func @add_pad_pad_minor_dim_contained(%outer: tensor<4x5xf32>, %inner: tensor<4x4xf32>) -> tensor<4x6xf32> {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %p0 = stablehlo.pad %outer, %zero, low = [0, 0], high = [0, 1], interior = [0, 0] : (tensor<4x5xf32>, tensor<f32>) -> tensor<4x6xf32>
  %p1 = stablehlo.pad %inner, %zero, low = [0, 1], high = [0, 1], interior = [0, 0] : (tensor<4x4xf32>, tensor<f32>) -> tensor<4x6xf32>
  %sum = stablehlo.add %p0, %p1 : tensor<4x6xf32>
  return %sum : tensor<4x6xf32>
}

// Major-dimension add(pad, pad) still concatenates when skipMinorDim=1.

// COMMON-LABEL: func.func @add_pad_pad_major_dim
// COMMON-SAME: (%[[LHS:.+]]: tensor<2x4xf32>, %[[RHS:.+]]: tensor<2x4xf32>)
// COMMON: stablehlo.concatenate %[[LHS]], %[[RHS]], dim = 0
// COMMON: return
func.func @add_pad_pad_major_dim(%lhs: tensor<2x4xf32>, %rhs: tensor<2x4xf32>) -> tensor<4x4xf32> {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %p0 = stablehlo.pad %lhs, %zero, low = [0, 0], high = [2, 0], interior = [0, 0] : (tensor<2x4xf32>, tensor<f32>) -> tensor<4x4xf32>
  %p1 = stablehlo.pad %rhs, %zero, low = [2, 0], high = [0, 0], interior = [0, 0] : (tensor<2x4xf32>, tensor<f32>) -> tensor<4x4xf32>
  %sum = stablehlo.add %p0, %p1 : tensor<4x4xf32>
  return %sum : tensor<4x4xf32>
}

// Single-padded add(x, pad(y)) along the minor dimension exercises
// BinopPadToConcat<AddOp>: split+concatenate on TPU, preserved on GPU/skip=1.

// COMMON-LABEL: func.func @binop_pad_to_concat_add_minor_dim
// COMMON-SAME: (%[[X:.+]]: tensor<4x4xf32>, %[[Y:.+]]: tensor<4x2xf32>)
// PADCAT: stablehlo.concatenate
// PADCAT-SAME: dim = 1
// PADCAT-NEXT: return
// PADSKIP-NEXT: %[[CST:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<f32>
// PADSKIP-NEXT: %[[P:.+]] = stablehlo.pad %[[Y]], %[[CST]]
// PADSKIP-NEXT: %[[SUM:.+]] = stablehlo.add %[[X]], %[[P]]
// PADSKIP-NEXT: return %[[SUM]]
func.func @binop_pad_to_concat_add_minor_dim(%x: tensor<4x4xf32>, %y: tensor<4x2xf32>) -> tensor<4x4xf32> {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %p = stablehlo.pad %y, %zero, low = [0, 0], high = [0, 2], interior = [0, 0] : (tensor<4x2xf32>, tensor<f32>) -> tensor<4x4xf32>
  %sum = stablehlo.add %x, %p : tensor<4x4xf32>
  return %sum : tensor<4x4xf32>
}

// Single-padded add(x, pad(y)) along a major dimension still fires
// BinopPadToConcat<AddOp> even when skipMinorDim=1.

// COMMON-LABEL: func.func @binop_pad_to_concat_add_major_dim
// COMMON-SAME: (%[[X:.+]]: tensor<4x4xf32>, %[[Y:.+]]: tensor<2x4xf32>)
// COMMON: stablehlo.concatenate
// COMMON-SAME: dim = 0
// COMMON-NEXT: return
func.func @binop_pad_to_concat_add_major_dim(%x: tensor<4x4xf32>, %y: tensor<2x4xf32>) -> tensor<4x4xf32> {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %p = stablehlo.pad %y, %zero, low = [0, 0], high = [2, 0], interior = [0, 0] : (tensor<2x4xf32>, tensor<f32>) -> tensor<4x4xf32>
  %sum = stablehlo.add %x, %p : tensor<4x4xf32>
  return %sum : tensor<4x4xf32>
}

// Operand 0 is padded on the minor dimension (skipped via continue) while
// operand 1 is padded on the major dimension, verifying BinopPadToConcat still
// rewrites operand 1 along dim 0 when skipMinorDim=1.

// COMMON-LABEL: func.func @binop_pad_to_concat_mixed_operands
// COMMON-SAME: (%[[X:.+]]: tensor<4x2xf32>, %[[Y:.+]]: tensor<2x4xf32>)
// PADSKIP: stablehlo.concatenate
// PADSKIP-SAME: dim = 0
// PADSKIP-NEXT: return
// PADCAT: stablehlo.concatenate
// PADCAT: return
func.func @binop_pad_to_concat_mixed_operands(%x: tensor<4x2xf32>, %y: tensor<2x4xf32>) -> tensor<4x4xf32> {
  %zero = stablehlo.constant dense<0.000000e+00> : tensor<f32>
  %px = stablehlo.pad %x, %zero, low = [0, 0], high = [0, 2], interior = [0, 0] : (tensor<4x2xf32>, tensor<f32>) -> tensor<4x4xf32>
  %py = stablehlo.pad %y, %zero, low = [0, 0], high = [2, 0], interior = [0, 0] : (tensor<2x4xf32>, tensor<f32>) -> tensor<4x4xf32>
  %sum = stablehlo.add %px, %py : tensor<4x4xf32>
  return %sum : tensor<4x4xf32>
}

// Single-padded multiply(x, pad(y, 1.0)) along the minor dimension exercises
// BinopPadToConcat<MulOp>: split+concatenate on TPU, preserved on GPU/skip=1.

// COMMON-LABEL: func.func @binop_pad_to_concat_mul_minor_dim
// COMMON-SAME: (%[[X:.+]]: tensor<4x4xf32>, %[[Y:.+]]: tensor<4x2xf32>)
// PADCAT: stablehlo.concatenate
// PADCAT-SAME: dim = 1
// PADCAT-NEXT: return
// PADSKIP-NEXT: %[[CST:.+]] = stablehlo.constant dense<1.000000e+00> : tensor<f32>
// PADSKIP-NEXT: %[[P:.+]] = stablehlo.pad %[[Y]], %[[CST]]
// PADSKIP-NEXT: %[[PROD:.+]] = stablehlo.multiply %[[X]], %[[P]]
// PADSKIP-NEXT: return %[[PROD]]
func.func @binop_pad_to_concat_mul_minor_dim(%x: tensor<4x4xf32>, %y: tensor<4x2xf32>) -> tensor<4x4xf32> {
  %one = stablehlo.constant dense<1.000000e+00> : tensor<f32>
  %p = stablehlo.pad %y, %one, low = [0, 0], high = [0, 2], interior = [0, 0] : (tensor<4x2xf32>, tensor<f32>) -> tensor<4x4xf32>
  %prod = stablehlo.multiply %x, %p : tensor<4x4xf32>
  return %prod : tensor<4x4xf32>
}

// SelectCompIotaConstSimplify: select(iota < k, a, b) turns into concatenate of
// slices of a and b on TPU, while retaining select(..., a, b) on GPU.

// SELCAT-LABEL: func.func @select_comp_iota_const_simplify
// SELCAT-SAME: (%[[A:.+]]: tensor<64x32xf32>, %[[B:.+]]: tensor<64x32xf32>)
// SELCAT-NOT: stablehlo.select
// SELCAT: %[[SA:.+]] = stablehlo.slice %[[A]] [0:3, 0:32]
// SELCAT-NEXT: %[[SB:.+]] = stablehlo.slice %[[B]] [3:64, 0:32]
// SELCAT-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[SA]], %[[SB]], dim = 0
// SELCAT-NEXT: return %[[CAT]]

// SELKEEP-LABEL: func.func @select_comp_iota_const_simplify
// SELKEEP-SAME: (%[[A:.+]]: tensor<64x32xf32>, %[[B:.+]]: tensor<64x32xf32>)
// SELKEEP-NOT: stablehlo.concatenate
// SELKEEP: %[[RES:.+]] = stablehlo.select %{{.+}}, %[[A]], %[[B]]
// SELKEEP-NEXT: return %[[RES]]
func.func @select_comp_iota_const_simplify(%a: tensor<64x32xf32>, %b: tensor<64x32xf32>) -> tensor<64x32xf32> {
  %iota = stablehlo.iota dim = 0 : tensor<64x32xi32>
  %k = stablehlo.constant dense<3> : tensor<64x32xi32>
  %cond = stablehlo.compare LT, %iota, %k : (tensor<64x32xi32>, tensor<64x32xi32>) -> tensor<64x32xi1>
  %res = stablehlo.select %cond, %a, %b : tensor<64x32xi1>, tensor<64x32xf32>
  return %res : tensor<64x32xf32>
}

// SelectCompIotaConstToDUS: select((iota >= 1) & (iota < 30), a, b) turns into
// dynamic_update_slice -> concatenate on TPU, while retaining select on GPU.

// SELCAT-LABEL: func.func @select_comp_iota_to_dus
// SELCAT-SAME: (%[[A:.+]]: tensor<31x8xf32>, %[[B:.+]]: tensor<31x8xf32>)
// SELCAT-NOT: stablehlo.select
// SELCAT: %[[SA:.+]] = stablehlo.slice %[[A]] [1:30, 0:8]
// SELCAT-NEXT: %[[SB0:.+]] = stablehlo.slice %[[B]] [0:1, 0:8]
// SELCAT-NEXT: %[[SB1:.+]] = stablehlo.slice %[[B]] [30:31, 0:8]
// SELCAT-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[SB0]], %[[SA]], %[[SB1]], dim = 0
// SELCAT-NEXT: return %[[CAT]]

// SELKEEP-LABEL: func.func @select_comp_iota_to_dus
// SELKEEP-SAME: (%[[A:.+]]: tensor<31x8xf32>, %[[B:.+]]: tensor<31x8xf32>)
// SELKEEP-NOT: stablehlo.concatenate
// SELKEEP-NOT: stablehlo.dynamic_update_slice
// SELKEEP: %[[RES:.+]] = stablehlo.select %{{.+}}, %[[A]], %[[B]]
// SELKEEP-NEXT: return %[[RES]]
func.func @select_comp_iota_to_dus(%a: tensor<31x8xf32>, %b: tensor<31x8xf32>) -> tensor<31x8xf32> {
  %hi = stablehlo.constant dense<30> : tensor<31x8xui32>
  %lo = stablehlo.constant dense<1> : tensor<31x8xui32>
  %iota = stablehlo.iota dim = 0 : tensor<31x8xui32>
  %ge = stablehlo.compare GE, %iota, %lo : (tensor<31x8xui32>, tensor<31x8xui32>) -> tensor<31x8xi1>
  %lt = stablehlo.compare LT, %iota, %hi : (tensor<31x8xui32>, tensor<31x8xui32>) -> tensor<31x8xi1>
  %cond = stablehlo.and %ge, %lt : tensor<31x8xi1>
  %res = stablehlo.select %cond, %a, %b : tensor<31x8xi1>, tensor<31x8xf32>
  return %res : tensor<31x8xf32>
}

// SelectPadToDUS: select(pad(true, false), a, b) turns into
// dynamic_update_slice -> concatenate on TPU, while retaining select on GPU.

// SELCAT-LABEL: func.func @select_pad_to_dus
// SELCAT-SAME: (%[[A:.+]]: tensor<16x8xf32>, %[[B:.+]]: tensor<16x8xf32>)
// SELCAT-NOT: stablehlo.select
// SELCAT: %[[SA:.+]] = stablehlo.slice %[[A]] [0:1, 0:8]
// SELCAT-NEXT: %[[SB:.+]] = stablehlo.slice %[[B]] [1:16, 0:8]
// SELCAT-NEXT: %[[CAT:.+]] = stablehlo.concatenate %[[SA]], %[[SB]], dim = 0
// SELCAT-NEXT: return %[[CAT]]

// SELKEEP-LABEL: func.func @select_pad_to_dus
// SELKEEP-SAME: (%[[A:.+]]: tensor<16x8xf32>, %[[B:.+]]: tensor<16x8xf32>)
// SELKEEP-NOT: stablehlo.concatenate
// SELKEEP-NOT: stablehlo.dynamic_update_slice
// SELKEEP: %[[RES:.+]] = stablehlo.select %{{.+}}, %[[A]], %[[B]]
// SELKEEP-NEXT: return %[[RES]]
func.func @select_pad_to_dus(%a: tensor<16x8xf32>, %b: tensor<16x8xf32>) -> tensor<16x8xf32> {
  %true_row = stablehlo.constant dense<true> : tensor<1x8xi1>
  %false_val = stablehlo.constant dense<false> : tensor<i1>
  %mask = stablehlo.pad %true_row, %false_val, low = [0, 0], high = [15, 0], interior = [0, 0] : (tensor<1x8xi1>, tensor<i1>) -> tensor<16x8xi1>
  %res = stablehlo.select %mask, %a, %b : tensor<16x8xi1>, tensor<16x8xf32>
  return %res : tensor<16x8xf32>
}
