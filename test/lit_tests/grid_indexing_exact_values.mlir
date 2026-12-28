// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=scatter_op_canon;gather_op_canon;reduce_min_max_iota_like" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=scatter_op_canon;gather_op_canon;reduce_min_max_iota_like" --transform-interpreter --enzyme-hlo-remove-transform %s | stablehlo-translate - --interpret
// RUN: stablehlo-translate %s --interpret

// Indices are rewritten from their start and scale only when these give the
// value of every index: not when the indices wrap in their type, wrap before
// a widening or int->float convert, lose precision or range in float ops or a
// float->int convert, convert through i1, or broadcast a unit iota dimension.

// 126, 127, -128, -127 are one apart in i8, but the last two lie before %x,
// where the gather reads element 0.
func.func @gather_wrap(%x: tensor<300xf64>) -> tensor<4xf64> {
  %idx = stablehlo.constant dense<[[126], [127], [-128], [-127]]> : tensor<4x1xi8>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<300xf64>, tensor<4x1xi8>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_wrap(
// CHECK: stablehlo.gather

// The same indices, computed: 126 + i wraps from i = 2 on.
func.func @gather_computed_wrap(%x: tensor<300xf64>) -> tensor<4xf64> {
  %i = stablehlo.iota dim = 0 : tensor<4x1xi8>
  %c = stablehlo.constant dense<126> : tensor<4x1xi8>
  %idx = stablehlo.add %i, %c : tensor<4x1xi8>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<300xf64>, tensor<4x1xi8>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_computed_wrap(
// CHECK: stablehlo.gather

// The first component of each index wraps (stride 1 so the linearized index
// itself does not hide the wrap before the component check).
func.func @gather_component_wrap(%x: tensor<300x1xf64>) -> tensor<4xf64> {
  %idx = stablehlo.constant dense<[[126, 0], [127, 0], [-128, 0], [-127, 0]]> : tensor<4x2xi8>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<300x1xf64>, tensor<4x2xi8>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_component_wrap(
// CHECK: stablehlo.gather

// The scatter drops the two updates at negative indices, which a
// dynamic_update_slice would write.
func.func @scatter_wrap(%x: tensor<300xf64>, %u: tensor<4xf64>) -> tensor<300xf64> {
  %idx = stablehlo.constant dense<[[126], [127], [-128], [-127]]> : tensor<4x1xi8>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<300xf64>, tensor<4x1xi8>, tensor<4xf64>) -> tensor<300xf64>
  return %s : tensor<300xf64>
}
// CHECK-LABEL: func.func @scatter_wrap(
// CHECK: stablehlo.scatter

// The sum wraps in i8 before it is widened.
func.func @gather_widened_wrap(%x: tensor<300xf64>) -> tensor<4xf64> {
  %i = stablehlo.iota dim = 0 : tensor<4x1xi8>
  %c = stablehlo.constant dense<126> : tensor<4x1xi8>
  %sum = stablehlo.add %i, %c : tensor<4x1xi8>
  %idx = stablehlo.convert %sum : (tensor<4x1xi8>) -> tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<300xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_widened_wrap(
// CHECK: stablehlo.gather

// The sum wraps in i8 before it is converted through f32 to i64.
func.func @gather_wrap_via_float(%x: tensor<300xf64>) -> tensor<4xf64> {
  %i = stablehlo.iota dim = 0 : tensor<4x1xi8>
  %c = stablehlo.constant dense<126> : tensor<4x1xi8>
  %sum = stablehlo.add %i, %c : tensor<4x1xi8>
  %f = stablehlo.convert %sum : (tensor<4x1xi8>) -> tensor<4x1xf32>
  %idx = stablehlo.convert %f : (tensor<4x1xf32>) -> tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<300xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_wrap_via_float(
// CHECK: stablehlo.gather

// 0, 1.5, 3, 4.5 convert to 0, 1, 3, 4.
func.func @gather_truncated(%x: tensor<300xf64>) -> tensor<4xf64> {
  %i = stablehlo.iota dim = 0 : tensor<4x1xf64>
  %c = stablehlo.constant dense<1.5> : tensor<4x1xf64>
  %scaled = stablehlo.multiply %i, %c : tensor<4x1xf64>
  %idx = stablehlo.convert %scaled : (tensor<4x1xf64>) -> tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<300xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_truncated(
// CHECK: stablehlo.gather

// 256.0..259.0 does not fit i8 (saturates rather than wrapping to 0..3).
func.func @gather_float_to_i8_oob(%x: tensor<300xf64>) -> tensor<4xf64> {
  %i = stablehlo.iota dim = 0 : tensor<4x1xf64>
  %c = stablehlo.constant dense<256.0> : tensor<4x1xf64>
  %sum = stablehlo.add %i, %c : tensor<4x1xf64>
  %idx = stablehlo.convert %sum : (tensor<4x1xf64>) -> tensor<4x1xi8>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<300xf64>, tensor<4x1xi8>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_float_to_i8_oob(
// CHECK: stablehlo.gather

// 256 + i rounds in bf16 to 256, 256, 258, 260 before conversion to i64.
func.func @gather_bf16_rounding(%x: tensor<300xf64>) -> tensor<4xf64> {
  %i = stablehlo.iota dim = 0 : tensor<4x1xbf16>
  %c = stablehlo.constant dense<256.0> : tensor<4x1xbf16>
  %sum = stablehlo.add %i, %c : tensor<4x1xbf16>
  %idx = stablehlo.convert %sum : (tensor<4x1xbf16>) -> tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<300xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_bf16_rounding(
// CHECK: stablehlo.gather

// Adding and subtracting 2^24 in f32 rounds odd values, producing 0, 0, 2, 4.
func.func @gather_f32_intermediate_rounding(%x: tensor<300xf64>) -> tensor<4xf64> {
  %i = stablehlo.iota dim = 0 : tensor<4x1xf32>
  %big = stablehlo.constant dense<16777216.0> : tensor<4x1xf32>
  %a = stablehlo.add %i, %big : tensor<4x1xf32>
  %b = stablehlo.subtract %a, %big : tensor<4x1xf32>
  %idx = stablehlo.convert %b : (tensor<4x1xf32>) -> tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<300xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_f32_intermediate_rounding(
// CHECK: stablehlo.gather

// Convert to i1 checks != 0 rather than truncating mod 2, so 0, 2, 4, 6 -> 0, 1, 1, 1.
func.func @reduce_i1_convert() -> tensor<i64> {
  %init = stablehlo.constant dense<0> : tensor<i64>
  %i = stablehlo.iota dim = 0 : tensor<4xi8>
  %c = stablehlo.constant dense<2> : tensor<4xi8>
  %m = stablehlo.multiply %i, %c : tensor<4xi8>
  %b = stablehlo.convert %m : (tensor<4xi8>) -> tensor<4xi1>
  %idx = stablehlo.convert %b : (tensor<4xi1>) -> tensor<4xi64>
  %r = stablehlo.reduce(%idx init: %init) applies stablehlo.maximum across dimensions = [0] : (tensor<4xi64>, tensor<i64>) -> tensor<i64>
  return %r : tensor<i64>
}
// CHECK-LABEL: func.func @reduce_i1_convert()
// CHECK: stablehlo.reduce

// Expanding a size-1 iota dimension repeats 0 rather than producing 0, 1, 2, 3.
func.func @scatter_broadcast_unit_iota(%x: tensor<300xf64>, %u: tensor<4xf64>) -> tensor<300xf64> {
  %i = stablehlo.iota dim = 0 : tensor<1x1xi64>
  %idx = stablehlo.broadcast_in_dim %i, dims = [0, 1] : (tensor<1x1xi64>) -> tensor<4x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<300xf64>, tensor<4x1xi64>, tensor<4xf64>) -> tensor<300xf64>
  return %s : tensor<300xf64>
}
// CHECK-LABEL: func.func @scatter_broadcast_unit_iota(
// CHECK: stablehlo.scatter

// Widened multi-term i8 -> i64 multiplied by 257 must not truncate 257 to i8 (1).
func.func @gather_widened_terms_mul(%x: tensor<1000xf64>) -> tensor<2x2xf64> {
  %i0 = stablehlo.iota dim = 0 : tensor<2x2x1xi8>
  %i1 = stablehlo.iota dim = 1 : tensor<2x2x1xi8>
  %c2 = stablehlo.constant dense<2> : tensor<2x2x1xi8>
  %m0 = stablehlo.multiply %i0, %c2 : tensor<2x2x1xi8>
  %s = stablehlo.add %m0, %i1 : tensor<2x2x1xi8>
  %w = stablehlo.convert %s : (tensor<2x2x1xi8>) -> tensor<2x2x1xi64>
  %c257 = stablehlo.constant dense<257> : tensor<2x2x1xi64>
  %idx = stablehlo.multiply %w, %c257 : tensor<2x2x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<1000xf64>, tensor<2x2x1xi64>) -> tensor<2x2xf64>
  return %g : tensor<2x2xf64>
}
// CHECK-LABEL: func.func @gather_widened_terms_mul(
// CHECK: stablehlo.gather

// Float-to-ui8 values >= 128 and size-1 dims with scale > 127 must not crash APInt construction.
func.func @gather_float_to_ui8_high(%x: tensor<300xf64>) -> tensor<4xf64> {
  %i = stablehlo.iota dim = 0 : tensor<4x1xf32>
  %c = stablehlo.constant dense<128.0> : tensor<4x1xf32>
  %sub = stablehlo.subtract %c, %i : tensor<4x1xf32>
  %idx = stablehlo.convert %sub : (tensor<4x1xf32>) -> tensor<4x1xui8>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<300xf64>, tensor<4x1xui8>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_float_to_ui8_high(
// CHECK: stablehlo.gather

// i64 offsets > 2^53 must stay exact (not lose the +1 in double).
func.func @scatter_i64_large_precision(%x: tensor<300xf64>, %u: tensor<4xf64>) -> tensor<300xf64> {
  %i = stablehlo.iota dim = 0 : tensor<4x1xi64>
  %c1 = stablehlo.constant dense<4611686018427387905> : tensor<4x1xi64>
  %a = stablehlo.add %i, %c1 : tensor<4x1xi64>
  %c2 = stablehlo.constant dense<-4611686018427387904> : tensor<4x1xi64>
  %idx = stablehlo.add %a, %c2 : tensor<4x1xi64>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>}> ({
  ^bb0(%a0: tensor<f64>, %b0: tensor<f64>):
    stablehlo.return %b0 : tensor<f64>
  }) : (tensor<300xf64>, tensor<4x1xi64>, tensor<4xf64>) -> tensor<300xf64>
  return %s : tensor<300xf64>
}
// CHECK-LABEL: func.func @scatter_i64_large_precision(
// CHECK-SAME: %[[X:.+]]: tensor<300xf64>, %[[U:.+]]: tensor<4xf64>)
// CHECK-NEXT: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i32>
// CHECK: stablehlo.dynamic_update_slice %[[X]], %{{.+}}, %[[C1]]

// Linearizing i8 indices against a stride > 127 (257) must not truncate the stride to i8.
func.func @scatter_narrow_idx_wide_stride(%x: tensor<10x257xf64>, %u: tensor<4xf64>) -> tensor<10x257xf64> {
  %idx = stablehlo.constant dense<[[1, 0], [2, 0], [3, 0], [4, 0]]> : tensor<4x2xi8>
  %s = "stablehlo.scatter"(%x, %idx, %u) <{scatter_dimension_numbers = #stablehlo.scatter<inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>}> ({
  ^bb0(%a: tensor<f64>, %b: tensor<f64>):
    stablehlo.return %b : tensor<f64>
  }) : (tensor<10x257xf64>, tensor<4x2xi8>, tensor<4xf64>) -> tensor<10x257xf64>
  return %s : tensor<10x257xf64>
}
// CHECK-LABEL: func.func @scatter_narrow_idx_wide_stride(
// CHECK-SAME: %[[X:.+]]: tensor<10x257xf64>, %[[U:.+]]: tensor<4xf64>)
// CHECK-DAG: %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG: %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i32>
// CHECK: %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[X]], %{{.+}}, %[[C1]], %[[C0]] : (tensor<10x257xf64>, tensor<4x1xf64>, tensor<i32>, tensor<i32>) -> tensor<10x257xf64>
// CHECK-NEXT: return %[[DUS]]

// 124 + i stays within i8.
func.func @gather_in_range(%x: tensor<300xf64>) -> tensor<4xf64> {
  %i = stablehlo.iota dim = 0 : tensor<4x1xi8>
  %c = stablehlo.constant dense<124> : tensor<4x1xi8>
  %idx = stablehlo.add %i, %c : tensor<4x1xi8>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<300xf64>, tensor<4x1xi8>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_in_range(
// CHECK-SAME: %[[X:.+]]: tensor<300xf64>)
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[X]] [124:128] : (tensor<300xf64>) -> tensor<4xf64>
// CHECK-NEXT: return %[[S]]

// 126 + i stays within ui8.
func.func @gather_unsigned_in_range(%x: tensor<300xf64>) -> tensor<4xf64> {
  %i = stablehlo.iota dim = 0 : tensor<4x1xui8>
  %c = stablehlo.constant dense<126> : tensor<4x1xui8>
  %idx = stablehlo.add %i, %c : tensor<4x1xui8>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<300xf64>, tensor<4x1xui8>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_unsigned_in_range(
// CHECK-SAME: %[[X:.+]]: tensor<300xf64>)
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[X]] [126:130] : (tensor<300xf64>) -> tensor<4xf64>
// CHECK-NEXT: return %[[S]]

// 100 + i stays within i8 before it is widened.
func.func @gather_widened_in_range(%x: tensor<300xf64>) -> tensor<4xf64> {
  %i = stablehlo.iota dim = 0 : tensor<4x1xi8>
  %c = stablehlo.constant dense<100> : tensor<4x1xi8>
  %sum = stablehlo.add %i, %c : tensor<4x1xi8>
  %idx = stablehlo.convert %sum : (tensor<4x1xi8>) -> tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<300xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_widened_in_range(
// CHECK-SAME: %[[X:.+]]: tensor<300xf64>)
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[X]] [100:104] : (tensor<300xf64>) -> tensor<4xf64>
// CHECK-NEXT: return %[[S]]

// 0, 2, 4, 6 convert to themselves.
func.func @gather_converted_integers(%x: tensor<300xf64>) -> tensor<4xf64> {
  %i = stablehlo.iota dim = 0 : tensor<4x1xf64>
  %c = stablehlo.constant dense<2.0> : tensor<4x1xf64>
  %scaled = stablehlo.multiply %i, %c : tensor<4x1xf64>
  %idx = stablehlo.convert %scaled : (tensor<4x1xf64>) -> tensor<4x1xi64>
  %g = "stablehlo.gather"(%x, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<300xf64>, tensor<4x1xi64>) -> tensor<4xf64>
  return %g : tensor<4xf64>
}
// CHECK-LABEL: func.func @gather_converted_integers(
// CHECK-SAME: %[[X:.+]]: tensor<300xf64>)
// CHECK-NEXT: %[[S:.+]] = stablehlo.slice %[[X]] [0:8:2] : (tensor<300xf64>) -> tensor<4xf64>
// CHECK-NEXT: return %[[S]]

// %x holds 0, 1, 2, ..., in each column when it has two.
func.func @main() {
  %x = stablehlo.iota dim = 0 : tensor<300xf64>
  %x1 = stablehlo.iota dim = 0 : tensor<300x1xf64>
  %x1000 = stablehlo.iota dim = 0 : tensor<1000xf64>
  %x2d_flat = stablehlo.iota dim = 0 : tensor<2570xf64>
  %x2d = stablehlo.reshape %x2d_flat : (tensor<2570xf64>) -> tensor<10x257xf64>
  %u = stablehlo.constant dense<[-1.0, -2.0, -3.0, -4.0]> : tensor<4xf64>

  %wrap = func.call @gather_wrap(%x) : (tensor<300xf64>) -> tensor<4xf64>
  check.expect_eq_const %wrap, dense<[126.0, 127.0, 0.0, 0.0]> : tensor<4xf64>
  %computed_wrap = func.call @gather_computed_wrap(%x) : (tensor<300xf64>) -> tensor<4xf64>
  check.expect_eq_const %computed_wrap, dense<[126.0, 127.0, 0.0, 0.0]> : tensor<4xf64>
  %component_wrap = func.call @gather_component_wrap(%x1) : (tensor<300x1xf64>) -> tensor<4xf64>
  check.expect_eq_const %component_wrap, dense<[126.0, 127.0, 0.0, 0.0]> : tensor<4xf64>
  %scattered = func.call @scatter_wrap(%x, %u) : (tensor<300xf64>, tensor<4xf64>) -> tensor<300xf64>
  %written = stablehlo.slice %scattered [125:131] : (tensor<300xf64>) -> tensor<6xf64>
  check.expect_eq_const %written, dense<[125.0, -1.0, -2.0, 128.0, 129.0, 130.0]> : tensor<6xf64>
  %widened_wrap = func.call @gather_widened_wrap(%x) : (tensor<300xf64>) -> tensor<4xf64>
  check.expect_eq_const %widened_wrap, dense<[126.0, 127.0, 0.0, 0.0]> : tensor<4xf64>
  %wrap_via_float = func.call @gather_wrap_via_float(%x) : (tensor<300xf64>) -> tensor<4xf64>
  check.expect_eq_const %wrap_via_float, dense<[126.0, 127.0, 0.0, 0.0]> : tensor<4xf64>
  %truncated = func.call @gather_truncated(%x) : (tensor<300xf64>) -> tensor<4xf64>
  check.expect_eq_const %truncated, dense<[0.0, 1.0, 3.0, 4.0]> : tensor<4xf64>
  %f_oob = func.call @gather_float_to_i8_oob(%x) : (tensor<300xf64>) -> tensor<4xf64>
  check.expect_eq_const %f_oob, dense<[127.0, 127.0, 127.0, 127.0]> : tensor<4xf64>
  %bf16_round = func.call @gather_bf16_rounding(%x) : (tensor<300xf64>) -> tensor<4xf64>
  check.expect_eq_const %bf16_round, dense<[256.0, 256.0, 258.0, 260.0]> : tensor<4xf64>
  %f32_round = func.call @gather_f32_intermediate_rounding(%x) : (tensor<300xf64>) -> tensor<4xf64>
  check.expect_eq_const %f32_round, dense<[0.0, 0.0, 2.0, 4.0]> : tensor<4xf64>
  %i1_conv = func.call @reduce_i1_convert() : () -> tensor<i64>
  check.expect_eq_const %i1_conv, dense<1> : tensor<i64>
  %bcast_unit = func.call @scatter_broadcast_unit_iota(%x, %u) : (tensor<300xf64>, tensor<4xf64>) -> tensor<300xf64>
  %bcast_tail = stablehlo.slice %bcast_unit [1:4] : (tensor<300xf64>) -> tensor<3xf64>
  check.expect_eq_const %bcast_tail, dense<[1.0, 2.0, 3.0]> : tensor<3xf64>
  %widened_mul = func.call @gather_widened_terms_mul(%x1000) : (tensor<1000xf64>) -> tensor<2x2xf64>
  check.expect_eq_const %widened_mul, dense<[[0.0, 257.0], [514.0, 771.0]]> : tensor<2x2xf64>
  %f_ui8_high = func.call @gather_float_to_ui8_high(%x) : (tensor<300xf64>) -> tensor<4xf64>
  check.expect_eq_const %f_ui8_high, dense<[128.0, 127.0, 126.0, 125.0]> : tensor<4xf64>

  %i64_prec = func.call @scatter_i64_large_precision(%x, %u) : (tensor<300xf64>, tensor<4xf64>) -> tensor<300xf64>
  %i64_prec_s = stablehlo.slice %i64_prec [0:6] : (tensor<300xf64>) -> tensor<6xf64>
  check.expect_eq_const %i64_prec_s, dense<[0.0, -1.0, -2.0, -3.0, -4.0, 5.0]> : tensor<6xf64>
  %wide_stride = func.call @scatter_narrow_idx_wide_stride(%x2d, %u) : (tensor<10x257xf64>, tensor<4xf64>) -> tensor<10x257xf64>
  %wide_row0 = stablehlo.slice %wide_stride [0:1, 0:5] : (tensor<10x257xf64>) -> tensor<1x5xf64>
  check.expect_eq_const %wide_row0, dense<[[0.0, 1.0, 2.0, 3.0, 4.0]]> : tensor<1x5xf64>
  %wide_col0 = stablehlo.slice %wide_stride [1:5, 0:1] : (tensor<10x257xf64>) -> tensor<4x1xf64>
  check.expect_eq_const %wide_col0, dense<[[-1.0], [-2.0], [-3.0], [-4.0]]> : tensor<4x1xf64>

  %in_range = func.call @gather_in_range(%x) : (tensor<300xf64>) -> tensor<4xf64>
  check.expect_eq_const %in_range, dense<[124.0, 125.0, 126.0, 127.0]> : tensor<4xf64>
  %unsigned_in_range = func.call @gather_unsigned_in_range(%x) : (tensor<300xf64>) -> tensor<4xf64>
  check.expect_eq_const %unsigned_in_range, dense<[126.0, 127.0, 128.0, 129.0]> : tensor<4xf64>
  %widened_in_range = func.call @gather_widened_in_range(%x) : (tensor<300xf64>) -> tensor<4xf64>
  check.expect_eq_const %widened_in_range, dense<[100.0, 101.0, 102.0, 103.0]> : tensor<4xf64>
  %converted_integers = func.call @gather_converted_integers(%x) : (tensor<300xf64>) -> tensor<4xf64>
  check.expect_eq_const %converted_integers, dense<[0.0, 2.0, 4.0, 6.0]> : tensor<4xf64>
  return
}
