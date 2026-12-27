// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_table_to_select" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_table_to_select(4)" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefix=LIMIT4
// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_table_to_select" --transform-interpreter --enzyme-hlo-remove-transform | stablehlo-translate - --interpret --allow-unregistered-dialect
// RUN: stablehlo-translate --interpret --allow-unregistered-dialect %s

// A gather that looks up single entries of a small one-dimensional table
// becomes a balanced tree of selects over the entries, clamping indices below 0
// to entry 0 and indices at or past the end to the last entry.

func.func @lookup(%table: tensor<3xf32>, %idx: tensor<2x3x1xi64>) -> tensor<2x3xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1>}> : (tensor<3xf32>, tensor<2x3x1xi64>) -> tensor<2x3xf32>
  return %g : tensor<2x3xf32>
}
// CHECK-LABEL: func.func @lookup(
// CHECK-SAME: %[[TABLE:.+]]: tensor<3xf32>, %[[IDX:.+]]: tensor<2x3x1xi64>)
// CHECK-NEXT: %[[N1:.+]] = stablehlo.constant dense<1> : tensor<2x3xi64>
// CHECK-NEXT: %[[N0:.+]] = stablehlo.constant dense<0> : tensor<2x3xi64>
// CHECK-NEXT: %[[I:.+]] = stablehlo.reshape %[[IDX]] : (tensor<2x3x1xi64>) -> tensor<2x3xi64>
// CHECK-NEXT: %[[LE0:.+]] = stablehlo.compare LE, %[[I]], %[[N0]] : (tensor<2x3xi64>, tensor<2x3xi64>) -> tensor<2x3xi1>
// CHECK-NEXT: %[[S0:.+]] = stablehlo.slice %[[TABLE]] [0:1] : (tensor<3xf32>) -> tensor<1xf32>
// CHECK-NEXT: %[[R0:.+]] = stablehlo.reshape %[[S0]] : (tensor<1xf32>) -> tensor<f32>
// CHECK-NEXT: %[[E0:.+]] = stablehlo.broadcast_in_dim %[[R0]], dims = [] : (tensor<f32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[LE1:.+]] = stablehlo.compare LE, %[[I]], %[[N1]] : (tensor<2x3xi64>, tensor<2x3xi64>) -> tensor<2x3xi1>
// CHECK-NEXT: %[[S1:.+]] = stablehlo.slice %[[TABLE]] [1:2] : (tensor<3xf32>) -> tensor<1xf32>
// CHECK-NEXT: %[[R1:.+]] = stablehlo.reshape %[[S1]] : (tensor<1xf32>) -> tensor<f32>
// CHECK-NEXT: %[[E1:.+]] = stablehlo.broadcast_in_dim %[[R1]], dims = [] : (tensor<f32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[S2:.+]] = stablehlo.slice %[[TABLE]] [2:3] : (tensor<3xf32>) -> tensor<1xf32>
// CHECK-NEXT: %[[R2:.+]] = stablehlo.reshape %[[S2]] : (tensor<1xf32>) -> tensor<f32>
// CHECK-NEXT: %[[E2:.+]] = stablehlo.broadcast_in_dim %[[R2]], dims = [] : (tensor<f32>) -> tensor<2x3xf32>
// CHECK-NEXT: %[[SEL1:.+]] = stablehlo.select %[[LE1]], %[[E1]], %[[E2]] : tensor<2x3xi1>, tensor<2x3xf32>
// CHECK-NEXT: %[[SEL0:.+]] = stablehlo.select %[[LE0]], %[[E0]], %[[SEL1]] : tensor<2x3xi1>, tensor<2x3xf32>
// CHECK-NEXT: return %[[SEL0]]

// Four entries form a depth-2 balanced tree (root pivot 1, left pivot 0,
// right pivot 2).
func.func @lookup_four(%table: tensor<4xf32>, %idx: tensor<4xi64>) -> tensor<4xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<4xf32>, tensor<4xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @lookup_four(
// CHECK-SAME: %[[TABLE:.+]]: tensor<4xf32>, %[[IDX:.+]]: tensor<4xi64>)
// CHECK-NEXT: %[[N2:.+]] = stablehlo.constant dense<2> : tensor<4xi64>
// CHECK-NEXT: %[[N0:.+]] = stablehlo.constant dense<0> : tensor<4xi64>
// CHECK-NEXT: %[[N1:.+]] = stablehlo.constant dense<1> : tensor<4xi64>
// CHECK-NEXT: %[[LE1:.+]] = stablehlo.compare LE, %[[IDX]], %[[N1]] : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
// CHECK-NEXT: %[[LE0:.+]] = stablehlo.compare LE, %[[IDX]], %[[N0]] : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
// CHECK-NEXT: %[[S0:.+]] = stablehlo.slice %[[TABLE]] [0:1]
// CHECK-NEXT: %[[R0:.+]] = stablehlo.reshape %[[S0]]
// CHECK-NEXT: %[[E0:.+]] = stablehlo.broadcast_in_dim %[[R0]]
// CHECK-NEXT: %[[S1:.+]] = stablehlo.slice %[[TABLE]] [1:2]
// CHECK-NEXT: %[[R1:.+]] = stablehlo.reshape %[[S1]]
// CHECK-NEXT: %[[E1:.+]] = stablehlo.broadcast_in_dim %[[R1]]
// CHECK-NEXT: %[[LO:.+]] = stablehlo.select %[[LE0]], %[[E0]], %[[E1]]
// CHECK-NEXT: %[[LE2:.+]] = stablehlo.compare LE, %[[IDX]], %[[N2]] : (tensor<4xi64>, tensor<4xi64>) -> tensor<4xi1>
// CHECK-NEXT: %[[S2:.+]] = stablehlo.slice %[[TABLE]] [2:3]
// CHECK-NEXT: %[[R2:.+]] = stablehlo.reshape %[[S2]]
// CHECK-NEXT: %[[E2:.+]] = stablehlo.broadcast_in_dim %[[R2]]
// CHECK-NEXT: %[[S3:.+]] = stablehlo.slice %[[TABLE]] [3:4]
// CHECK-NEXT: %[[R3:.+]] = stablehlo.reshape %[[S3]]
// CHECK-NEXT: %[[E3:.+]] = stablehlo.broadcast_in_dim %[[R3]]
// CHECK-NEXT: %[[HI:.+]] = stablehlo.select %[[LE2]], %[[E2]], %[[E3]]
// CHECK-NEXT: %[[OUT:.+]] = stablehlo.select %[[LE1]], %[[LO]], %[[HI]]
// CHECK-NEXT: return %[[OUT]]
// LIMIT4-LABEL: func.func @lookup_four(
// LIMIT4-NOT: stablehlo.gather
// LIMIT4: return

// Five entries exceed gather_table_to_select(4) but fit the default limit (32).
func.func @lookup_five(%table: tensor<5xf32>, %idx: tensor<4x1xi64>) -> tensor<4xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<5xf32>, tensor<4x1xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @lookup_five(
// CHECK-NOT: stablehlo.gather
// CHECK: return
// LIMIT4-LABEL: func.func @lookup_five(
// LIMIT4-NEXT: %[[G:.+]] = "stablehlo.gather"
// LIMIT4-NEXT: return %[[G]]

// The level of each column, held as one-based i16.
func.func @level_of_column(%z: tensor<3xf32>, %k: tensor<2x2xi16>) -> tensor<2x2xf32> {
  %one = stablehlo.constant dense<1> : tensor<2x2xi64>
  %k64 = stablehlo.convert %k : (tensor<2x2xi16>) -> tensor<2x2xi64>
  %k0 = stablehlo.subtract %k64, %one : tensor<2x2xi64>
  %idx = stablehlo.reshape %k0 : (tensor<2x2xi64>) -> tensor<2x2x1xi64>
  %g = "stablehlo.gather"(%z, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1>}> : (tensor<3xf32>, tensor<2x2x1xi64>) -> tensor<2x2xf32>
  return %g : tensor<2x2xf32>
}
// CHECK-LABEL: func.func @level_of_column(
// CHECK: %[[K0:.+]] = stablehlo.subtract
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.compare LE, %[[K0]], %{{.+}} : (tensor<2x2xi64>, tensor<2x2xi64>) -> tensor<2x2xi1>
// CHECK: stablehlo.compare LE, %[[K0]], %{{.+}} : (tensor<2x2xi64>, tensor<2x2xi64>) -> tensor<2x2xi1>
// CHECK: return

// Unsigned indices are compared as unsigned.
func.func @unsigned_index(%table: tensor<3xf32>, %idx: tensor<4x1xui8>) -> tensor<4xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<3xf32>, tensor<4x1xui8>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @unsigned_index(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.compare LE, %{{.+}}, %{{.+}} : (tensor<4xui8>, tensor<4xui8>) -> tensor<4xi1>
// CHECK: stablehlo.compare LE, %{{.+}}, %{{.+}} : (tensor<4xui8>, tensor<4xui8>) -> tensor<4xi1>
// CHECK: return

// An uncollapsed entry keeps its size-1 dimension in the result.
func.func @uncollapsed(%table: tensor<3xf32>, %idx: tensor<4x1xi64>) -> tensor<1x4xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<3xf32>, tensor<4x1xi64>) -> tensor<1x4xf32>
  return %g : tensor<1x4xf32>
}
// CHECK-LABEL: func.func @uncollapsed(
// CHECK-SAME: %[[TABLE:.+]]: tensor<3xf32>, %[[IDX:.+]]: tensor<4x1xi64>)
// CHECK: %[[I:.+]] = stablehlo.reshape %[[IDX]] : (tensor<4x1xi64>) -> tensor<1x4xi64>
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.compare LE, %[[I]], %{{.+}} : (tensor<1x4xi64>, tensor<1x4xi64>) -> tensor<1x4xi1>
// CHECK: %[[SEL1:.+]] = stablehlo.select
// CHECK: %[[SEL0:.+]] = stablehlo.select %{{.+}}, %{{.+}}, %[[SEL1]] : tensor<1x4xi1>, tensor<1x4xf32>
// CHECK-NEXT: return %[[SEL0]]

// Scalar (0-D) lookup result.
func.func @scalar_result(%table: tensor<3xf32>, %idx: tensor<1xi64>) -> tensor<f32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 0>, slice_sizes = array<i64: 1>}> : (tensor<3xf32>, tensor<1xi64>) -> tensor<f32>
  return %g : tensor<f32>
}
// CHECK-LABEL: func.func @scalar_result(
// CHECK-NOT: stablehlo.gather
// CHECK: stablehlo.compare LE, %{{.+}}, %{{.+}} : (tensor<i64>, tensor<i64>) -> tensor<i1>
// CHECK: %[[SEL1:.+]] = stablehlo.select %{{.+}}, %{{.+}}, %{{.+}} : tensor<i1>, tensor<f32>
// CHECK-NEXT: %[[SEL0:.+]] = stablehlo.select %{{.+}}, %{{.+}}, %[[SEL1]] : tensor<i1>, tensor<f32>
// CHECK-NEXT: return %[[SEL0]]

// Nine entries fit signed i4 (max pivot is 7); seventeen fit unsigned ui4
// (max pivot is 15).
func.func @i4_boundary(%table: tensor<9xf32>, %idx: tensor<4x1xi4>) -> tensor<4xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<9xf32>, tensor<4x1xi4>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @i4_boundary(
// CHECK-NOT: stablehlo.gather
// CHECK: return

func.func @ui4_boundary(%table: tensor<17xf32>, %idx: tensor<4x1xui4>) -> tensor<4xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<17xf32>, tensor<4x1xui4>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @ui4_boundary(
// CHECK-NOT: stablehlo.gather
// CHECK: return

// A table of more than 32 entries is left alone by default.
func.func @large_table(%table: tensor<33xf32>, %idx: tensor<4x1xi64>) -> tensor<4xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<33xf32>, tensor<4x1xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @large_table(
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: return %[[G]]

// So is a gather of windows of two entries,
func.func @window(%table: tensor<3xf32>, %idx: tensor<4x1xi64>) -> tensor<4x2xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 2>}> : (tensor<3xf32>, tensor<4x1xi64>) -> tensor<4x2xf32>
  return %g : tensor<4x2xf32>
}
// CHECK-LABEL: func.func @window(
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: return %[[G]]

// a gather of the rows of a matrix,
func.func @rows(%matrix: tensor<3x2xf32>, %idx: tensor<4x1xi64>) -> tensor<4x2xf32> {
  %g = "stablehlo.gather"(%matrix, %idx) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 2>}> : (tensor<3x2xf32>, tensor<4x1xi64>) -> tensor<4x2xf32>
  return %g : tensor<4x2xf32>
}
// CHECK-LABEL: func.func @rows(
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: return %[[G]]

// a gather without index components, which reads the first entry throughout,
func.func @no_index_components(%table: tensor<3xf32>, %idx: tensor<4x0xi64>) -> tensor<4xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<3xf32>, tensor<4x0xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @no_index_components(
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: return %[[G]]

// a table of one entry,
func.func @single_entry(%table: tensor<1xf32>, %idx: tensor<4x1xi64>) -> tensor<4xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<1xf32>, tensor<4x1xi64>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @single_entry(
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: return %[[G]]

// an empty result,
func.func @empty_result(%table: tensor<3xf32>, %idx: tensor<0x1xi64>) -> tensor<0xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<3xf32>, tensor<0x1xi64>) -> tensor<0xf32>
  return %g : tensor<0xf32>
}
// CHECK-LABEL: func.func @empty_result(
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: return %[[G]]

// and indices too narrow to represent the largest pivot (i4 ends at 7, so 10
// entries need pivot 8).
func.func @narrow_index(%table: tensor<10xf32>, %idx: tensor<4x1xi4>) -> tensor<4xf32> {
  %g = "stablehlo.gather"(%table, %idx) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>}> : (tensor<10xf32>, tensor<4x1xi4>) -> tensor<4xf32>
  return %g : tensor<4xf32>
}
// CHECK-LABEL: func.func @narrow_index(
// CHECK-NEXT: %[[G:.+]] = "stablehlo.gather"
// CHECK-NEXT: return %[[G]]

func.func @main() {
  %table = stablehlo.constant dense<[-0.0, 20.0, 30.0]> : tensor<3xf32>

  // Indices below 0 and past the end read the first and the last entry.
  %i0 = stablehlo.constant dense<[[[-5], [0], [1]], [[2], [3], [7]]]> : tensor<2x3x1xi64>
  %r0 = func.call @lookup(%table, %i0) : (tensor<3xf32>, tensor<2x3x1xi64>) -> tensor<2x3xf32>
  %e0 = stablehlo.constant dense<[[-0.0, -0.0, 20.0], [30.0, 30.0, 30.0]]> : tensor<2x3xf32>
  "check.expect_eq"(%r0, %e0) : (tensor<2x3xf32>, tensor<2x3xf32>) -> ()

  %t4 = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  %i4 = stablehlo.constant dense<[-2, 1, 2, 9]> : tensor<4xi64>
  %r4 = func.call @lookup_four(%t4, %i4) : (tensor<4xf32>, tensor<4xi64>) -> tensor<4xf32>
  %e4 = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  "check.expect_eq"(%r4, %e4) : (tensor<4xf32>, tensor<4xf32>) -> ()

  %t5 = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0, 5.0]> : tensor<5xf32>
  %i5 = stablehlo.constant dense<[[-1], [0], [3], [5]]> : tensor<4x1xi64>
  %r5 = func.call @lookup_five(%t5, %i5) : (tensor<5xf32>, tensor<4x1xi64>) -> tensor<4xf32>
  %e5 = stablehlo.constant dense<[1.0, 1.0, 4.0, 5.0]> : tensor<4xf32>
  "check.expect_eq"(%r5, %e5) : (tensor<4xf32>, tensor<4xf32>) -> ()

  %k1 = stablehlo.constant dense<[[3, 1], [0, 2]]> : tensor<2x2xi16>
  %r1 = func.call @level_of_column(%table, %k1) : (tensor<3xf32>, tensor<2x2xi16>) -> tensor<2x2xf32>
  %e1 = stablehlo.constant dense<[[30.0, -0.0], [-0.0, 20.0]]> : tensor<2x2xf32>
  "check.expect_eq"(%r1, %e1) : (tensor<2x2xf32>, tensor<2x2xf32>) -> ()

  // 200 is -56 if read as signed.
  %i2 = stablehlo.constant dense<[[0], [1], [2], [200]]> : tensor<4x1xui8>
  %r2 = func.call @unsigned_index(%table, %i2) : (tensor<3xf32>, tensor<4x1xui8>) -> tensor<4xf32>
  %e2 = stablehlo.constant dense<[-0.0, 20.0, 30.0, 30.0]> : tensor<4xf32>
  "check.expect_eq"(%r2, %e2) : (tensor<4xf32>, tensor<4xf32>) -> ()

  %i3 = stablehlo.constant dense<[[2], [0], [1], [-1]]> : tensor<4x1xi64>
  %r3 = func.call @uncollapsed(%table, %i3) : (tensor<3xf32>, tensor<4x1xi64>) -> tensor<1x4xf32>
  %e3 = stablehlo.constant dense<[[30.0, -0.0, 20.0, -0.0]]> : tensor<1x4xf32>
  "check.expect_eq"(%r3, %e3) : (tensor<1x4xf32>, tensor<1x4xf32>) -> ()

  %is = stablehlo.constant dense<[1]> : tensor<1xi64>
  %rs = func.call @scalar_result(%table, %is) : (tensor<3xf32>, tensor<1xi64>) -> tensor<f32>
  %es = stablehlo.constant dense<20.0> : tensor<f32>
  "check.expect_eq"(%rs, %es) : (tensor<f32>, tensor<f32>) -> ()

  %t9 = stablehlo.constant dense<[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]> : tensor<9xf32>
  %i9 = stablehlo.constant dense<[[-8], [0], [6], [7]]> : tensor<4x1xi4>
  %r9 = func.call @i4_boundary(%t9, %i9) : (tensor<9xf32>, tensor<4x1xi4>) -> tensor<4xf32>
  %e9 = stablehlo.constant dense<[0.0, 0.0, 6.0, 7.0]> : tensor<4xf32>
  "check.expect_eq"(%r9, %e9) : (tensor<4xf32>, tensor<4xf32>) -> ()

  %t17 = stablehlo.constant dense<[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]> : tensor<17xf32>
  %i17 = stablehlo.constant dense<[[0], [7], [8], [15]]> : tensor<4x1xui4>
  %r17 = func.call @ui4_boundary(%t17, %i17) : (tensor<17xf32>, tensor<4x1xui4>) -> tensor<4xf32>
  %e17 = stablehlo.constant dense<[0.0, 7.0, 8.0, 15.0]> : tensor<4xf32>
  "check.expect_eq"(%r17, %e17) : (tensor<4xf32>, tensor<4xf32>) -> ()
  return
}
