// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=select_static_mask_to_dus" --transform-interpreter --enzyme-hlo-remove-transform --split-input-file %s | FileCheck %s

// One element: the conjunction of a row and a column.
func.func @corner(%a: tensor<1x8x8xf32>, %b: tensor<1x8x8xf32>) -> tensor<1x8x8xf32> {
  %true = stablehlo.constant dense<true> : tensor<1x1x8xi1>
  %column = stablehlo.constant dense<true> : tensor<1x8x1xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %row_mask = stablehlo.pad %true, %false, low = [0, 7, 0], high = [0, 0, 0], interior = [0, 0, 0] : (tensor<1x1x8xi1>, tensor<i1>) -> tensor<1x8x8xi1>
  %column_mask = stablehlo.pad %column, %false, low = [0, 0, 0], high = [0, 0, 7], interior = [0, 0, 0] : (tensor<1x8x1xi1>, tensor<i1>) -> tensor<1x8x8xi1>
  %mask = stablehlo.and %row_mask, %column_mask : tensor<1x8x8xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<1x8x8xi1>, tensor<1x8x8xf32>
  return %result : tensor<1x8x8xf32>
}

// CHECK-LABEL: func.func @corner(
// CHECK-SAME:      %[[A:.+]]: tensor<1x8x8xf32>, %[[B:.+]]: tensor<1x8x8xf32>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[C7:.+]] = stablehlo.constant dense<7> : tensor<i32>
// CHECK:         %[[SLICE:.+]] = stablehlo.slice %[[A]] [0:1, 7:8, 0:1]
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[SLICE]], %[[C0]], %[[C7]], %[[C0]]
// CHECK:         return %[[DUS]]

// -----

// One element of a constant, repeated eight times by a broadcast and a reshape,
// which is the most boxes a mask holds. The conjunction keeps the first
// repetition.
func.func @reshaped_constant(%a: tensor<1x4x16xf32>, %b: tensor<1x4x16xf32>) -> tensor<1x4x16xf32> {
  %element = stablehlo.constant dense<[[[false, false], [false, false]], [[false, false], [true, false]]]> : tensor<2x2x2xi1>
  %repeated = stablehlo.broadcast_in_dim %element, dims = [0, 1, 3] : (tensor<2x2x2xi1>) -> tensor<2x2x8x2xi1>
  %reshaped = stablehlo.reshape %repeated : (tensor<2x2x8x2xi1>) -> tensor<1x4x16xi1>
  %true = stablehlo.constant dense<true> : tensor<1x4x2xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %first = stablehlo.pad %true, %false, low = [0, 0, 0], high = [0, 0, 14], interior = [0, 0, 0] : (tensor<1x4x2xi1>, tensor<i1>) -> tensor<1x4x16xi1>
  %mask = stablehlo.and %reshaped, %first : tensor<1x4x16xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<1x4x16xi1>, tensor<1x4x16xf32>
  return %result : tensor<1x4x16xf32>
}

// CHECK-LABEL: func.func @reshaped_constant(
// CHECK-SAME:      %[[A:.+]]: tensor<1x4x16xf32>, %[[B:.+]]: tensor<1x4x16xf32>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK:         %[[SLICE:.+]] = stablehlo.slice %[[A]] [0:1, 3:4, 0:1]
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[SLICE]], %[[C0]], %[[C3]], %[[C0]]
// CHECK:         return %[[DUS]]

// -----

// The predicate holds on all but the last row and the last column, which are
// written instead.
func.func @interior(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %inside_rows = stablehlo.constant dense<[[true], [true], [true], [false]]> : tensor<4x1xi1>
  %inside_columns = stablehlo.constant dense<[true, true, true, false]> : tensor<4xi1>
  %rows = stablehlo.broadcast_in_dim %inside_rows, dims = [0, 1] : (tensor<4x1xi1>) -> tensor<4x4xi1>
  %columns = stablehlo.broadcast_in_dim %inside_columns, dims = [1] : (tensor<4xi1>) -> tensor<4x4xi1>
  %mask = stablehlo.and %rows, %columns : tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @interior(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xf32>, %[[B:.+]]: tensor<4x4xf32>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK:         %[[ROW:.+]] = stablehlo.slice %[[B]] [3:4, 0:4]
// CHECK:         %[[DUS0:.+]] = stablehlo.dynamic_update_slice %[[A]], %[[ROW]], %[[C3]], %[[C0]]
// CHECK:         %[[COLUMN:.+]] = stablehlo.slice %[[B]] [0:3, 3:4]
// CHECK:         %[[DUS1:.+]] = stablehlo.dynamic_update_slice %[[DUS0]], %[[COLUMN]], %[[C0]], %[[C3]]
// CHECK:         return %[[DUS1]]

// -----

// The negation of a column, through a slice, a reverse and a transpose: all
// but the last row.
func.func @views(%a: tensor<4x6xf32>, %b: tensor<4x6xf32>) -> tensor<4x6xf32> {
  %true = stablehlo.constant dense<true> : tensor<7x1xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %column = stablehlo.pad %true, %false, low = [0, 1], high = [0, 3], interior = [0, 0] : (tensor<7x1xi1>, tensor<i1>) -> tensor<7x5xi1>
  %not = stablehlo.not %column : tensor<7x5xi1>
  %sliced = stablehlo.slice %not [1:7, 1:5] : (tensor<7x5xi1>) -> tensor<6x4xi1>
  %reversed = stablehlo.reverse %sliced, dims = [1] : tensor<6x4xi1>
  %mask = stablehlo.transpose %reversed, dims = [1, 0] : (tensor<6x4xi1>) -> tensor<4x6xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<4x6xi1>, tensor<4x6xf32>
  return %result : tensor<4x6xf32>
}

// CHECK-LABEL: func.func @views(
// CHECK-SAME:      %[[A:.+]]: tensor<4x6xf32>, %[[B:.+]]: tensor<4x6xf32>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK:         %[[SLICE:.+]] = stablehlo.slice %[[B]] [3:4, 0:6]
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[A]], %[[SLICE]], %[[C3]], %[[C0]]
// CHECK:         return %[[DUS]]

// -----

// A range of a vector, reshaped into three dimensions. It lies in the second
// matrix: the end of its first row, the start of its third and its second.
func.func @reshaped_range(%a: tensor<2x4x4xf32>, %b: tensor<2x4x4xf32>) -> tensor<2x4x4xf32> {
  %true = stablehlo.constant dense<true> : tensor<6xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %range = stablehlo.pad %true, %false, low = [19], high = [7], interior = [0] : (tensor<6xi1>, tensor<i1>) -> tensor<32xi1>
  %mask = stablehlo.reshape %range : (tensor<32xi1>) -> tensor<2x4x4xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<2x4x4xi1>, tensor<2x4x4xf32>
  return %result : tensor<2x4x4xf32>
}

// CHECK-LABEL: func.func @reshaped_range(
// CHECK-SAME:      %[[A:.+]]: tensor<2x4x4xf32>, %[[B:.+]]: tensor<2x4x4xf32>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i32>
// CHECK-DAG:     %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK-DAG:     %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK:         %[[END:.+]] = stablehlo.slice %[[A]] [1:2, 0:1, 3:4]
// CHECK:         %[[DUS0:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[END]], %[[C1]], %[[C0]], %[[C3]]
// CHECK:         %[[START:.+]] = stablehlo.slice %[[A]] [1:2, 2:3, 0:1]
// CHECK:         %[[DUS1:.+]] = stablehlo.dynamic_update_slice %[[DUS0]], %[[START]], %[[C1]], %[[C2]], %[[C0]]
// CHECK:         %[[ROW:.+]] = stablehlo.slice %[[A]] [1:2, 1:2, 0:4]
// CHECK:         %[[DUS2:.+]] = stablehlo.dynamic_update_slice %[[DUS1]], %[[ROW]], %[[C1]], %[[C1]], %[[C0]]
// CHECK:         return %[[DUS2]]

// -----

// Two rows of a matrix, reshaped into a vector: one range.
func.func @reshaped_rows(%a: tensor<16xf32>, %b: tensor<16xf32>) -> tensor<16xf32> {
  %true = stablehlo.constant dense<true> : tensor<2x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %rows = stablehlo.pad %true, %false, low = [1, 0], high = [1, 0], interior = [0, 0] : (tensor<2x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %mask = stablehlo.reshape %rows : (tensor<4x4xi1>) -> tensor<16xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<16xi1>, tensor<16xf32>
  return %result : tensor<16xf32>
}

// CHECK-LABEL: func.func @reshaped_rows(
// CHECK-SAME:      %[[A:.+]]: tensor<16xf32>, %[[B:.+]]: tensor<16xf32>)
// CHECK:         %[[C4:.+]] = stablehlo.constant dense<4> : tensor<i32>
// CHECK:         %[[SLICE:.+]] = stablehlo.slice %[[A]] [4:12]
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[SLICE]], %[[C4]]
// CHECK:         return %[[DUS]]

// -----

// Two masks without a common element: the predicate holds nowhere.
func.func @nowhere(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %true = stablehlo.constant dense<true> : tensor<1x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %first = stablehlo.pad %true, %false, low = [0, 0], high = [3, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %last = stablehlo.pad %true, %false, low = [3, 0], high = [0, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %mask = stablehlo.and %first, %last : tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @nowhere(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xf32>, %[[B:.+]]: tensor<4x4xf32>)
// CHECK-NOT:     stablehlo.select
// CHECK:         return %[[B]]

// -----

// A predicate that is not known at compile time.
func.func @dynamic(%p: tensor<4x4xi1>, %a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %true = stablehlo.constant dense<true> : tensor<1x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %first = stablehlo.pad %true, %false, low = [0, 0], high = [3, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %mask = stablehlo.and %first, %p : tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @dynamic(
// CHECK:         stablehlo.select
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Interior padding, negative padding and strides are not followed.
func.func @unfollowed(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>) {
  %false = stablehlo.constant dense<false> : tensor<i1>
  %rows = stablehlo.constant dense<true> : tensor<2x4xi1>
  %interior = stablehlo.pad %rows, %false, low = [0, 0], high = [1, 0], interior = [1, 0] : (tensor<2x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %row = stablehlo.constant dense<true> : tensor<1x4xi1>
  %five = stablehlo.pad %row, %false, low = [0, 0], high = [4, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<5x4xi1>
  %negative = stablehlo.pad %five, %false, low = [0, 0], high = [-1, 0], interior = [0, 0] : (tensor<5x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %seven = stablehlo.pad %row, %false, low = [0, 0], high = [6, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<7x4xi1>
  %strided = stablehlo.slice %seven [0:7:2, 0:4] : (tensor<7x4xi1>) -> tensor<4x4xi1>
  %result0 = stablehlo.select %interior, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  %result1 = stablehlo.select %negative, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  %result2 = stablehlo.select %strided, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result0, %result1, %result2 : tensor<4x4xf32>, tensor<4x4xf32>, tensor<4x4xf32>
}

// CHECK-LABEL: func.func @unfollowed(
// CHECK-NOT:     stablehlo.dynamic_update_slice
// CHECK:         stablehlo.select
// CHECK-NOT:     stablehlo.dynamic_update_slice
// CHECK:         stablehlo.select
// CHECK-NOT:     stablehlo.dynamic_update_slice
// CHECK:         stablehlo.select
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// A tensor without elements has no box.
func.func @empty(%a: tensor<4x0xf32>, %b: tensor<4x0xf32>) -> tensor<4x0xf32> {
  %first = stablehlo.constant dense<[true, false, false, false]> : tensor<4xi1>
  %mask = stablehlo.broadcast_in_dim %first, dims = [0] : (tensor<4xi1>) -> tensor<4x0xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<4x0xi1>, tensor<4x0xf32>
  return %result : tensor<4x0xf32>
}

// CHECK-LABEL: func.func @empty(
// CHECK:         stablehlo.select
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// A scalar predicate selects an operand as a whole.
func.func @scalar(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %values = stablehlo.constant dense<[true, false]> : tensor<2xi1>
  %first = stablehlo.slice %values [0:1] : (tensor<2xi1>) -> tensor<1xi1>
  %pred = stablehlo.reshape %first : (tensor<1xi1>) -> tensor<i1>
  %result = stablehlo.select %pred, %a, %b : tensor<i1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @scalar(
// CHECK:         stablehlo.select
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Eight operations from the predicate to the constant are looked through, and
// nine are not.
func.func @deep(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4x4xf32>) {
  %true = stablehlo.constant dense<true> : tensor<1x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %not0 = stablehlo.pad %true, %false, low = [0, 0], high = [3, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %not1 = stablehlo.not %not0 : tensor<4x4xi1>
  %not2 = stablehlo.not %not1 : tensor<4x4xi1>
  %not3 = stablehlo.not %not2 : tensor<4x4xi1>
  %not4 = stablehlo.not %not3 : tensor<4x4xi1>
  %not5 = stablehlo.not %not4 : tensor<4x4xi1>
  %not6 = stablehlo.not %not5 : tensor<4x4xi1>
  %not7 = stablehlo.not %not6 : tensor<4x4xi1>
  %not8 = stablehlo.not %not7 : tensor<4x4xi1>
  %eight = stablehlo.select %not7, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  %nine = stablehlo.select %not8, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %eight, %nine : tensor<4x4xf32>, tensor<4x4xf32>
}

// CHECK-LABEL: func.func @deep(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xf32>, %[[B:.+]]: tensor<4x4xf32>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[SLICE:.+]] = stablehlo.slice %[[B]] [0:1, 0:4]
// CHECK-DAG:     %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[A]], %[[SLICE]], %[[C0]], %[[C0]]
// CHECK-DAG:     %[[SELECT:.+]] = stablehlo.select %{{.+}}, %[[A]], %[[B]]
// CHECK:         return %[[DUS]], %[[SELECT]]

// -----

// Four single elements of a constant: one update each.
func.func @corners(%a: tensor<3x3xf32>, %b: tensor<3x3xf32>) -> tensor<3x3xf32> {
  %mask = stablehlo.constant dense<[[true, false, true], [false, false, false], [true, false, true]]> : tensor<3x3xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<3x3xi1>, tensor<3x3xf32>
  return %result : tensor<3x3xf32>
}

// CHECK-LABEL: func.func @corners(
// CHECK-SAME:      %[[A:.+]]: tensor<3x3xf32>, %[[B:.+]]: tensor<3x3xf32>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK:         %[[SLICE0:.+]] = stablehlo.slice %[[A]] [0:1, 0:1]
// CHECK:         %[[DUS0:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[SLICE0]], %[[C0]], %[[C0]]
// CHECK:         %[[SLICE1:.+]] = stablehlo.slice %[[A]] [0:1, 2:3]
// CHECK:         %[[DUS1:.+]] = stablehlo.dynamic_update_slice %[[DUS0]], %[[SLICE1]], %[[C0]], %[[C2]]
// CHECK:         %[[SLICE2:.+]] = stablehlo.slice %[[A]] [2:3, 0:1]
// CHECK:         %[[DUS2:.+]] = stablehlo.dynamic_update_slice %[[DUS1]], %[[SLICE2]], %[[C2]], %[[C0]]
// CHECK:         %[[SLICE3:.+]] = stablehlo.slice %[[A]] [2:3, 2:3]
// CHECK:         %[[DUS3:.+]] = stablehlo.dynamic_update_slice %[[DUS2]], %[[SLICE3]], %[[C2]], %[[C2]]
// CHECK:         return %[[DUS3]]

// -----

// Five single elements: one more update than is written.
func.func @five_elements(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %mask = stablehlo.constant dense<[[true, false, true, false], [false, true, false, false], [true, false, true, false], [false, false, false, false]]> : tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @five_elements(
// CHECK:         stablehlo.select
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Nine single elements are more than a mask holds, although the conjunction
// keeps one of them.
func.func @nine_elements(%a: tensor<6x6xf32>, %b: tensor<6x6xf32>) -> tensor<6x6xf32> {
  %elements = stablehlo.constant dense<[[true, false, true, false, true, false], [false, false, false, false, false, false], [true, false, true, false, true, false], [false, false, false, false, false, false], [true, false, true, false, true, false], [false, false, false, false, false, false]]> : tensor<6x6xi1>
  %true = stablehlo.constant dense<true> : tensor<1x1xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %first = stablehlo.pad %true, %false, low = [0, 0], high = [5, 5], interior = [0, 0] : (tensor<1x1xi1>, tensor<i1>) -> tensor<6x6xi1>
  %mask = stablehlo.and %elements, %first : tensor<6x6xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<6x6xi1>, tensor<6x6xf32>
  return %result : tensor<6x6xf32>
}

// CHECK-LABEL: func.func @nine_elements(
// CHECK:         stablehlo.select
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// The disjunction of the first and the last row.
func.func @either(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %true = stablehlo.constant dense<true> : tensor<1x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %first = stablehlo.pad %true, %false, low = [0, 0], high = [3, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %last = stablehlo.pad %true, %false, low = [3, 0], high = [0, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %mask = stablehlo.or %first, %last : tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @either(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xf32>, %[[B:.+]]: tensor<4x4xf32>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK:         %[[FIRST:.+]] = stablehlo.slice %[[A]] [0:1, 0:4]
// CHECK:         %[[DUS0:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[FIRST]], %[[C0]], %[[C0]]
// CHECK:         %[[LAST:.+]] = stablehlo.slice %[[A]] [3:4, 0:4]
// CHECK:         %[[DUS1:.+]] = stablehlo.dynamic_update_slice %[[DUS0]], %[[LAST]], %[[C3]], %[[C0]]
// CHECK:         return %[[DUS1]]

// -----

// The disjunction of a row and a column: the element in both is written once.
func.func @overlapping(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %true_row = stablehlo.constant dense<true> : tensor<1x4xi1>
  %true_column = stablehlo.constant dense<true> : tensor<4x1xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %row = stablehlo.pad %true_row, %false, low = [0, 0], high = [3, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %column = stablehlo.pad %true_column, %false, low = [0, 0], high = [0, 3], interior = [0, 0] : (tensor<4x1xi1>, tensor<i1>) -> tensor<4x4xi1>
  %mask = stablehlo.or %row, %column : tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @overlapping(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xf32>, %[[B:.+]]: tensor<4x4xf32>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i32>
// CHECK:         %[[ROW:.+]] = stablehlo.slice %[[A]] [0:1, 0:4]
// CHECK:         %[[DUS0:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[ROW]], %[[C0]], %[[C0]]
// CHECK:         %[[COLUMN:.+]] = stablehlo.slice %[[A]] [1:4, 0:1]
// CHECK:         %[[DUS1:.+]] = stablehlo.dynamic_update_slice %[[DUS0]], %[[COLUMN]], %[[C1]], %[[C0]]
// CHECK:         return %[[DUS1]]

// -----

// A constant that is false on one element, padded with false: the predicate
// holds on the rest of the constant.
func.func @padded_hole(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %hole = stablehlo.constant dense<[[true, false], [true, true]]> : tensor<2x2xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %mask = stablehlo.pad %hole, %false, low = [1, 1], high = [1, 1], interior = [0, 0] : (tensor<2x2xi1>, tensor<i1>) -> tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @padded_hole(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xf32>, %[[B:.+]]: tensor<4x4xf32>)
// CHECK-DAG:     %[[C1:.+]] = stablehlo.constant dense<1> : tensor<i32>
// CHECK-DAG:     %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK:         %[[ROW:.+]] = stablehlo.slice %[[A]] [2:3, 1:3]
// CHECK:         %[[DUS0:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[ROW]], %[[C2]], %[[C1]]
// CHECK:         %[[ELEMENT:.+]] = stablehlo.slice %[[A]] [1:2, 1:2]
// CHECK:         %[[DUS1:.+]] = stablehlo.dynamic_update_slice %[[DUS0]], %[[ELEMENT]], %[[C1]], %[[C1]]
// CHECK:         return %[[DUS1]]

// -----

// A predicate that an update writes into: the first row of the operand, where
// the first element of the update does not hold.
func.func @updated(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %true = stablehlo.constant dense<true> : tensor<1x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %first = stablehlo.pad %true, %false, low = [0, 0], high = [3, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %update = stablehlo.constant dense<[[false, true]]> : tensor<1x2xi1>
  %row = stablehlo.constant dense<0> : tensor<i64>
  %column = stablehlo.constant dense<1> : tensor<i64>
  %mask = stablehlo.dynamic_update_slice %first, %update, %row, %column : (tensor<4x4xi1>, tensor<1x2xi1>, tensor<i64>, tensor<i64>) -> tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @updated(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xf32>, %[[B:.+]]: tensor<4x4xf32>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK-DAG:     %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK:         %[[BEFORE:.+]] = stablehlo.slice %[[A]] [0:1, 0:1]
// CHECK:         %[[DUS0:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[BEFORE]], %[[C0]], %[[C0]]
// CHECK:         %[[AFTER:.+]] = stablehlo.slice %[[A]] [0:1, 3:4]
// CHECK:         %[[DUS1:.+]] = stablehlo.dynamic_update_slice %[[DUS0]], %[[AFTER]], %[[C0]], %[[C3]]
// CHECK:         %[[ELEMENT:.+]] = stablehlo.slice %[[A]] [0:1, 2:3]
// CHECK:         %[[DUS2:.+]] = stablehlo.dynamic_update_slice %[[DUS1]], %[[ELEMENT]], %[[C0]], %[[C2]]
// CHECK:         return %[[DUS2]]

// -----

// An update whose start would move it out of the operand is written at the
// closest start that keeps it inside: the last two columns.
func.func @clamped_update(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %true = stablehlo.constant dense<true> : tensor<1x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %first = stablehlo.pad %true, %false, low = [0, 0], high = [3, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %update = stablehlo.constant dense<true> : tensor<1x2xi1>
  %row = stablehlo.constant dense<3> : tensor<i64>
  %column = stablehlo.constant dense<3> : tensor<i64>
  %mask = stablehlo.dynamic_update_slice %first, %update, %row, %column : (tensor<4x4xi1>, tensor<1x2xi1>, tensor<i64>, tensor<i64>) -> tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @clamped_update(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xf32>, %[[B:.+]]: tensor<4x4xf32>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[C2:.+]] = stablehlo.constant dense<2> : tensor<i32>
// CHECK-DAG:     %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK:         %[[FIRST:.+]] = stablehlo.slice %[[A]] [0:1, 0:4]
// CHECK:         %[[DUS0:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[FIRST]], %[[C0]], %[[C0]]
// CHECK:         %[[UPDATE:.+]] = stablehlo.slice %[[A]] [3:4, 2:4]
// CHECK:         %[[DUS1:.+]] = stablehlo.dynamic_update_slice %[[DUS0]], %[[UPDATE]], %[[C3]], %[[C2]]
// CHECK:         return %[[DUS1]]

// -----

// A select of booleans that is written with logical operations: one element
// of the first value and the rest of the second.
func.func @logical(%a: tensor<4x4xi1>, %b: tensor<4x4xi1>) -> tensor<4x4xi1> {
  %true = stablehlo.constant dense<true> : tensor<1x1xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %mask = stablehlo.pad %true, %false, low = [3, 0], high = [0, 3], interior = [0, 0] : (tensor<1x1xi1>, tensor<i1>) -> tensor<4x4xi1>
  %rest = stablehlo.not %mask : tensor<4x4xi1>
  %of_a = stablehlo.and %mask, %a : tensor<4x4xi1>
  %of_b = stablehlo.and %b, %rest : tensor<4x4xi1>
  %result = stablehlo.or %of_a, %of_b : tensor<4x4xi1>
  return %result : tensor<4x4xi1>
}

// CHECK-LABEL: func.func @logical(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xi1>, %[[B:.+]]: tensor<4x4xi1>)
// CHECK-DAG:     %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK-DAG:     %[[C3:.+]] = stablehlo.constant dense<3> : tensor<i32>
// CHECK:         %[[SLICE:.+]] = stablehlo.slice %[[A]] [3:4, 0:1]
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[SLICE]], %[[C3]], %[[C0]]
// CHECK:         return %[[DUS]]

// -----

// Masks that are not written as the negation of one another, but hold on the
// first row and on the others.
func.func @logical_complementary(%a: tensor<4x4xi1>, %b: tensor<4x4xi1>) -> tensor<4x4xi1> {
  %true_row = stablehlo.constant dense<true> : tensor<1x4xi1>
  %true_rows = stablehlo.constant dense<true> : tensor<3x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %first = stablehlo.pad %true_row, %false, low = [0, 0], high = [3, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %others = stablehlo.pad %true_rows, %false, low = [1, 0], high = [0, 0], interior = [0, 0] : (tensor<3x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %of_a = stablehlo.and %first, %a : tensor<4x4xi1>
  %of_b = stablehlo.and %others, %b : tensor<4x4xi1>
  %result = stablehlo.or %of_a, %of_b : tensor<4x4xi1>
  return %result : tensor<4x4xi1>
}

// CHECK-LABEL: func.func @logical_complementary(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xi1>, %[[B:.+]]: tensor<4x4xi1>)
// CHECK:         %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK:         %[[SLICE:.+]] = stablehlo.slice %[[A]] [0:1, 0:4]
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[SLICE]], %[[C0]], %[[C0]]
// CHECK:         return %[[DUS]]

// -----

// Masks with a common row: its elements hold if either value does.
func.func @logical_overlapping(%a: tensor<4x4xi1>, %b: tensor<4x4xi1>) -> tensor<4x4xi1> {
  %true = stablehlo.constant dense<true> : tensor<2x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %first = stablehlo.pad %true, %false, low = [0, 0], high = [2, 0], interior = [0, 0] : (tensor<2x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %row = stablehlo.constant dense<true> : tensor<1x4xi1>
  %top = stablehlo.pad %row, %false, low = [0, 0], high = [3, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %rest = stablehlo.not %top : tensor<4x4xi1>
  %of_a = stablehlo.and %first, %a : tensor<4x4xi1>
  %of_b = stablehlo.and %rest, %b : tensor<4x4xi1>
  %result = stablehlo.or %of_a, %of_b : tensor<4x4xi1>
  return %result : tensor<4x4xi1>
}

// CHECK-LABEL: func.func @logical_overlapping(
// CHECK:         stablehlo.or
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// Masks that leave out the first row: its elements never hold.
func.func @logical_incomplete(%a: tensor<4x4xi1>, %b: tensor<4x4xi1>) -> tensor<4x4xi1> {
  %true = stablehlo.constant dense<true> : tensor<1x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %second = stablehlo.pad %true, %false, low = [1, 0], high = [2, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %rows = stablehlo.constant dense<true> : tensor<2x4xi1>
  %last = stablehlo.pad %rows, %false, low = [2, 0], high = [0, 0], interior = [0, 0] : (tensor<2x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %of_a = stablehlo.and %second, %a : tensor<4x4xi1>
  %of_b = stablehlo.and %last, %b : tensor<4x4xi1>
  %result = stablehlo.or %of_a, %of_b : tensor<4x4xi1>
  return %result : tensor<4x4xi1>
}

// CHECK-LABEL: func.func @logical_incomplete(
// CHECK:         stablehlo.or
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

// The same operations on integers are bitwise, which is not followed.
func.func @logical_integers(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
  %mask = stablehlo.constant dense<[-1, 0, 0, 0]> : tensor<4xi32>
  %rest = stablehlo.not %mask : tensor<4xi32>
  %of_a = stablehlo.and %mask, %a : tensor<4xi32>
  %of_b = stablehlo.and %rest, %b : tensor<4xi32>
  %result = stablehlo.or %of_a, %of_b : tensor<4xi32>
  return %result : tensor<4xi32>
}

// CHECK-LABEL: func.func @logical_integers(
// CHECK:         stablehlo.or
// CHECK-NOT:     stablehlo.dynamic_update_slice

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// The updates take the sharding of the select.
func.func @sharded(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %true = stablehlo.constant dense<true> : tensor<1x4xi1>
  %false = stablehlo.constant dense<false> : tensor<i1>
  %mask = stablehlo.pad %true, %false, low = [0, 0], high = [3, 0], interior = [0, 0] : (tensor<1x4xi1>, tensor<i1>) -> tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b {mhlo.sharding = "{devices=[2,2]<=[4]}", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>} : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @sharded(
// CHECK-SAME:      %[[A:.+]]: tensor<4x4xf32>, %[[B:.+]]: tensor<4x4xf32>)
// CHECK:         %[[C0:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK:         %[[SLICE:.+]] = stablehlo.slice %[[A]] [0:1, 0:4]
// CHECK:         %[[DUS:.+]] = stablehlo.dynamic_update_slice %[[B]], %[[SLICE]], %[[C0]], %[[C0]] {mhlo.sharding = "{devices=[2,2]<=[4]}", sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}, {"y"}]>]>}
// CHECK:         return %[[DUS]]

// -----

sdy.mesh @mesh = <["x"=2, "y"=2]>

// The predicate holds everywhere, but the operand does not have the sharding
// of the select, so it does not take its place.
func.func @resharded(%a: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %b: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %mask = stablehlo.constant dense<true> : tensor<4x4xi1>
  %result = stablehlo.select %mask, %a, %b {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : tensor<4x4xi1>, tensor<4x4xf32>
  return %result : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @resharded(
// CHECK:         stablehlo.select
