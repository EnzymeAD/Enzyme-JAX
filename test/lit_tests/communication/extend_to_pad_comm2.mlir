// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{extend_to_pad_comm2=1 extend_comm=0 extend_to_pad_comm=0 dus_to_pad_comm=0 dus_of_pad_comm=0 dus_of_concat_slices=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0})" %s | FileCheck %s

sdy.mesh @mesh = <["x"=4, "y"=2]>

// Only the left edge is written, from the first rows of the operand.
func.func @left_edge(
    %x: tensor<10x80xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<12x80xf64> {
  %0 = "enzymexla.extend"(%x) <{dimension = 0 : i64, lhs = 2 : i64, rhs = 0 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<10x80xf64>) -> tensor<12x80xf64>
  return %0 : tensor<12x80xf64>
}

// CHECK-LABEL: func.func @left_edge
// CHECK-SAME: (%[[X:.+]]: tensor<10x80xf64>
// CHECK: %[[ZERO:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK: %[[PADDED:.+]] = stablehlo.pad %[[X]], %{{.+}}, low = [2, 0], high = [0, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<10x80xf64>, tensor<f64>) -> tensor<12x80xf64>
// CHECK-NEXT: %[[EDGE:.+]] = stablehlo.slice %[[X]] [0:2, 0:80] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<10x80xf64>) -> tensor<2x80xf64>
// CHECK-NEXT: %[[RES:.+]] = stablehlo.dynamic_update_slice %[[PADDED]], %[[EDGE]], %[[ZERO]], %[[ZERO]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>}
// CHECK-NEXT: return %[[RES]]

// Only the right edge is written, from the last rows of the operand.
func.func @right_edge(
    %x: tensor<10x80xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<12x80xf64> {
  %0 = "enzymexla.extend"(%x) <{dimension = 0 : i64, lhs = 0 : i64, rhs = 2 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<10x80xf64>) -> tensor<12x80xf64>
  return %0 : tensor<12x80xf64>
}

// CHECK-LABEL: func.func @right_edge
// CHECK-SAME: (%[[X:.+]]: tensor<10x80xf64>
// CHECK-DAG: %[[END:.+]] = stablehlo.constant dense<10> : tensor<i32>
// CHECK-DAG: %[[ZERO:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK: %[[PADDED:.+]] = stablehlo.pad %[[X]], %{{.+}}, low = [0, 0], high = [2, 0], interior = [0, 0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<10x80xf64>, tensor<f64>) -> tensor<12x80xf64>
// CHECK-NEXT: %[[EDGE:.+]] = stablehlo.slice %[[X]] [8:10, 0:80] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<10x80xf64>) -> tensor<2x80xf64>
// CHECK-NEXT: %[[RES:.+]] = stablehlo.dynamic_update_slice %[[PADDED]], %[[EDGE]], %[[END]], %[[ZERO]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>}
// CHECK-NEXT: return %[[RES]]

// The last row of the operand is on its third shard (of 3 rows) and the row it
// is copied to on the fourth shard of the result: the right edge is read from
// the padded value, where that row is on the fourth shard too.
func.func @right_edge_read_from_padded(
    %x: tensor<9xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<11xf64> {
  %0 = "enzymexla.extend"(%x) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<9xf64>) -> tensor<11xf64>
  return %0 : tensor<11xf64>
}

// CHECK-LABEL: func.func @right_edge_read_from_padded
// CHECK-SAME: (%[[X:.+]]: tensor<9xf64>
// CHECK-DAG: %[[END:.+]] = stablehlo.constant dense<10> : tensor<i32>
// CHECK-DAG: %[[ZERO:.+]] = stablehlo.constant dense<0> : tensor<i32>
// CHECK: %[[PADDED:.+]] = stablehlo.pad %[[X]], %{{.+}}, low = [1], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<9xf64>, tensor<f64>) -> tensor<11xf64>
// CHECK-NEXT: %[[LEFT:.+]] = stablehlo.slice %[[X]] [0:1] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<9xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[FILLED:.+]] = stablehlo.dynamic_update_slice %[[PADDED]], %[[LEFT]], %[[ZERO]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
// CHECK-NEXT: %[[RIGHT:.+]] = stablehlo.slice %[[PADDED]] [9:10] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<11xf64>) -> tensor<1xf64>
// CHECK-NEXT: %[[RES:.+]] = stablehlo.dynamic_update_slice %[[FILLED]], %[[RIGHT]], %[[END]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>}
// CHECK-NEXT: return %[[RES]]

// An extend along a dimension that is not sharded is left alone.
func.func @negative_unsharded_dimension(
    %x: tensor<10x80xf64> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>}) -> tensor<12x80xf64> {
  %0 = "enzymexla.extend"(%x) <{dimension = 0 : i64, lhs = 1 : i64, rhs = 1 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}, {"x"}]>]>} : (tensor<10x80xf64>) -> tensor<12x80xf64>
  return %0 : tensor<12x80xf64>
}

// CHECK-LABEL: func.func @negative_unsharded_dimension
// CHECK-NEXT: %[[RES:.+]] = "enzymexla.extend"
// CHECK-NEXT: return %[[RES]]

// An edge wider than the operand has no slice to be written from.
func.func @negative_left_edge_wider_than_operand(
    %x: tensor<2x80xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<5x80xf64> {
  %0 = "enzymexla.extend"(%x) <{dimension = 0 : i64, lhs = 3 : i64, rhs = 0 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<2x80xf64>) -> tensor<5x80xf64>
  return %0 : tensor<5x80xf64>
}

// CHECK-LABEL: func.func @negative_left_edge_wider_than_operand
// CHECK-NEXT: %[[RES:.+]] = "enzymexla.extend"
// CHECK-NEXT: return %[[RES]]

func.func @negative_right_edge_wider_than_operand(
    %x: tensor<2x80xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>}) -> tensor<5x80xf64> {
  %0 = "enzymexla.extend"(%x) <{dimension = 0 : i64, lhs = 0 : i64, rhs = 3 : i64}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<2x80xf64>) -> tensor<5x80xf64>
  return %0 : tensor<5x80xf64>
}

// CHECK-LABEL: func.func @negative_right_edge_wider_than_operand
// CHECK-NEXT: %[[RES:.+]] = "enzymexla.extend"
// CHECK-NEXT: return %[[RES]]
