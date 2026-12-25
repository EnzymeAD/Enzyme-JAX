// RUN: enzymexlamlir-opt %s --enzyme-hlo-generate-td="patterns=gather_select_start_indices" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s

// The selects replacing a gather with conditional start indices carry the
// gather's sdy.sharding over to the result.
sdy.mesh @mesh = <["y"=2, "x"=2]>

func.func @upwind_keeps_sharding(
    %f: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
    %p: tensor<4x4x1xi1> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}, {}]>}) -> tensor<4x4xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<4x4x1xi64>
  %i = stablehlo.iota dim = 0 : tensor<4x4x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<4x4x1xi64>
  %jp1 = stablehlo.add %j, %c1 : tensor<4x4x1xi64>
  %sj = stablehlo.select %p, %j, %jp1 : tensor<4x4x1xi1>, tensor<4x4x1xi64>
  %idx = stablehlo.concatenate %i, %sj, dim = 2 : (tensor<4x4x1xi64>, tensor<4x4x1xi64>) -> tensor<4x4x2xi64>
  %g = "stablehlo.gather"(%f, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<4x6xf32>, tensor<4x4x2xi64>) -> tensor<4x4xf32>
  return %g : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @upwind_keeps_sharding
// CHECK-NOT: stablehlo.gather
// CHECK: %[[S0:.+]] = stablehlo.slice %{{.+}} [0:4, 0:4] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>}
// CHECK: %[[S1:.+]] = stablehlo.slice %{{.+}} [0:4, 1:5] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>}
// CHECK: %[[PR:.+]] = stablehlo.reshape %{{.+}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<4x4x1xi1>) -> tensor<4x4xi1>
// CHECK: %[[SEL:.+]] = stablehlo.select %[[PR]], %[[S0]], %[[S1]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : tensor<4x4xi1>, tensor<4x4xf32>
// CHECK-NEXT: return %[[SEL]]

// A leaf folding directly to an existing operand with a different sharding
// leaves that operand's sharding untouched; the select carries the gather's.
func.func @leaf_folds_to_operand_other_sharding(
    %f: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>},
    %p: tensor<4x4x1xi1>) -> tensor<4x4xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<4x4x1xi64>
  %i = stablehlo.iota dim = 0 : tensor<4x4x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<4x4x1xi64>
  %jp1 = stablehlo.add %j, %c1 : tensor<4x4x1xi64>
  %sj = stablehlo.select %p, %j, %jp1 : tensor<4x4x1xi1>, tensor<4x4x1xi64>
  %idx = stablehlo.concatenate %i, %sj, dim = 2 : (tensor<4x4x1xi64>, tensor<4x4x1xi64>) -> tensor<4x4x2xi64>
  %g = "stablehlo.gather"(%f, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<4x4xf32>, tensor<4x4x2xi64>) -> tensor<4x4xf32>
  return %g : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @leaf_folds_to_operand_other_sharding(
// CHECK-SAME: %[[F:.+]]: tensor<4x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>}
// CHECK-NOT: stablehlo.gather
// CHECK: %[[C:.+]] = stablehlo.concatenate {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>}
// CHECK: %[[SEL:.+]] = stablehlo.select %{{.+}}, %[[F]], %[[C]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : tensor<4x4xi1>, tensor<4x4xf32>
// CHECK-NEXT: return %[[SEL]]

// A 0-D scalar predicate is not given the gather's ranked sharding.
func.func @scalar_pred_keeps_sharding(
    %f: tensor<4x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
    %p: tensor<i1>) -> tensor<4x4xf32> {
  %c1 = stablehlo.constant dense<1> : tensor<4x4x1xi64>
  %i = stablehlo.iota dim = 0 : tensor<4x4x1xi64>
  %j = stablehlo.iota dim = 1 : tensor<4x4x1xi64>
  %jp1 = stablehlo.add %j, %c1 : tensor<4x4x1xi64>
  %sj = stablehlo.select %p, %j, %jp1 : tensor<i1>, tensor<4x4x1xi64>
  %idx = stablehlo.concatenate %i, %sj, dim = 2 : (tensor<4x4x1xi64>, tensor<4x4x1xi64>) -> tensor<4x4x2xi64>
  %g = "stablehlo.gather"(%f, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0, 1],
      index_vector_dim = 2,
      start_index_map = [0, 1]
    >,
    slice_sizes = array<i64: 1, 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : (tensor<4x6xf32>, tensor<4x4x2xi64>) -> tensor<4x4xf32>
  return %g : tensor<4x4xf32>
}

// CHECK-LABEL: func.func @scalar_pred_keeps_sharding(
// CHECK-SAME: %{{.+}}: tensor<4x6xf32> {{.*}}, %[[P:.+]]: tensor<i1>)
// CHECK-NOT: stablehlo.gather
// CHECK: %[[SEL:.+]] = stablehlo.select %[[P]], %{{.+}}, %{{.+}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"y"}, {"x"}]>]>} : tensor<i1>, tensor<4x4xf32>
// CHECK-NEXT: return %[[SEL]]

// An existing predicate op already matching the gather shape keeps its own
// sharding rather than being overwritten by the gather's sharding.
func.func @aligned_pred_preserves_own_sharding(
    %f: tensor<5xf32>, %u: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xi1>) {
  %zero = stablehlo.constant dense<0.0> : tensor<4xf32>
  %p = stablehlo.compare LT, %u, %zero, FLOAT {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>} : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
  %i = stablehlo.iota dim = 0 : tensor<4xi64>
  %d = stablehlo.convert %p : (tensor<4xi1>) -> tensor<4xi64>
  %idx = stablehlo.add %i, %d : tensor<4xi64>
  %g = "stablehlo.gather"(%f, %idx) <{
    dimension_numbers = #stablehlo.gather<
      collapsed_slice_dims = [0],
      index_vector_dim = 1,
      start_index_map = [0]
    >,
    slice_sizes = array<i64: 1>
  }> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<5xf32>, tensor<4xi64>) -> tensor<4xf32>
  return %g, %p : tensor<4xf32>, tensor<4xi1>
}

// CHECK-LABEL: func.func @aligned_pred_preserves_own_sharding(
// CHECK-NOT: stablehlo.gather
// CHECK: %[[P:.+]] = stablehlo.compare LT, {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{}]>]>}
// CHECK: %[[SEL:.+]] = stablehlo.select %[[P]], %{{.+}}, %{{.+}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<4xi1>, tensor<4xf32>
// CHECK-NEXT: return %[[SEL]], %[[P]]
