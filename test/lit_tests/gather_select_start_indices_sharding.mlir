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
