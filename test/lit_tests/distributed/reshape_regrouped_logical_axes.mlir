// RUN: enzymexlamlir-opt --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline %s 2>/dev/null | FileCheck %s

// The check that guards the reshape's own sharding rule: in 10x6 -> 4x15 the
// result's dimension 0 starts with the operand's leading 2, so the reshape's
// result dimension 0 shares the operand dimension 0's first slot.
// CHECK-LABEL: module @reshape_regrouped_shares_leading_slot
// CHECK: stablehlo.reshape {{.*}}argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = {{\[}}{{\[}}[[LEADING:[0-9]+]], {{[0-9]+}}],{{.*}}output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = {{\[}}{{\[}}[[LEADING]], {{[0-9]+}}],
module @reshape_regrouped_shares_leading_slot {
  sdy.mesh @mesh = <["x"=2]>
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main(%a: tensor<10x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) -> (tensor<4x15xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>}) {
    %e = stablehlo.exponential %a : tensor<10x6xf32>
    %r = stablehlo.reshape %e : (tensor<10x6xf32>) -> tensor<4x15xf32>
    %n = stablehlo.negate %r : tensor<4x15xf32>
    return %n : tensor<4x15xf32>
  }
}
