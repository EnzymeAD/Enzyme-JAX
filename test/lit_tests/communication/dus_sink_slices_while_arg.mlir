// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(optimize-communication{dus_sink_slices_comm=1 dus_to_pad_comm=0 rotate_to_pad_comm=0 concat_to_pad_comm=0 extend_to_pad_comm=0 wrap_to_pad_comm=0 updatewithoutcorners_to_select=0 reorder_associative=0 dus_of_concat_slices=0})" --split-input-file %s | FileCheck %s

// The loop-carried block argument of a stablehlo.while carries no sdy.sharding
// attribute of its own: its sharding is that of the while's matching init
// operand. A DUS in the loop body whose update reads the argument shifted is
// still sunk, and the rotation that replaces the shifted read is annotated
// with the resolved sharding.
sdy.mesh @mesh = <["x"=2]>
func.func @dus_of_shifted_while_block_arg(%a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %c0 = stablehlo.constant dense<0> : tensor<i32>
  %c1 = stablehlo.constant dense<1> : tensor<i32>
  %res:2 = stablehlo.while(%i = %c0, %it = %a) : tensor<i32>, tensor<16xf32>
    cond {
      %cond = stablehlo.compare LT, %i, %c1 : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %ni = stablehlo.add %i, %c1 : tensor<i32>
      %s = stablehlo.slice %it [1:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
      %u = stablehlo.negate %s {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<15xf32>
      %d = stablehlo.dynamic_update_slice %it, %u, %c0 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>, tensor<15xf32>, tensor<i32>) -> tensor<16xf32>
      stablehlo.return %ni, %d : tensor<i32>, tensor<16xf32>
    }
  return %res#1 : tensor<16xf32>
}

// CHECK-LABEL: func.func @dus_of_shifted_while_block_arg
// CHECK: stablehlo.while(%{{.+}} = %{{.+}}, %[[IT:.+]] = %arg0)
// CHECK: do {
// CHECK: %[[ROT:.+]] = "enzymexla.rotate"(%[[IT]]) <{amount = 1 : i32, dimension = 0 : i32}> {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<16xf32>
// CHECK: %[[NEG:.+]] = stablehlo.negate %[[ROT]] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xf32>
// CHECK: %[[W:.+]] = stablehlo.slice %[[NEG]] [0:15]
// CHECK: stablehlo.dynamic_update_slice %[[IT]], %[[W]]

// -----

// The select that replaces a sharded pad, and the mask it selects under, take
// the pad's sharding when the widened update carries none: the negate here is
// not annotated.
sdy.mesh @mesh = <["x"=2]>
func.func @pad_of_unannotated_update(%a: tensor<16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) -> tensor<16xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %s = stablehlo.slice %a [1:16] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<16xf32>) -> tensor<15xf32>
  %u = stablehlo.negate %s : tensor<15xf32>
  %p = stablehlo.pad %u, %zero, low = [0], high = [1], interior = [0] {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : (tensor<15xf32>, tensor<f32>) -> tensor<16xf32>
  return %p : tensor<16xf32>
}

// CHECK-LABEL: func.func @pad_of_unannotated_update
// CHECK: %[[ROT:.+]] = "enzymexla.rotate"(%arg0) <{amount = 1 : i32, dimension = 0 : i32}>
// CHECK: %[[NEG:.+]] = stablehlo.negate %[[ROT]] : tensor<16xf32>
// CHECK: %[[MASK:.+]] = stablehlo.and %{{.+}}, %{{.+}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi1>
// CHECK: %[[SEL:.+]] = stablehlo.select %[[MASK]], %[[NEG]], %{{.+}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>} : tensor<16xi1>, tensor<16xf32>
// CHECK-NEXT: return %[[SEL]]
