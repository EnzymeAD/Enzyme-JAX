// RUN: enzymexlamlir-opt --sdy-basic-propagate %s | FileCheck %s

sdy.mesh @mesh = <["x"=2, "y"=2]>

// CHECK-LABEL: func.func @main(
// CHECK-SAME: %arg1: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x", ?}, {"y", ?}]>})
// CHECK: "enzymexla.multi_rotate"(%arg0) {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", ?}, {"y", ?}]>, <@mesh, [{"x", ?}, {"y", ?}]>, <@mesh, [{"x", ?}, {"y", ?}]>]>}
// CHECK: "enzymexla.multi_rotate"(%arg1) {{.*}} {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x", ?}, {"y", ?}]>, <@mesh, [{"x", ?}, {"y", ?}]>, <@mesh, [{"x", ?}, {"y", ?}]>]>}
func.func @main(%arg0: tensor<8x16xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>}, %arg1: tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>) {
  // The sharding of the operand reaches every result.
  %0:3 = "enzymexla.multi_rotate"(%arg0) <{dimension = 1 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> : (tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>)
  // The sharding of one result reaches the operand and the other results.
  %1:3 = "enzymexla.multi_rotate"(%arg1) <{dimension = 1 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> : (tensor<8x16xf32>) -> (tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>)
  %2 = sdy.sharding_constraint %1#1 <@mesh, [{"x"}, {"y"}]> : tensor<8x16xf32>
  return %0#0, %0#1, %0#2, %1#0, %2, %1#2 : tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>, tensor<8x16xf32>
}
