// RUN: enzymexlamlir-opt --sdy-propagation-pipeline --convert-main-to-distributed-function="dump-value-axes=true" -o /dev/null %s 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --sdy-propagation-pipeline --convert-main-to-distributed-function="dump-value-axes=true" -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=SEPARATE
// RUN: enzymexlamlir-opt --sdy-propagation-pipeline --shardy-to-distributed-pipeline %s | FileCheck %s --check-prefix=LOWER

// A callee that returns a reshard point's result. The reshard point breaks both
// dimensions, so the call results carry its output axes rather than the callee
// argument's; both call sites share those output axes, and they unify with what
// consumes the results.
//
// The operands %arg0/%arg1 share the callee argument's axes, and the results
// and everything consuming them share the reshard point's, which must differ.
// CHECK: ===== Logical Axes per Value =====
// CHECK-NEXT: %arg0 : {{\[}}[[IN0:a[0-9]+]]{{\]}} {{\[}}[[IN1:a[0-9]+]]{{\]}}
// CHECK-NEXT: %arg1 : {{\[}}[[IN0]]{{\]}} {{\[}}[[IN1]]{{\]}}
// CHECK-NEXT: %arg2 : {{\[}}[[OUT0:a[0-9]+]]{{\]}} {{\[}}[[OUT1:a[0-9]+]]{{\]}}
// CHECK-NEXT: %0 : {{\[}}[[OUT0]]{{\]}} {{\[}}[[OUT1]]{{\]}}
// CHECK-NEXT: %1 : {{\[}}[[OUT0]]{{\]}} {{\[}}[[OUT1]]{{\]}}
// CHECK-NEXT: %2 : {{\[}}[[OUT0]]{{\]}} {{\[}}[[OUT1]]{{\]}}
// CHECK-NEXT: %3 : {{\[}}[[OUT0]]{{\]}} {{\[}}[[OUT1]]{{\]}}
//
// FileCheck cannot assert that two captures differ, so the SEPARATE run instead
// captures the operand axes and requires that they appear in none of the later
// values.
// SEPARATE: %arg1 : {{\[}}[[IN0:a[0-9]+]]{{\]}} {{\[}}[[IN1:a[0-9]+]]{{\]}}
// SEPARATE-NOT: {{\[}}[[IN0]]{{\]}}
// SEPARATE-NOT: {{\[}}[[IN1]]{{\]}}
// SEPARATE: ===== End Logical Axes per Value =====
//
// Lowered, the callee delivers its result in the reshard point's output axes,
// so the reshard point becomes one collective before its return, shared by
// both call sites.
// LOWER: sym_name = "main"
// LOWER-NOT: distributed.Collective
// LOWER: sym_name = "re"
// LOWER: ^bb0(%[[H:.*]]: tensor<8x8xf32>):
// LOWER: %[[LOCAL:.*]] = distributed.CastGlobalToLocal %[[H]]
// LOWER: %[[C:.*]] = distributed.Collective %[[LOCAL]] {{.*}} reduces ()
// LOWER: %[[AWAIT:.*]] = distributed.Await %[[C]]
// LOWER: %[[RES:.*]] = distributed.CastLocalToGlobal %[[AWAIT]]
// LOWER: distributed.DistributedYield (%[[RES]] : tensor<8x8xf32>)
module @reshard_point_result {
  sdy.mesh @mesh = <["x"=2]>

  func.func private @re(
      %h: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
      -> tensor<8x8xf32> {
    %r = stablehlo.custom_call @enzymexla_reshard_point(%h) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([k, l]) {i=8, j=8, k=8, l=8}, custom>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
    return %r : tensor<8x8xf32>
  }

  func.func @main(
      %x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %y: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %w: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>})
      -> tensor<8x8xf32> {
    %a = func.call @re(%x) : (tensor<8x8xf32>) -> tensor<8x8xf32>
    %b = func.call @re(%y) : (tensor<8x8xf32>) -> tensor<8x8xf32>
    %s = stablehlo.add %a, %w : tensor<8x8xf32>
    %t = stablehlo.add %b, %s : tensor<8x8xf32>
    return %t : tensor<8x8xf32>
  }
}
