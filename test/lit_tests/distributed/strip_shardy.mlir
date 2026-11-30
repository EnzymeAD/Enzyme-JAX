// RUN: enzymexlamlir-opt --distributed-strip-shardy --split-input-file --verify-diagnostics %s | FileCheck %s

// Meshes and sharding annotations on arguments, results and ops are erased;
// identity annotation ops give way to their operand.
// CHECK-NOT: sdy.mesh
// CHECK-LABEL: func.func @strip_annotations
// CHECK-SAME: (%[[X:.*]]: tensor<8x8xf32>) -> tensor<8x8xf32>
// CHECK-NEXT: %[[SUM:.*]] = stablehlo.add %[[X]], %[[X]] : tensor<8x8xf32>
// CHECK-NEXT: return %[[SUM]]
// CHECK-NOT: sdy.
module {
  sdy.mesh @mesh = <["a"=2, "b"=2]>
  func.func @strip_annotations(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> (tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) {
    %constrained = sdy.sharding_constraint %x <@mesh, [{}, {"a"}]> : tensor<8x8xf32>
    %resharded = sdy.reshard %x <@mesh, [{"b"}, {"a"}]> : tensor<8x8xf32>
    sdy.sharding_group %x group_id = 0 : tensor<8x8xf32>
    %sum = stablehlo.add %constrained, %resharded {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : tensor<8x8xf32>
    return %sum : tensor<8x8xf32>
  }
}

// -----

// Operator sharding rules stay, whether custom or one Shardy's registry would
// also give.
// CHECK-LABEL: func.func @keep_sharding_rules
// CHECK: stablehlo.custom_call @foo
// CHECK-SAME: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=8, j=8}, custom>
// CHECK: stablehlo.add
// CHECK-SAME: sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, j])->([i, j]) {i=8, j=8}>
func.func @keep_sharding_rules(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %custom = stablehlo.custom_call @foo(%x) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=8, j=8}, custom>} : (tensor<8x8xf32>) -> tensor<8x8xf32>
  %sum = stablehlo.add %custom, %x {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j], [i, j])->([i, j]) {i=8, j=8}>} : tensor<8x8xf32>
  return %sum : tensor<8x8xf32>
}

// -----

// Shardy's constant becomes a StableHLO constant with the same value.
// CHECK-LABEL: func.func @constant_to_stablehlo
// CHECK-NEXT: %[[C:.*]] = stablehlo.constant dense<1.000000e+00> : tensor<4xf32>
// CHECK-NEXT: return %[[C]]
func.func @constant_to_stablehlo() -> tensor<4xf32> {
  %c = sdy.constant dense<1.0> : tensor<4xf32>
  return %c : tensor<4xf32>
}

// -----

// A propagation barrier gives way to its operand like the other annotations.
// CHECK-LABEL: func.func @strip_propagation_barrier
// CHECK-SAME: (%[[X:.*]]: tensor<8xf32>)
// CHECK-NEXT: %[[NEG:.*]] = stablehlo.negate %[[X]]
// CHECK-NEXT: return %[[NEG]]
func.func @strip_propagation_barrier(%x: tensor<8xf32>) -> tensor<8xf32> {
  %barrier = sdy.propagation_barrier %x allowed_direction=NONE : tensor<8xf32>
  %neg = stablehlo.negate %barrier : tensor<8xf32>
  return %neg : tensor<8xf32>
}

// -----

// A manual computation has no meaning without Shardy, so it is rejected.
sdy.mesh @mesh = <["a"=2]>
func.func @negative_manual_computation(%x: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @+1 {{'sdy.manual_computation' op is not supported by the distributed pipeline, which accepts only Shardy meshes, sharding annotations and constants}}
  %0 = sdy.manual_computation(%x) in_shardings=[<@mesh, [{"a"}]>] out_shardings=[<@mesh, [{"a"}]>] manual_axes={"a"} (%local: tensor<4xf32>) {
    sdy.return %local : tensor<4xf32>
  } : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}

// -----

// Shardings on a call to a function defined in the module are stripped like
// the callee's own; other per-value attributes stay, and an array left with
// only empty dictionaries goes.
// CHECK-LABEL: func.func @strip_call_to_defined_function
// CHECK: call @defined(%{{.*}}) <arg_attrs = [{foo.keep}]> :
sdy.mesh @mesh = <["a"=2]>
func.func private @defined(%h: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) -> tensor<8xf32> {
  return %h : tensor<8xf32>
}
func.func @strip_call_to_defined_function(%x: tensor<8xf32>) -> tensor<8xf32> {
  %y = "func.call"(%x) <{callee = @defined, arg_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>, foo.keep}], res_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{}]>}]}> : (tensor<8xf32>) -> tensor<8xf32>
  return %y : tensor<8xf32>
}

// -----

// Shardings on a call to an external declaration are a contract the pipeline
// cannot keep, so they are rejected rather than dropped.
sdy.mesh @mesh = <["a"=2]>
func.func private @external(%h: tensor<8xf32>) -> tensor<8xf32>
func.func @negative_sharded_call_to_external(%x: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @+1 {{'func.call' op calls an external function with Shardy shardings on its arguments or results; freezing the sharding contract of a function the distributed pipeline cannot reshard is not supported}}
  %y = "func.call"(%x) <{callee = @external, arg_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}]}> : (tensor<8xf32>) -> tensor<8xf32>
  return %y : tensor<8xf32>
}

// -----

// The same holds when the shardings are on the external declaration.
sdy.mesh @mesh = <["a"=2]>
func.func private @external(%h: tensor<8xf32>) -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>})
func.func @negative_call_to_sharded_external(%x: tensor<8xf32>) -> tensor<8xf32> {
  // expected-error @+1 {{calls an external function with Shardy shardings}}
  %y = func.call @external(%x) : (tensor<8xf32>) -> tensor<8xf32>
  return %y : tensor<8xf32>
}
