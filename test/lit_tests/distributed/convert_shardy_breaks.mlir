// RUN: enzymexlamlir-opt --distributed-convert-shardy-breaks --split-input-file --verify-diagnostics %s | FileCheck %s

// Each case checks which dimensions the reshard point's rule breaks: a
// dimension with the same factor on both sides passes through, one with a
// fresh result factor is broken.

// A reshard changing dimension 1 of an op result breaks only dimension 1.
// CHECK-LABEL: func.func @break_changed_dim
// CHECK: %[[E:.*]] = stablehlo.exponential
// CHECK-NEXT: %[[R:.*]] = stablehlo.custom_call @enzymexla_reshard_point(%[[E]])
// CHECK-SAME: #sdy.op_sharding_rule<([i, j])->([i, k])
// CHECK-NEXT: return %[[R]]
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=2]>
func.func @break_changed_dim(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %e = stablehlo.exponential %x {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}, {"b"}]>]>} : tensor<8x8xf32>
  %r = sdy.reshard %e <@mesh, [{"a"}, {"c"}]> : tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}

// -----

// A reshard of an argument compares against the argument's sdy.sharding, and
// breaks only dimension 0.
// CHECK-LABEL: func.func @break_changed_argument_dim
// CHECK-SAME: (%[[X:[^:]*]]:
// CHECK-NEXT: stablehlo.custom_call @enzymexla_reshard_point(%[[X]])
// CHECK-SAME: #sdy.op_sharding_rule<([i, j])->([k, j])
sdy.mesh @mesh = <["a"=2, "b"=2, "c"=2]>
func.func @break_changed_argument_dim(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> tensor<8x8xf32> {
  %r = sdy.reshard %x <@mesh, [{"a", "c"}, {"b"}]> : tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}

// -----

// A reshard to the sharding its operand already has breaks nothing.
// CHECK-LABEL: func.func @break_nothing_identical
// CHECK: #sdy.op_sharding_rule<([i, j])->([i, j])
sdy.mesh @mesh = <["a"=2, "b"=2]>
func.func @break_nothing_identical(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> tensor<8x8xf32> {
  %r = sdy.reshard %x <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}

// -----

// Priorities and replicated axes don't count, so this reshard breaks nothing.
// CHECK-LABEL: func.func @break_nothing_priority_and_replicated
// CHECK: #sdy.op_sharding_rule<([i, j])->([i, j])
sdy.mesh @mesh = <["a"=2, "b"=2]>
func.func @break_nothing_priority_and_replicated(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}p0, {}], replicated={"b"}>}) -> tensor<8x8xf32> {
  %r = sdy.reshard %x <@mesh, [{"a"}p1, {}]> : tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}

// -----

// Taking a sub-axis of the same axis changes the dimension's sharding.
// CHECK-LABEL: func.func @break_changed_sub_axis
// CHECK: #sdy.op_sharding_rule<([i, j])->([k, j])
sdy.mesh @mesh = <["a"=4]>
func.func @break_changed_sub_axis(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x8xf32> {
  %r = sdy.reshard %x <@mesh, [{"a":(1)2}, {}]> : tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}

// -----

// Swapping the order of a dimension's axes changes its sharding.
// CHECK-LABEL: func.func @break_changed_axis_order
// CHECK: #sdy.op_sharding_rule<([i, j])->([i, k])
sdy.mesh @mesh = <["a"=2, "b"=2]>
func.func @break_changed_axis_order(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"a", "b"}]>}) -> tensor<8x8xf32> {
  %r = sdy.reshard %x <@mesh, [{}, {"b", "a"}]> : tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}

// -----

// A reshard of another reshard compares against the inner reshard's target.
// CHECK-LABEL: func.func @break_changed_dim_chained
// CHECK: %[[INNER:.*]] = stablehlo.custom_call @enzymexla_reshard_point
// CHECK-SAME: #sdy.op_sharding_rule<([i, j])->([i, k])
// CHECK-NEXT: stablehlo.custom_call @enzymexla_reshard_point(%[[INNER]])
// CHECK-SAME: #sdy.op_sharding_rule<([i, j])->([k, j])
sdy.mesh @mesh = <["a"=2, "b"=2]>
func.func @break_changed_dim_chained(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x8xf32> {
  %inner = sdy.reshard %x <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  %outer = sdy.reshard %inner <@mesh, [{}, {"b"}]> : tensor<8x8xf32>
  return %outer : tensor<8x8xf32>
}

// -----

// A reshard of a barrier's result compares against the sharding behind the
// barrier, so it breaks only dimension 1.
// CHECK-LABEL: func.func @break_changed_dim_through_barrier
// CHECK: %[[B:.*]] = stablehlo.custom_call @enzymexla_reshard_point
// CHECK-SAME: #sdy.op_sharding_rule<([i, j])->([k, l])
// CHECK-NEXT: stablehlo.custom_call @enzymexla_reshard_point(%[[B]])
// CHECK-SAME: #sdy.op_sharding_rule<([i, j])->([i, k])
sdy.mesh @mesh = <["a"=2, "b"=2]>
func.func @break_changed_dim_through_barrier(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x8xf32> {
  %b = sdy.propagation_barrier %x allowed_direction=FORWARD : tensor<8x8xf32>
  %r = sdy.reshard %b <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}

// -----

// An operand without a sharding breaks every dimension.
// CHECK-LABEL: func.func @break_every_dim_no_source
// CHECK: #sdy.op_sharding_rule<([i, j])->([k, l])
sdy.mesh @mesh = <["a"=2, "b"=2]>
func.func @break_every_dim_no_source(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %r = sdy.reshard %x <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}

// -----

// Shardings on different meshes break every dimension, even when they name
// the same axes.
// CHECK-LABEL: func.func @break_every_dim_other_mesh
// CHECK: #sdy.op_sharding_rule<([i, j])->([k, l])
sdy.mesh @mesh = <["a"=2, "b"=2]>
sdy.mesh @other = <["a"=2, "b"=2]>
func.func @break_every_dim_other_mesh(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> tensor<8x8xf32> {
  %r = sdy.reshard %x <@other, [{"a"}, {"b"}]> : tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}

// -----

// An open dimension in the target breaks every dimension.
// CHECK-LABEL: func.func @break_every_dim_open_target
// CHECK: #sdy.op_sharding_rule<([i, j])->([k, l])
sdy.mesh @mesh = <["a"=2, "b"=2]>
func.func @break_every_dim_open_target(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> tensor<8x8xf32> {
  %r = sdy.reshard %x <@mesh, [{"a"}, {"b", ?}]> : tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}

// -----

// An open dimension in the source breaks every dimension.
// CHECK-LABEL: func.func @break_every_dim_open_source
// CHECK: #sdy.op_sharding_rule<([i, j])->([k, l])
sdy.mesh @mesh = <["a"=2, "b"=2]>
func.func @break_every_dim_open_source(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a", ?}, {"b"}]>}) -> tensor<8x8xf32> {
  %r = sdy.reshard %x <@mesh, [{"a"}, {"b"}]> : tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}

// -----

// A propagation barrier breaks every dimension, whatever its direction.
// CHECK-LABEL: func.func @barrier_breaks_every_dim
// CHECK-SAME: (%[[X:[^:]*]]:
// CHECK-NEXT: %[[B:.*]] = stablehlo.custom_call @enzymexla_reshard_point(%[[X]])
// CHECK-SAME: #sdy.op_sharding_rule<([i, j])->([k, l])
// CHECK-NEXT: return %[[B]]
sdy.mesh @mesh = <["a"=2, "b"=2]>
func.func @barrier_breaks_every_dim(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {"b"}]>}) -> tensor<8x8xf32> {
  %b = sdy.propagation_barrier %x allowed_direction=BACKWARD : tensor<8x8xf32>
  return %b : tensor<8x8xf32>
}

// -----

// A reshard point needs a static shape, so a dynamically shaped reshard is
// rejected.
sdy.mesh @mesh = <["a"=2]>
func.func @negative_dynamic_shape(%x: tensor<?xf32>) -> tensor<?xf32> {
  // expected-error @+1 {{'sdy.reshard' op cannot become a reshard point, which needs a statically shaped tensor}}
  %r = sdy.reshard %x <@mesh, [{"a"}]> : tensor<?xf32>
  return %r : tensor<?xf32>
}

// -----

// A barrier on a dynamically shaped tensor is rejected too.
sdy.mesh @mesh = <["a"=2]>
func.func @negative_dynamic_shape_barrier(%x: tensor<?xf32>) -> tensor<?xf32> {
  // expected-error @+1 {{'sdy.propagation_barrier' op cannot become a reshard point, which needs a statically shaped tensor}}
  %b = sdy.propagation_barrier %x allowed_direction=FORWARD : tensor<?xf32>
  return %b : tensor<?xf32>
}

// -----

// Unreduced axes don't count, so a reshard that only changes them breaks
// nothing.
// CHECK-LABEL: func.func @break_nothing_unreduced
// CHECK: #sdy.op_sharding_rule<([i, j])->([i, j])
sdy.mesh @mesh = <["a"=2, "b"=2]>
func.func @break_nothing_unreduced(%x: tensor<8x8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}], unreduced={"b"}>}) -> tensor<8x8xf32> {
  %r = sdy.reshard %x <@mesh, [{"a"}, {}]> : tensor<8x8xf32>
  return %r : tensor<8x8xf32>
}
