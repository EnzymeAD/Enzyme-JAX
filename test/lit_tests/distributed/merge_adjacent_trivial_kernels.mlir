// RUN: enzymexlamlir-opt %s --merge-adjacent-trivial-kernels -split-input-file | FileCheck %s

// Two adjacent trivial kernels (operand/result types already equal their
// body's block-arg/yield types, so no real sharding survives) with no SSA
// relationship between them merge into one kernel that returns both of
// their original results.
// CHECK-LABEL: func.func @independent_no_dependency
// CHECK: %[[IN0:.*]] = tensor.empty
// CHECK: %[[IN1:.*]] = tensor.empty
// CHECK: %[[R:.*]]:2 = distributed.DistributedKernel (%[[IN0]] : tensor<4xf32>, %[[IN1]] : tensor<4xf32>) {{.*}}
// CHECK-NEXT: -> (tensor<4xf32>, tensor<4xf32>) {{.*}}
// CHECK-NEXT: axes () {
// CHECK-NEXT: ^bb0(%[[A0:.*]]: tensor<4xf32>, %[[A1:.*]]: tensor<4xf32>):
// CHECK-NEXT: %[[C:.*]] = stablehlo.add %[[A0]], %[[A0]]
// CHECK-NEXT: %[[D:.*]] = stablehlo.multiply %[[A1]], %[[A1]]
// CHECK-NEXT: distributed.DistributedYield (%[[C]] : tensor<4xf32>, %[[D]] : tensor<4xf32>)
// CHECK: return %[[R]]#0, %[[R]]#1
func.func @independent_no_dependency() -> (tensor<4xf32>, tensor<4xf32>) {
  %in0 = tensor.empty() : tensor<4xf32>
  %in1 = tensor.empty() : tensor<4xf32>
  %r0 = distributed.DistributedKernel (%in0 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg0: tensor<4xf32>):
    %c = stablehlo.add %arg0, %arg0 : tensor<4xf32>
    distributed.DistributedYield (%c : tensor<4xf32>)
  }
  %r1 = distributed.DistributedKernel (%in1 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg1: tensor<4xf32>):
    %d = stablehlo.multiply %arg1, %arg1 : tensor<4xf32>
    distributed.DistributedYield (%d : tensor<4xf32>)
  }
  return %r0, %r1 : tensor<4xf32>, tensor<4xf32>
}

// -----

// The second kernel directly consumes the first kernel's result. The
// dependency is rewired to the shared internal value instead of round
// tripping through the (now removed) external result -- but since %r0 is
// also used outside the pair (returned directly), it must still appear
// among the merged kernel's own results.
// CHECK-LABEL: func.func @direct_dependency
// CHECK: %[[IN0:.*]] = tensor.empty
// CHECK: %[[R:.*]]:2 = distributed.DistributedKernel (%[[IN0]] : tensor<4xf32>) {{.*}}
// CHECK-NEXT: -> (tensor<4xf32>, tensor<4xf32>) {{.*}}
// CHECK-NEXT: axes () {
// CHECK-NEXT: ^bb0(%[[A0:.*]]: tensor<4xf32>):
// CHECK-NEXT: %[[C:.*]] = stablehlo.add %[[A0]], %[[A0]]
// CHECK-NEXT: %[[D:.*]] = stablehlo.multiply %[[C]], %[[C]]
// CHECK-NEXT: distributed.DistributedYield (%[[C]] : tensor<4xf32>, %[[D]] : tensor<4xf32>)
// CHECK: return %[[R]]#0, %[[R]]#1
func.func @direct_dependency() -> (tensor<4xf32>, tensor<4xf32>) {
  %in0 = tensor.empty() : tensor<4xf32>
  %r0 = distributed.DistributedKernel (%in0 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg0: tensor<4xf32>):
    %c = stablehlo.add %arg0, %arg0 : tensor<4xf32>
    distributed.DistributedYield (%c : tensor<4xf32>)
  }
  %r1 = distributed.DistributedKernel (%r0 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg1: tensor<4xf32>):
    %d = stablehlo.multiply %arg1, %arg1 : tensor<4xf32>
    distributed.DistributedYield (%d : tensor<4xf32>)
  }
  return %r0, %r1 : tensor<4xf32>, tensor<4xf32>
}

// -----

// Three adjacent trivial kernels collapse to a single kernel in one pass
// invocation: the first merge produces a new kernel that is itself
// revisited by the greedy driver, which then merges it with the third.
// CHECK-LABEL: func.func @three_in_a_row
// CHECK: %[[IN0:.*]] = tensor.empty
// CHECK: %[[R:.*]]:3 = distributed.DistributedKernel (%[[IN0]] : tensor<4xf32>) {{.*}}
// CHECK-NEXT: -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {{.*}}
// CHECK-NEXT: axes () {
// CHECK-NEXT: ^bb0(%[[A0:.*]]: tensor<4xf32>):
// CHECK-NEXT: %[[C:.*]] = stablehlo.add %[[A0]], %[[A0]]
// CHECK-NEXT: %[[D:.*]] = stablehlo.multiply %[[C]], %[[C]]
// CHECK-NEXT: %[[E:.*]] = stablehlo.subtract %[[D]], %[[D]]
// CHECK-NEXT: distributed.DistributedYield (%[[C]] : tensor<4xf32>, %[[D]] : tensor<4xf32>, %[[E]] : tensor<4xf32>)
// CHECK: return %[[R]]#0, %[[R]]#1, %[[R]]#2
func.func @three_in_a_row() -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
  %in0 = tensor.empty() : tensor<4xf32>
  %r0 = distributed.DistributedKernel (%in0 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg0: tensor<4xf32>):
    %c = stablehlo.add %arg0, %arg0 : tensor<4xf32>
    distributed.DistributedYield (%c : tensor<4xf32>)
  }
  %r1 = distributed.DistributedKernel (%r0 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg1: tensor<4xf32>):
    %d = stablehlo.multiply %arg1, %arg1 : tensor<4xf32>
    distributed.DistributedYield (%d : tensor<4xf32>)
  }
  %r2 = distributed.DistributedKernel (%r1 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg2: tensor<4xf32>):
    %e = stablehlo.subtract %arg2, %arg2 : tensor<4xf32>
    distributed.DistributedYield (%e : tensor<4xf32>)
  }
  return %r0, %r1, %r2 : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
}

// -----

// A trivial kernel adjacent to a still-genuinely-sharded kernel (its
// operand/result type differs from its body's block-arg/yield type, so
// real partitioning survives) must not be merged.
// CHECK-LABEL: module @trivial_next_to_sharded
module @trivial_next_to_sharded {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %phys = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %pf = axis.factor %phys : !distributed.physical_comm_axis<4, 1><4, 1>
  %pg = axis.product (%pf : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %in0 = tensor.empty() : tensor<4xf32>
  // CHECK: distributed.DistributedKernel
  %r0 = distributed.DistributedKernel (%in0 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg0: tensor<4xf32>):
    %c = stablehlo.add %arg0, %arg0 : tensor<4xf32>
    distributed.DistributedYield (%c : tensor<4xf32>)
  }
  %in1 = tensor.empty() : tensor<1xf32>
  // CHECK: distributed.DistributedKernel
  %r1 = distributed.DistributedKernel (%in1 : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%pg : !axis.factor_group<4>) {
  ^bb0(%arg1: tensor<4xf32>):
    distributed.DistributedYield (%arg1 : tensor<4xf32>)
  }
}

// -----

// Two trivial kernels separated by an unrelated op are not merged: this
// pass only ever looks at the immediate next sibling in the block, never
// hops over intervening ops (any op breaks adjacency, not just
// communication ops).
// CHECK-LABEL: func.func @not_physically_adjacent
func.func @not_physically_adjacent() -> (tensor<4xf32>, tensor<4xf32>) {
  %in0 = tensor.empty() : tensor<4xf32>
  // CHECK: distributed.DistributedKernel
  %r0 = distributed.DistributedKernel (%in0 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg0: tensor<4xf32>):
    %c = stablehlo.add %arg0, %arg0 : tensor<4xf32>
    distributed.DistributedYield (%c : tensor<4xf32>)
  }
  %unrelated = tensor.empty() : tensor<1xf32>
  %in1 = tensor.empty() : tensor<4xf32>
  // CHECK: distributed.DistributedKernel
  %r1 = distributed.DistributedKernel (%in1 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg1: tensor<4xf32>):
    %d = stablehlo.multiply %arg1, %arg1 : tensor<4xf32>
    distributed.DistributedYield (%d : tensor<4xf32>)
  }
  return %r0, %r1 : tensor<4xf32>, tensor<4xf32>
}

// -----

// A CastGlobalToLocal reading directly from the enclosing function's block
// argument has no dependency on anything computed earlier in the block, so
// it's safe to bubble all the way to the top -- clearing it from between an
// unrelated kernel and the one that actually consumes the cast, so the two
// kernels become adjacent and merge.
// CHECK-LABEL: sym_name = "hoist_up"
// CHECK: %[[CAST:.*]] = distributed.CastGlobalToLocal %arg0
// CHECK: %[[IN0:.*]] = tensor.empty
// CHECK: %{{.*}}:2 = distributed.DistributedKernel (%[[IN0]] : tensor<4xf32>, %[[CAST]] : tensor<4xf32>)
%g_hoist = axis.product ()
"distributed.DistributedFunction"() <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>, function_type = (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, sym_name = "hoist_up"}> ({
^bb0(%arg0: tensor<4xf32>):
  %in0 = tensor.empty() : tensor<4xf32>
  %r0 = distributed.DistributedKernel (%in0 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb1(%k0: tensor<4xf32>):
    %c = stablehlo.add %k0, %k0 : tensor<4xf32>
    distributed.DistributedYield (%c : tensor<4xf32>)
  }
  %cast = distributed.CastGlobalToLocal %arg0 axes (%g_hoist : !axis.factor_group<1>) : tensor<4xf32> -> tensor<4xf32>
  %r1 = distributed.DistributedKernel (%cast : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb2(%k1: tensor<4xf32>):
    %d = stablehlo.multiply %k1, %k1 : tensor<4xf32>
    distributed.DistributedYield (%d : tensor<4xf32>)
  }
  distributed.DistributedYield (%r0 : tensor<4xf32>, %r1 : tensor<4xf32>)
}) : () -> ()

// -----

// Symmetric to the hoist above: a CastLocalToGlobal whose sole use is the
// block terminator has nothing downstream depending on where it sits, so
// it's safe to sink past the kernel that currently follows it, clearing the
// way for the two kernels around it to merge.
// CHECK-LABEL: sym_name = "sink_down"
// CHECK: %[[R:.*]]:2 = distributed.DistributedKernel (%arg0 : tensor<4xf32>, %arg0 : tensor<4xf32>)
// CHECK: %[[CAST:.*]] = distributed.CastLocalToGlobal %[[R]]#0
// CHECK: distributed.DistributedYield (%[[CAST]] : tensor<4xf32>, %[[R]]#1 : tensor<4xf32>)
%g_sink = axis.product ()
"distributed.DistributedFunction"() <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>, function_type = (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, sym_name = "sink_down"}> ({
^bb0(%arg0: tensor<4xf32>):
  %r0 = distributed.DistributedKernel (%arg0 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb1(%k0: tensor<4xf32>):
    %c = stablehlo.add %k0, %k0 : tensor<4xf32>
    distributed.DistributedYield (%c : tensor<4xf32>)
  }
  %cast = distributed.CastLocalToGlobal %r0 axes (%g_sink : !axis.factor_group<1>) : tensor<4xf32> -> tensor<4xf32>
  %r1 = distributed.DistributedKernel (%arg0 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb2(%k1: tensor<4xf32>):
    %d = stablehlo.multiply %k1, %k1 : tensor<4xf32>
    distributed.DistributedYield (%d : tensor<4xf32>)
  }
  distributed.DistributedYield (%cast : tensor<4xf32>, %r1 : tensor<4xf32>)
}) : () -> ()

// -----

// Two adjacent hoistable casts must not swap past each other indefinitely:
// once they're next to each other, the sweep stops moving them (their
// relative order is preserved) instead of oscillating forever.
// CHECK-LABEL: sym_name = "two_hoistable_casts"
// CHECK: %[[C0:.*]] = distributed.CastGlobalToLocal %arg0
// CHECK: %[[C1:.*]] = distributed.CastGlobalToLocal %arg1
// CHECK: %[[IN0:.*]] = tensor.empty
// CHECK: %{{.*}}:2 = distributed.DistributedKernel (%[[IN0]] : tensor<4xf32>, %[[C0]] : tensor<4xf32>, %[[C1]] : tensor<4xf32>)
%g_two = axis.product ()
"distributed.DistributedFunction"() <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, function_type = (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, sym_name = "two_hoistable_casts"}> ({
^bb0(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>):
  %in0 = tensor.empty() : tensor<4xf32>
  %r0 = distributed.DistributedKernel (%in0 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb1(%k0: tensor<4xf32>):
    %c = stablehlo.add %k0, %k0 : tensor<4xf32>
    distributed.DistributedYield (%c : tensor<4xf32>)
  }
  %cast0 = distributed.CastGlobalToLocal %arg0 axes (%g_two : !axis.factor_group<1>) : tensor<4xf32> -> tensor<4xf32>
  %cast1 = distributed.CastGlobalToLocal %arg1 axes (%g_two : !axis.factor_group<1>) : tensor<4xf32> -> tensor<4xf32>
  %r1 = distributed.DistributedKernel (%cast0 : tensor<4xf32>, %cast1 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb2(%k1: tensor<4xf32>, %k2: tensor<4xf32>):
    %d = stablehlo.multiply %k1, %k2 : tensor<4xf32>
    distributed.DistributedYield (%d : tensor<4xf32>)
  }
  distributed.DistributedYield (%r0 : tensor<4xf32>, %r1 : tensor<4xf32>)
}) : () -> ()

// -----

// The kv-heads repeat pattern: two trivial kernels are not directly
// adjacent but are instead joined by a CastLocalToGlobal/CastGlobalToLocal
// round trip naming two different logical axes (e.g. the kv-heads axis on
// one side, the query-heads/repeat axis on the other) that happen to agree
// on local shape. FoldCastRoundTrip declines this pair since the two casts'
// partitioning_axes differ, but from this pass's vantage point -- deciding
// whether to splice two kernel bodies together -- the shared local shape is
// enough: the round trip is spliced out and the two bodies merge into one
// kernel, same as if they'd been directly adjacent.
// CHECK-LABEL: module @cast_boundary_shape_identity
// CHECK-NOT: distributed.CastLocalToGlobal
// CHECK-NOT: distributed.CastGlobalToLocal
// CHECK: %[[R:.*]]:2 = distributed.DistributedKernel (%{{.*}} : tensor<1xf32>)
// CHECK-NEXT: -> (tensor<1xf32>, tensor<1xf32>) {{.*}}
// CHECK-NEXT: axes () {
// CHECK-NEXT: ^bb0(%[[A0:.*]]: tensor<1xf32>):
// CHECK-NEXT: %[[C:.*]] = stablehlo.add %[[A0]], %[[A0]]
// CHECK-NEXT: %[[D:.*]] = stablehlo.multiply %[[C]], %[[C]]
// CHECK-NEXT: distributed.DistributedYield (%[[C]] : tensor<1xf32>, %[[D]] : tensor<1xf32>)
module @cast_boundary_shape_identity {
  func.func @main() {
    return
  }
  %d0 = distributed.DeviceLocalAxis 4 : <4>
  %d1 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %d0 : !distributed.device_local_axis<4><4, 1>
  %g0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %f1 = axis.factor %d1 : !distributed.device_local_axis<4><4, 1>
  %g1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %in0 = tensor.empty() : tensor<1xf32>
  %r0 = distributed.DistributedKernel (%in0 : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg0: tensor<1xf32>):
    %c = stablehlo.add %arg0, %arg0 : tensor<1xf32>
    distributed.DistributedYield (%c : tensor<1xf32>)
  }
  %cast0 = distributed.CastLocalToGlobal %r0 axes (%g0 : !axis.factor_group<4>) : tensor<1xf32> -> tensor<4xf32>
  %cast1 = distributed.CastGlobalToLocal %cast0 axes (%g1 : !axis.factor_group<4>) : tensor<4xf32> -> tensor<1xf32>
  %r1 = distributed.DistributedKernel (%cast1 : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg1: tensor<1xf32>):
    %d = stablehlo.multiply %arg1, %arg1 : tensor<1xf32>
    distributed.DistributedYield (%d : tensor<1xf32>)
  }
}

// -----

// Same-extent axes on the two boundary casts are not by themselves enough:
// here the round trip's own net shape changes (tensor<1xf32> in, but
// tensor<4xf32> comes back out, since the second cast only divides by a
// trivial factor group instead of undoing the first cast's growth) --
// real per-element movement, not just an axis relabeling -- so this must
// not merge; both kernels and the full cast pair survive untouched.
// CHECK-LABEL: module @cast_boundary_not_shape_identity
// CHECK: distributed.DistributedKernel
// CHECK: distributed.CastLocalToGlobal
// CHECK: distributed.CastGlobalToLocal
// CHECK: distributed.DistributedKernel
module @cast_boundary_not_shape_identity {
  func.func @main() {
    return
  }
  %d0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %d0 : !distributed.device_local_axis<4><4, 1>
  %g0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %g_triv = axis.product ()
  %in0 = tensor.empty() : tensor<1xf32>
  %r0 = distributed.DistributedKernel (%in0 : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg0: tensor<1xf32>):
    %c = stablehlo.add %arg0, %arg0 : tensor<1xf32>
    distributed.DistributedYield (%c : tensor<1xf32>)
  }
  %cast0 = distributed.CastLocalToGlobal %r0 axes (%g0 : !axis.factor_group<4>) : tensor<1xf32> -> tensor<4xf32>
  %cast1 = distributed.CastGlobalToLocal %cast0 axes (%g_triv : !axis.factor_group<1>) : tensor<4xf32> -> tensor<4xf32>
  %r1 = distributed.DistributedKernel (%cast1 : tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<4xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%arg1: tensor<4xf32>):
    %d = stablehlo.multiply %arg1, %arg1 : tensor<4xf32>
    distributed.DistributedYield (%d : tensor<4xf32>)
  }
}

// -----

// A CastGlobalToLocal fed by a block argument whose partitioning group is
// defined in the same block hoists no further than that group's definition.
// CHECK-LABEL: func.func @hoist_stops_at_group
// CHECK: %[[GROUP:.*]] = axis.product
// CHECK-NEXT: distributed.CastGlobalToLocal %{{.*}} axes (%[[GROUP]]
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0]
func.func @hoist_stops_at_group(%g: tensor<4xf32>) -> tensor<2xf32> {
  %mesh = distributed.GetPhysicalMeshAxes @mesh : !p0
  %f = axis.factor %mesh : !distributed.physical_comm_axis<2, 1><2, 1>
  %s = axis.product (%f : !axis.axis_factor<!p0, 2, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%s : !axis.factor_group<2>) : tensor<4xf32> -> tensor<2xf32>
  return %x : tensor<2xf32>
}

// -----

// A block-argument CastGlobalToLocal doesn't hoist above a leading constant, so the pass terminates.
// CHECK-LABEL: module @hoist_stops_at_leading_constant
// CHECK: ^bb0
// CHECK-NEXT: stablehlo.constant
// CHECK-NEXT: distributed.CastGlobalToLocal
module @hoist_stops_at_leading_constant {
  %l = distributed.DeviceLocalAxis 4 : <4>
  %f = axis.factor %l : !distributed.device_local_axis<4><4, 1>
  %g = axis.product (%f : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  "distributed.DistributedFunction"(%g, %g, %g) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xui32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4xf32>):
    %c = stablehlo.constant dense<1> : tensor<1xui32>
    %x = distributed.CastGlobalToLocal %arg0 axes (%g : !axis.factor_group<4>) : tensor<4xf32> -> tensor<1xf32>
    %r = distributed.CastLocalToGlobal %x axes (%g : !axis.factor_group<4>) : tensor<1xf32> -> tensor<4xf32>
    %y = distributed.CastLocalToGlobal %c axes (%g : !axis.factor_group<4>) : tensor<1xui32> -> tensor<4xui32>
    distributed.DistributedYield (%r : tensor<4xf32>, %y : tensor<4xui32>)
  }) : (!axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<4>) -> ()
}
