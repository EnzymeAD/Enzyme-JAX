// RUN: enzymexlamlir-opt %s --split-input-file --verify-diagnostics -o /dev/null

// Two slots over the same digits of one axis are required to be disjoint unless
// a derivation unit kernel's distributed.slot_conflicts leaves that pair out.

// A pair not listed in slot_conflicts may share a factor.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %f = axis.factor %dev : !distributed.device_local_axis<2><2, 1>
  %a = axis.product (%f : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %a : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.slot_conflicts = []}
}

// -----

// A pair listed in slot_conflicts must be disjoint.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %f = axis.factor %dev : !distributed.device_local_axis<2><2, 1>
  %a = axis.product (%f : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{requires partitioning_axes slots to be disjoint, but slot 0 and slot 1 both cover digits [1, 2) of the same '!distributed.device_local_axis<2>'}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %a : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.slot_conflicts = [array<i64: 0, 1>]}
}
