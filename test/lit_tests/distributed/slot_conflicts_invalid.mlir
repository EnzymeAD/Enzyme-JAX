// RUN: enzymexlamlir-opt %s --split-input-file --verify-diagnostics -o /dev/null

// What the verifier checks of distributed.slot_conflicts on a kernel with two
// partitioning axes (slots 0 and 1).

// A list of in-range pairs is accepted.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.slot_conflicts = [array<i64: 0, 1>]}
}

// -----

// A value that is not an array is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.slot_conflicts' to be an array of slot pairs}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.slot_conflicts = array<i64: 0, 1>}
}

// -----

// An entry that is not an i64 array is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects each entry of 'distributed.slot_conflicts' to be a 2-element i64 array}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.slot_conflicts = [[0, 1]]}
}

// -----

// An entry of three elements is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects each entry of 'distributed.slot_conflicts' to be a 2-element i64 array}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.slot_conflicts = [array<i64: 0, 1, 1>]}
}

// -----

// A pair out of order is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{to satisfy 0 <= i < j < 2 (the number of partitioning axes), got [1, 0]}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.slot_conflicts = [array<i64: 1, 0>]}
}

// -----

// A pair repeating a slot is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{got [1, 1]}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.slot_conflicts = [array<i64: 1, 1>]}
}

// -----

// A slot past the kernel's partitioning axes is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{got [0, 2]}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.slot_conflicts = [array<i64: 0, 2>]}
}

// -----

// A negative slot is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{got [-1, 1]}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.slot_conflicts = [array<i64: -1, 1>]}
}

// -----

// The attribute is only for a distributed.DistributedKernel.
func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error@+1 {{expects 'distributed.slot_conflicts' only on a distributed.DistributedKernel}}
  %s = stablehlo.add %x, %x {distributed.slot_conflicts = []} : tensor<4xf32>
  return %s : tensor<4xf32>
}
