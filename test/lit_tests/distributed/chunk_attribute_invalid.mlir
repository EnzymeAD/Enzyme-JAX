// RUN: enzymexlamlir-opt %s --split-input-file --verify-diagnostics -o /dev/null

// What the verifier checks of the form of distributed.chunk. Whether the item
// carries the digit it names is checked where the attribute is read
// (manifest_units_chunk_invalid.mlir).

// A well-formed item on a kernel is accepted.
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
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
}

// -----

// A unit's array of per-term items is accepted.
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
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}, {term = 2, run = 0, dimension = 0, digit = 0, extents = array<i64: 2>, stage = 1, position = 0}]}
}

// -----

// An item that is not a dictionary is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.chunk' to be a dictionary}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.chunk = [0, 1]}
}

// -----

// A field the item doesn't have is rejected: `term` belongs to a unit's items
// only.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.chunk' to have no field `term`}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.chunk = {term = 0, run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
}

// -----

// A missing field is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.chunk' to have a non-negative signless integer `run` that fits in 64 bits}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.chunk = {dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
}

// -----

// A negative field is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.chunk' to have a non-negative signless integer `position` that fits in 64 bits}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = -1}}
}

// -----

// An unsigned field is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.chunk' to have a non-negative signless integer `position` that fits in 64 bits}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0 : ui32}}
}

// -----

// A field too wide for 64 bits is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.chunk' to have a non-negative signless integer `position` that fits in 64 bits}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 36893488147419103232 : i128}}
}

// -----

// A boolean field is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.chunk' to have a non-negative signless integer `run` that fits in 64 bits}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.chunk = {run = false, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
}

// -----

// An item on a kernel without a result is rejected: its digit lies on the
// first result.
module {
  func.func @main() { return }
  %in = stablehlo.constant dense<1.0> : tensor<2xf32>
  // expected-error@+1 {{expects 'distributed.chunk' only on an op whose first result is a ranked tensor, which the chunked digit lies on}}
  distributed.DistributedKernel (%in : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
    -> () #distributed.indexed_tensor_sharding_per_value<[]>
    axes () {
  ^bb0(%arg0: tensor<2xf32>):
    distributed.DistributedYield ()
  } {distributed.chunk = {run = 0, dimension = 0, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
}

// -----

// Empty extents are rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.chunk' to have `extents`, a non-empty array<i64> of extents of at least 2}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64>, stage = 0, position = 0}}
}

// -----

// An extent below 2 is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.chunk' to have `extents`, a non-empty array<i64> of extents of at least 2}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2, 1>, stage = 0, position = 0}}
}

// -----

// A dimension past the first result's rank is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.chunk' to name a dimension of the op's first result, got dimension 2 of a rank-2 result}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.chunk = {run = 0, dimension = 2, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
}

// -----

// A unit's attribute that is not an array is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.chunk' on a derivation unit to be a non-empty array of dictionaries, one per chunked term}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.derivation_unit, distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}}
}

// -----

// A unit's item without its term is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.chunk' to have a non-negative signless integer `term` that fits in 64 bits}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.derivation_unit, distributed.chunk = [{run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}]}
}

// -----

// A unit's term named twice is rejected.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %low = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %high = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%low : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%high : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{expects 'distributed.chunk' to name each term once, got term 0 twice}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  } {distributed.derivation_unit, distributed.chunk = [{term = 0, run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}, {term = 0, run = 1, dimension = 0, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}]}
}

// -----

// An op other than a kernel or an Await is rejected.
module {
  func.func @main() { return }
  // expected-error@+1 {{expects 'distributed.chunk' only on a distributed.DistributedKernel or a distributed.Await}}
  %in = stablehlo.constant {distributed.chunk = {run = 0, dimension = 1, digit = 0, extents = array<i64: 2>, stage = 0, position = 0}} dense<1.0> : tensor<1x1xf32>
}
