// RUN: enzymexlamlir-opt %s --split-input-file --mlir-very-unsafe-disable-verifier-on-parsing --verify-each=0 --distributed-verify-kernels --verify-diagnostics -o /dev/null

// The op verifier is skipped at parse time and between passes; the explicit
// pass is what reports the violation.

// Two slots covering the same digits of one axis.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %whole = axis.factor %dev : !distributed.device_local_axis<4><4, 1>
  %half = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %a = axis.product (%whole : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %b = axis.product (%half : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  // expected-error@+1 {{requires partitioning_axes slots to be disjoint, but slot 0 and slot 1 both cover digits [2, 4) of the same '!distributed.device_local_axis<4>'}}
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<4>, %b : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<4x2xf32>)
  }
}

// -----


// Different digits of one axis, and repeated extent-1 slots, are fine.
module {
  func.func @main() { return }
  %dev = distributed.DeviceLocalAxis 4 : !distributed.device_local_axis<4>
  %lo = axis.factor %dev : !distributed.device_local_axis<4><2, 1>
  %hi = axis.factor %dev : !distributed.device_local_axis<4><2, 2>
  %one = axis.factor %dev : !distributed.device_local_axis<4><1, 1>
  %a = axis.product (%lo : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 1>)
  %b = axis.product (%hi : !axis.axis_factor<!distributed.device_local_axis<4>, 2, 2>)
  %t = axis.product (%one : !axis.axis_factor<!distributed.device_local_axis<4>, 1, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<1x1xf32>
  %r = distributed.DistributedKernel (%in : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>, %b : !axis.factor_group<2>, %t : !axis.factor_group<1>, %t : !axis.factor_group<1>) {
  ^bb0(%arg0: tensor<2x2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2x2xf32>)
  }
}

// -----

// A kernel axis on a physical mesh factor: the search binds only logical
// axes, so the pipeline's output may hold none.
module {
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main() { return }
  %physical = distributed.GetPhysicalMeshAxes @mesh2 : !distributed.physical_comm_axis<2, 1>
  %whole = axis.factor %physical : !distributed.physical_comm_axis<2, 1><2, 1>
  %a = axis.product (%whole : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in = stablehlo.constant dense<1.0> : tensor<1xf32>
  // expected-error@+1 {{partitioning_axes slot 0 holds a factor of the physical axis '!distributed.physical_comm_axis<2, 1>'; only the search binds kernels to physical axes}}
  %r = distributed.DistributedKernel (%in : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%a : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2xf32>):
    distributed.DistributedYield (%arg0 : tensor<2xf32>)
  }
}

// -----

// A kernel axis that is not an axis.product, here a function argument, is
// rejected because its factors cannot be checked.
module {
  func.func @main(%group: !axis.factor_group<2>) {
    %in = stablehlo.constant dense<1.0> : tensor<1xf32>
    // expected-error@+1 {{partitioning_axes slot 0 is not defined by an axis.product}}
    %r = distributed.DistributedKernel (%in : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%group : !axis.factor_group<2>) {
    ^bb0(%arg0: tensor<2xf32>):
      distributed.DistributedYield (%arg0 : tensor<2xf32>)
    }
    return
  }
}
