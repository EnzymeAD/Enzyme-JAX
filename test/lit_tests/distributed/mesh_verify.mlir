// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s

// Module-level axis and function wiring is valid without mesh wrapper.
module {
  %axis = axis.getaxis tensor<4xf32> 0
  %f0 = axis.factor %axis : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %ctx = axis.product (%f0 : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  "distributed.DistributedFunction"(%ctx) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<4xf32>) -> tensor<4xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4xf32>):
    distributed.DistributedYield (%arg0 : tensor<4xf32>)
  }) : (!axis.factor_group<4>) -> ()
}

// -----

// An unknown mesh symbol is rejected.
module {
  // expected-error @+1 {{references unknown physical mesh symbol @missing_mesh}}
  %a = distributed.GetPhysicalMeshAxes @missing_mesh : !distributed.physical_comm_axis<4, 1>
}

// -----

// A symbol naming a non-PhysicalMesh op is rejected.
module {
  func.func private @not_a_mesh()
  // expected-error @+1 {{references unknown physical mesh symbol @not_a_mesh}}
  %a = distributed.GetPhysicalMeshAxes @not_a_mesh : !distributed.physical_comm_axis<4, 1>
}

// -----

// A result count other than the mesh's axis count is rejected.
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  // expected-error @+1 {{requires result count to match referenced physical mesh axes size (1 != 2)}}
  %a = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<2, 2>
}

// -----

// A result type differing from its mesh axis's type is rejected.
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  // expected-error @+1 {{requires result #1 to have type '!distributed.physical_comm_axis<2, 1>', but got '!distributed.physical_comm_axis<4, 1>'}}
  %a:2 = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<4, 1>
}

// -----

// A mesh symbol resolves to an enclosing module's mesh.
module {
  distributed.PhysicalMesh @outer device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  module {
    %a = distributed.GetPhysicalMeshAxes @outer : !distributed.physical_comm_axis<4, 1>
  }
}

// -----

// A nested module's mesh shadows an enclosing mesh of the same name.
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  module {
    distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
    %a = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<2, 1>
  }
}

// -----

// A nested module's non-mesh op shadows an enclosing mesh of the same name, so
// the symbol is rejected.
module {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  module {
    func.func private @mesh()
    // expected-error @+1 {{references unknown physical mesh symbol @mesh}}
    %a = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<4, 1>
  }
}

// -----

// A mesh in a sibling module is not visible.
module {
  module {
    distributed.PhysicalMesh @sibling device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  }
  module {
    // expected-error @+1 {{references unknown physical mesh symbol @sibling}}
    %a = distributed.GetPhysicalMeshAxes @sibling : !distributed.physical_comm_axis<4, 1>
  }
}
