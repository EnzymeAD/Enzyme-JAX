// RUN: enzymexlamlir-opt --distributed-atomize-collectives --distributed-lower-collectives --verify-diagnostics %s

// A collective whose roles form an indivisible piece (a mesh digit of 2 swapped with a local digit of 3) plans, but lowering it is unsupported.
module @indivisible_piece {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  func.func @main() { return }
  %p = distributed.GetPhysicalMeshAxes @mesh : !distributed.physical_comm_axis<2, 1>
  %p2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %mesh = axis.product (%p2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %in0 = axis.getaxis tensor<3xf32> 0
  %in0_3 = axis.factor %in0 : !axis.shape_axis<tensor<3xf32>, 0> <3, 1>
  %lhs = axis.product (%p2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %in0_3 : !axis.axis_factor<!axis.shape_axis<tensor<3xf32>, 0>, 3, 1>)
  %out0 = axis.getaxis tensor<3xf32> 0
  %out0_3 = axis.factor %out0 : !axis.shape_axis<tensor<3xf32>, 0> <3, 1>
  %rhs = axis.product (%out0_3 : !axis.axis_factor<!axis.shape_axis<tensor<3xf32>, 0>, 3, 1>, %p2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<6>] [!axis.factor_group<6>]
  %local = tensor.empty() : tensor<3xf32>
  // Atomization reports the collective's atoms as a remark.
  // expected-remark @+2 {{mesh0: 2}}
  // expected-error @+1 {{lowering a collective with an indivisible piece is unsupported}}
  %h = distributed.Collective %local : tensor<3xf32> on %mesh : !axis.factor_group<2> to tensor<3xf32> on %mesh : !axis.factor_group<2> reduces () maps %map : !axis.map
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<3xf32>> -> tensor<3xf32>
}
