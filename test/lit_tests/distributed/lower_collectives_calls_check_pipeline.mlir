// RUN: enzymexlamlir-opt %s --distributed-search-lowering-pipeline=check-calls=true -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt %s --distributed-search-lowering-pipeline -o /dev/null 2>&1 | FileCheck %s --check-prefix=OFF --allow-empty

// distributed-search-lowering-pipeline forwards check-calls to
// distributed-lower-collectives. A sum over the upper digit of axis0 and over
// axis1 is a reduce window of two all-reduces, lowered as one call, whose
// decoded steps are the priced ones. Without the option there is no remark.
// CHECK: remark: check-calls: priced {{\[}}[[STEPS:.*]]] decoded all_reduce over (0, 2, 2) (1, 1, 2) {{\[}}[[STEPS]]]
// OFF-NOT: check-calls

module {
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>]

  func.func @main() { return }

  %p0, %p1 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>

  %lf0_upper = axis.factor %p0 : !distributed.physical_comm_axis<4, 2> <2, 2>
  %lf0_lower = axis.factor %p0 : !distributed.physical_comm_axis<4, 2> <2, 1>
  %lf1 = axis.factor %p1 : !distributed.physical_comm_axis<2, 1> <2, 1>

  %ta = axis.getaxis tensor<8xf32> 0
  %tf0 = axis.factor %ta : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>

  %r0 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rf0 = axis.factor %r0 : !distributed.replication_axis<2> <2, 1>
  %r1 = distributed.ReplicationAxis 2 : !distributed.replication_axis<2>
  %rf1 = axis.factor %r1 : !distributed.replication_axis<2> <2, 1>

  %mesh_in = axis.product (%lf0_upper : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 2>, %lf0_lower : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 1>, %lf1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %mesh_out = axis.product (%lf0_upper : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 2>, %lf0_lower : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 1>, %lf1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %reduction = axis.product (%lf0_upper : !axis.axis_factor<!distributed.physical_comm_axis<4, 2>, 2, 2>, %lf1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)

  %lhs_group_0 = axis.product (%rf0 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs_group_0 = axis.product (%lf0_upper : !axis.axis_factor<!distributed.physical_comm_axis<4,2>, 2, 2>)

  %lhs_group_1 = axis.product (%lf0_lower : !axis.axis_factor<!distributed.physical_comm_axis<4,2>, 2, 1>)
  %rhs_group_1 = axis.product (%lf0_lower : !axis.axis_factor<!distributed.physical_comm_axis<4,2>, 2, 1>)

  %lhs_group_2 = axis.product (%rf1 : !axis.axis_factor<!distributed.replication_axis<2>, 2, 1>)
  %rhs_group_2 = axis.product (%lf1 : !axis.axis_factor<!distributed.physical_comm_axis<2,1>, 2, 1>)

  %lhs_group_3 = axis.product (%tf0 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %rhs_group_3 = axis.product (%tf0 : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)

  %none = axis.product ()

  %mapping = axis.map %lhs_group_0, %lhs_group_1, %lhs_group_2, %lhs_group_3 to %rhs_group_0, %rhs_group_1, %rhs_group_2, %rhs_group_3 : [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<8>] [!axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<2>, !axis.factor_group<8>]

  %input = stablehlo.constant dense<1.0> : tensor<8xf32>
  %sum = distributed.DistributedKernel (%input : tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
  ^bb0(%a: tensor<8xf32>):
    %c = stablehlo.multiply %a, %a {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>} : tensor<8xf32>
    distributed.DistributedYield (%c : tensor<8xf32>)
  }

  %h = distributed.Collective %sum : tensor<8xf32> on %mesh_in : !axis.factor_group<8> to tensor<8xf32> on %mesh_out : !axis.factor_group<8> reduces (%reduction : !axis.factor_group<4>) maps %mapping : !axis.map {
  ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
    %s = stablehlo.add %lhs, %rhs : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %v = distributed.Await %h : !distributed.asynch_handle<tensor<8xf32>> -> tensor<8xf32>
  // The per-device lowering rejects an unused collective result; the cast back
  // to a global value gives it a use.
  %result = distributed.CastLocalToGlobal %v axes (%none : !axis.factor_group<1>) : tensor<8xf32> -> tensor<8xf32>
}
