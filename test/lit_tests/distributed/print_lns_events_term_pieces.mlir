// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true rollout=true" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true rollout=true unit-plans=sparse" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE

// Units whose plan holds a digit their kind term communicates over: the
// term's events are its pieces. The sort cases run under fixed plans, the
// stencil case under sparse plans (SPARSE).

// pieces_alone: a communicating term's pieces follow their reads and, alone, take its price.
// A sort of 4 with its top digit on the mesh digit, whose plan swaps over the
// held digit:
// - the swap's all-gather waits on an earlier event (`after` an index);
// - the kernel keeping one of the gathered pair reads a communication event,
//   the gather's last step;
// - the pieces carry nothing.
// CHECK-LABEL: remark: events{{$}}
// CHECK: all-gather step [[STEP:[0-9]+]] term [[SWAP:[0-9]+]] piece 0 chain 0 {{.*}} after {{[0-9]+}} carries []{{$}}
// CHECK: kernel step [[STEP]] term [[SWAP]] piece 1 {{.*}} inputs {{\[}}[[READ:[0-9]+]]{{\]}} carries []{{$}}
// CHECK: remark: events match the sum of parts
// CHECK: remark: rollout time
// CHECK: {{^}}  event [[READ]]: start
// CHECK: remark: rollout matches the sum of parts
module {
  %a_axis = distributed.LogicalMeshAxes 4 : <4>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<4><4, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  "distributed.DistributedFunction"(%slot_a) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<4xf32>) -> tensor<4xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_a : !axis.factor_group<4>) : tensor<4xf32> -> tensor<1xf32>
    %1 = distributed.DistributedKernel (%0 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<4>) {
    ^bb0(%arg1: tensor<4xf32>):
      %t = distributed.Term "sort"(%arg1) roles <([i])->([i]) {i=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<4xf32>) -> tensor<4xf32>
      distributed.DistributedYield (%t : tensor<4xf32>)
    } {distributed.derivation_unit}
    %2 = distributed.CastLocalToGlobal %1 axes (%slot_a : !axis.factor_group<4>) : tensor<1xf32> -> tensor<4xf32>
    distributed.DistributedYield (%2 : tensor<4xf32>)
  }) : (!axis.factor_group<4>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}

// -----

// pieces_beside_independent: a piece's collective overlaps a kernel it neither reads nor feeds.
// A sort of 2 with its one digit on the mesh digit, whose plan is the held
// swap alone, reads a negation. An exponential between the two in IR order is
// independent of both, so the swap's all-gather runs while it does and the
// rollout takes less than the sum of parts. The mesh's slow compute makes the
// kernels long beside the gather.
// CHECK-LABEL: remark: events{{$}}
// CHECK: all-gather step [[UNIT:[0-9]+]] term 0 piece 0 chain 0
// CHECK-NEXT: kernel step [[UNIT]] term 0 piece 1
// CHECK: remark: rollout is below the sum of parts
module {
  %a_axis = distributed.LogicalMeshAxes 2 : <2>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  "distributed.DistributedFunction"(%slot_a) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<2xf32>, tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_a : !axis.factor_group<2>) : tensor<2xf32> -> tensor<1xf32>
    %1 = distributed.DistributedKernel (%0 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>) {
    ^bb0(%x: tensor<2xf32>):
      %n = stablehlo.negate %x {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<2xf32>
      distributed.DistributedYield (%n : tensor<2xf32>)
    }
    %2 = distributed.CastGlobalToLocal %arg1 axes (%slot_a : !axis.factor_group<2>) : tensor<2xf32> -> tensor<1xf32>
    %3 = distributed.DistributedKernel (%2 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>) {
    ^bb0(%y: tensor<2xf32>):
      %e = stablehlo.exponential %y {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<2xf32>
      distributed.DistributedYield (%e : tensor<2xf32>)
    }
    %4 = distributed.DistributedKernel (%1 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>) {
    ^bb0(%arg2: tensor<2xf32>):
      %t = distributed.Term "sort"(%arg2) roles <([i])->([i]) {i=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<2xf32>) -> tensor<2xf32>
      distributed.DistributedYield (%t : tensor<2xf32>)
    } {distributed.derivation_unit}
    %5 = distributed.CastLocalToGlobal %4 axes (%slot_a : !axis.factor_group<2>) : tensor<1xf32> -> tensor<2xf32>
    %6 = distributed.CastLocalToGlobal %3 axes (%slot_a : !axis.factor_group<2>) : tensor<1xf32> -> tensor<2xf32>
    distributed.DistributedYield (%5 : tensor<2xf32>, %6 : tensor<2xf32>)
  }) : (!axis.factor_group<2>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e18}
}

// -----

// sparse_pieces: under a sparse plan, a communicating term's collective waits on its run piece and, alone, the events take its price.
// A stencil of 16 on 2 devices whose sparse plan holds the stencil term: a run
// piece, its all-gather and the run reading the gather.
// SPARSE: {{.*}}:[[@LINE+5]]:1: remark: events{{$}}
// SPARSE: event [[FIRST:[0-9]+]]: kernel step [[STEP:[0-9]+]] term [[TERM:[0-9]+]] piece 0
// SPARSE: all-gather step [[STEP]] term [[TERM]] piece 1 chain 0 {{.*}} after [[FIRST]] carries
// SPARSE: kernel step [[STEP]] term [[TERM]] piece 2
// SPARSE: remark: events match the sum of parts
module {
  %a_axis = distributed.LogicalMeshAxes 2 : <2>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  "distributed.DistributedFunction"(%slot_a) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, function_type = (tensor<16xf32>, tensor<3xf32>) -> tensor<16xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<16xf32>, %arg1: tensor<3xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_a : !axis.factor_group<2>) : tensor<16xf32> -> tensor<8xf32>
    %1 = distributed.DistributedKernel (%0 : tensor<8xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>) {
    ^bb0(%x: tensor<16xf32>):
      %n = stablehlo.negate %x {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<16xf32>
      distributed.DistributedYield (%n : tensor<16xf32>)
    }
    %2 = distributed.DistributedKernel (%arg1 : tensor<3xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<3xf32>) <[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      axes () {
    ^bb0(%y: tensor<3xf32>):
      %e = stablehlo.exponential %y {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>} : tensor<3xf32>
      distributed.DistributedYield (%e : tensor<3xf32>)
    }
    %4 = distributed.DistributedKernel (%1 : tensor<8xf32>, %2 : tensor<3xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<8xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>) {
    ^bb0(%arg2: tensor<16xf32>, %arg3: tensor<3xf32>):
      %t = distributed.Term "stencil"(%arg2, %arg3) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 2} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<16xf32>, tensor<3xf32>) -> tensor<16xf32>
      distributed.DistributedYield (%t : tensor<16xf32>)
    } {distributed.derivation_unit}
    %5 = distributed.CastLocalToGlobal %4 axes (%slot_a : !axis.factor_group<2>) : tensor<8xf32> -> tensor<16xf32>
    distributed.DistributedYield (%5 : tensor<16xf32>)
  }) : (!axis.factor_group<2>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}
