// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true rollout=true" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true rollout=true unit-plans=sparse" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE

// Units whose plan holds a digit their kind term communicates over: the
// term's events are its pieces. The sort cases run under fixed plans, the
// stencil and test_shift cases under sparse plans (SPARSE).

// pieces_alone: a communicating term's pieces follow their reads and, alone, add up to its price.
// A sort of 4 with its top digit on the mesh digit, whose plan swaps over the
// held digit:
// - the swap's all-gather waits on an earlier event (`after` an index);
// - the parity of the device's coordinate, a piece of its own, reads nothing;
// - the kernel keeping one of the gathered pair reads a communication event,
//   the gather's last step, and the parity;
// - the pieces carry nothing.
// The events' own times add up to the term's price; the rollout's time is
// left unchecked, since the parity overlaps the gather.
// CHECK-LABEL: remark: events{{$}}
// CHECK: all-gather step [[STEP:[0-9]+]] term [[SWAP:[0-9]+]] piece 0 chain 0 {{.*}} after {{[0-9]+}} carries []{{$}}
// CHECK: event [[PARITY:[0-9]+]]: kernel step [[STEP]] term [[SWAP]] piece 1 {{.*}} inputs [] carries []{{$}}
// CHECK: kernel step [[STEP]] term [[SWAP]] piece 2 {{.*}} inputs {{\[}}[[READ:[0-9]+]] [[PARITY]]{{\]}} carries []{{$}}
// CHECK: remark: events match the sum of parts
// CHECK: remark: rollout time
// CHECK: {{^}}  event [[READ]]: start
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

// pieces_beside_independent: a piece's collective overlaps a kernel of another unit that it neither reads nor feeds.
// A sort of 2 with its one digit on the mesh digit, whose plan is the held
// swap alone, reads a negation. An exponential over a large input of its own,
// between the two in IR order, is independent of both, so the swap's
// all-gather runs while it does and the rollout takes less than the sum of
// parts. The swap's own parity piece also overlaps the gather, but on this
// fast mesh it is far too short to account for the difference.
// CHECK-LABEL: remark: events{{$}}
// CHECK: all-gather step [[UNIT:[0-9]+]] term 0 piece 0 chain 0
// CHECK-NEXT: kernel step [[UNIT]] term 0 piece 1
// CHECK: remark: rollout is below the sum of parts
module {
  %a_axis = distributed.LogicalMeshAxes 2 : <2>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  "distributed.DistributedFunction"(%slot_a) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<2xf32>, tensor<8192xf32>) -> (tensor<2xf32>, tensor<8192xf32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<2xf32>, %arg1: tensor<8192xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_a : !axis.factor_group<2>) : tensor<2xf32> -> tensor<1xf32>
    %1 = distributed.DistributedKernel (%0 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>) {
    ^bb0(%x: tensor<2xf32>):
      %n = stablehlo.negate %x {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<2xf32>
      distributed.DistributedYield (%n : tensor<2xf32>)
    }
    %2 = distributed.CastGlobalToLocal %arg1 axes (%slot_a : !axis.factor_group<2>) : tensor<8192xf32> -> tensor<4096xf32>
    %3 = distributed.DistributedKernel (%2 : tensor<4096xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<4096xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>) {
    ^bb0(%y: tensor<8192xf32>):
      %e = stablehlo.exponential %y {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<8192xf32>
      distributed.DistributedYield (%e : tensor<8192xf32>)
    }
    %4 = distributed.DistributedKernel (%1 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>) {
    ^bb0(%arg2: tensor<2xf32>):
      %t = distributed.Term "sort"(%arg2) roles <([i])->([i]) {i=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<2xf32>) -> tensor<2xf32>
      distributed.DistributedYield (%t : tensor<2xf32>)
    } {distributed.derivation_unit}
    %5 = distributed.CastLocalToGlobal %4 axes (%slot_a : !axis.factor_group<2>) : tensor<1xf32> -> tensor<2xf32>
    %6 = distributed.CastLocalToGlobal %3 axes (%slot_a : !axis.factor_group<2>) : tensor<4096xf32> -> tensor<8192xf32>
    distributed.DistributedYield (%5 : tensor<2xf32>, %6 : tensor<8192xf32>)
  }) : (!axis.factor_group<2>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}

// -----

// piece_beside_its_collective: a term's independent piece overlaps the term's
// own collective.
// The held swap of a sort of 2 alone in its program: the parity of the
// device's coordinate reads no gathered value, so it runs while the gather
// does and the rollout takes less than the sum of parts. The mesh's slow
// compute makes the parity long beside the gather.
// CHECK-LABEL: remark: events{{$}}
// CHECK: all-gather step [[UNIT:[0-9]+]] term 0 piece 0 chain 0
// CHECK-NEXT: kernel step [[UNIT]] term 0 piece 1 {{.*}} inputs [] carries []{{$}}
// CHECK: remark: rollout is below the sum of parts
module {
  %a_axis = distributed.LogicalMeshAxes 2 : <2>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  "distributed.DistributedFunction"(%slot_a) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<2xf32>) -> tensor<2xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<2xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_a : !axis.factor_group<2>) : tensor<2xf32> -> tensor<1xf32>
    %1 = distributed.DistributedKernel (%0 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>) {
    ^bb0(%arg1: tensor<2xf32>):
      %t = distributed.Term "sort"(%arg1) roles <([i])->([i]) {i=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<2xf32>) -> tensor<2xf32>
      distributed.DistributedYield (%t : tensor<2xf32>)
    } {distributed.derivation_unit}
    %2 = distributed.CastLocalToGlobal %1 axes (%slot_a : !axis.factor_group<2>) : tensor<1xf32> -> tensor<2xf32>
    distributed.DistributedYield (%2 : tensor<2xf32>)
  }) : (!axis.factor_group<2>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e6, device_mem_bandwidth = 1.0e18}
}

// -----

// sparse_pieces: under a sparse plan, a communicating term's permute waits only on its run piece, and, alone, the events take its price.
// A stencil of 16 on 2 devices whose sparse plan holds the stencil term. Its
// mesh's axis is slow, 1 MB/s, so that one halo permute costs less than
// gathering the data to make the stencil local:
// - a run piece slicing the device's first and last slabs, and the permute
//   carrying both, which waits only on that run;
// - the work that reads no received slab, a piece of its own;
// - the run reading the permute.
// SPARSE: {{.*}}:[[@LINE+6]]:1: remark: events{{$}}
// SPARSE: event [[FIRST:[0-9]+]]: kernel step [[STEP:[0-9]+]] term [[TERM:[0-9]+]] piece 0
// SPARSE-NEXT: event [[RECEIVED:[0-9]+]]: permute step [[STEP]] term [[TERM]] piece 1 chain 0 {{.*}} after [[FIRST]] carries
// SPARSE-NEXT: event [[INDEPENDENT:[0-9]+]]: kernel step [[STEP]] term [[TERM]] piece 2
// SPARSE-NEXT: kernel step [[STEP]] term [[TERM]] piece 3 {{.*}} inputs {{\[}}[[RECEIVED]] [[INDEPENDENT]] [[FIRST]]{{\]}}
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
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e6]}
}

// -----

// communication_pieces: under a sparse plan, a term's communication op is a piece of its own, priced from its summary.
// A test_shift of 4 with its top digit on the mesh digit (test_shift has no
// rules, so its unit has no fixed plan):
// - the slice of the device's last element is a run, and the permute a
//   communication event after it;
// - the slice of its other elements reads no permuted value, a piece of its
//   own;
// - the concatenation is a run reading the permute and that slice.
// The permute crosses the one axis on every device, so it takes the launch
// plus one round: 5000 + 1000 ns.
// SPARSE: {{.*}}:[[@LINE+6]]:1: remark: events{{$}}
// SPARSE: event [[SLICE:[0-9]+]]: kernel step [[STEP:[0-9]+]] term [[TERM:[0-9]+]] piece 0
// SPARSE: event [[PERMUTE:[0-9]+]]: permute step [[STEP]] term [[TERM]] piece 1 chain 0 latency 6000 ns {{.*}} after [[SLICE]] carries
// SPARSE: event [[REST:[0-9]+]]: kernel step [[STEP]] term [[TERM]] piece 2 {{.*}} inputs []
// SPARSE: kernel step [[STEP]] term [[TERM]] piece 3 {{.*}} inputs {{\[}}[[PERMUTE]] [[REST]]{{\]}}
// SPARSE: remark: events match the sum of parts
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
      %t = distributed.Term "test_shift"(%arg1) roles <([i])->([i]) {i=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<4xf32>) -> tensor<4xf32>
      distributed.DistributedYield (%t : tensor<4xf32>)
    } {distributed.derivation_unit}
    %2 = distributed.CastLocalToGlobal %1 axes (%slot_a : !axis.factor_group<4>) : tensor<1xf32> -> tensor<4xf32>
    distributed.DistributedYield (%2 : tensor<4xf32>)
  }) : (!axis.factor_group<4>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}
