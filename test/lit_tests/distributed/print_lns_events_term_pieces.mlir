// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true rollout=true unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true rollout=true unit-plans=sparse" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SPARSE
// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0 unbound-events=true unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNBOUND

// Units whose plan holds a digit their kind term communicates over, and term
// kernels whose term communicates: the term's events are its pieces. The unit
// sort cases run under fixed plans, the unit stencil and test_shift cases
// under sparse plans (SPARSE), and one term kernel case unbound (UNBOUND).

// pieces_alone: a communicating term's pieces follow their reads and, alone, add up to its price.
// A sort of 4 with its top digit on the mesh digit, whose plan swaps over the
// held digit. The swap's pieces are its kernel's:
// - the glue before the swap, a reshape that can't fold into a run since the
//   swap starts with its gather, is a kernel piece of its own, which waits on
//   the term before;
// - the swap's all-gather waits on that piece (`after` its index);
// - the parity of the device's coordinate, a piece of its own, reads nothing;
// - the kernel keeping one of the gathered pair reads a communication event,
//   the gather's last step, and the parity;
// - the pieces carry nothing.
// The events' own times add up to the term's price; the rollout's time is
// left unchecked, since the parity overlaps the gather.
// CHECK-LABEL: remark: events{{$}}
// CHECK: event [[GLUE:[0-9]+]]: kernel step [[STEP:[0-9]+]] term [[SWAP:[0-9]+]] piece 0 {{.*}} inputs {{\[}}{{[0-9]+}}{{\]}} carries []{{$}}
// CHECK-NEXT: all-gather step [[STEP]] term [[SWAP]] piece 1 chain 0 {{.*}} after [[GLUE]] carries []{{$}}
// CHECK: event [[PARITY:[0-9]+]]: kernel step [[STEP]] term [[SWAP]] piece 2 {{.*}} inputs [] carries []{{$}}
// CHECK: kernel step [[STEP]] term [[SWAP]] piece 3 {{.*}} inputs {{\[}}[[READ:[0-9]+]] [[PARITY]]{{\]}} carries []{{$}}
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

// sparse_pieces: under a sparse plan, a communicating term's pieces wait only on what they read, and, alone, the events take its price.
// A stencil of 16 on 2 devices whose sparse plan holds the stencil term, its
// data and filter made by two kernels. Its mesh's axis is slow, 1 MB/s, so
// that one halo permute costs less than gathering the data to make the
// stencil local:
// - a run piece slicing the device's first and last slabs, which waits on
//   the data's kernel alone, and the permute carrying both, which waits only
//   on that run;
// - the work that reads no received slab, a piece of its own, which waits on
//   the filter's kernel alone;
// - the run reading the permute.
// SPARSE: {{.*}}:[[@LINE+8]]:1: remark: events{{$}}
// SPARSE-NEXT: event [[DATA:[0-9]+]]: kernel step {{[0-9]+}} seconds
// SPARSE-NEXT: event [[FILTER:[0-9]+]]: kernel step {{[0-9]+}} seconds
// SPARSE-NEXT: event [[FIRST:[0-9]+]]: kernel step [[STEP:[0-9]+]] term [[TERM:[0-9]+]] piece 0 {{.*}} inputs {{\[}}[[DATA]]{{\]}}
// SPARSE-NEXT: event [[RECEIVED:[0-9]+]]: permute step [[STEP]] term [[TERM]] piece 1 chain 0 {{.*}} after [[FIRST]] carries
// SPARSE-NEXT: event [[INDEPENDENT:[0-9]+]]: kernel step [[STEP]] term [[TERM]] piece 2 {{.*}} inputs {{\[}}[[FILTER]]{{\]}}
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

// -----

// term_kernel_pieces: a communicating term kernel outside any unit enters the events as its pieces, as a unit's term does.
// A test_shift of 4 with its top digit on the mesh digit:
// - the slice of the device's last element is a run, and the permute a
//   communication event after it;
// - the slice of its other elements reads no permuted value, a piece of its
//   own;
// - the concatenation is a run reading the permute and that slice.
// No event names a term, and alone the events take the kernel's price.
// UNBOUND shares the permute's one round and its bytes to the group holding
// the mesh digit it crosses.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: event [[SLICE:[0-9]+]]: kernel step [[STEP:[0-9]+]] piece 0 seconds
// CHECK-NEXT: event [[PERMUTE:[0-9]+]]: permute step [[STEP]] piece 1 chain 0 {{.*}} after [[SLICE]] carries
// CHECK-NEXT: event [[REST:[0-9]+]]: kernel step [[STEP]] piece 2 {{.*}} inputs []
// CHECK-NEXT: kernel step [[STEP]] piece 3 {{.*}} inputs {{\[}}[[PERMUTE]] [[REST]]{{\]}}
// CHECK: remark: events match the sum of parts
// UNBOUND: {{.*}}:[[@LINE+3]]:1: remark: unbound events
// UNBOUND: permute step {{[0-9]+}} piece 1 chain 0
// UNBOUND-NEXT: shares [0: 1 rounds 4 B]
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
    }
    %2 = distributed.CastLocalToGlobal %1 axes (%slot_a : !axis.factor_group<4>) : tensor<1xf32> -> tensor<4xf32>
    distributed.DistributedYield (%2 : tensor<4xf32>)
  }) : (!axis.factor_group<4>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}

// -----

// term_kernel_passthrough_result: a term kernel result that passes a program input through has no event.
// term_kernel_pieces' test_shift also yielding its own argument, which reads
// the program's input: the end waits on the concatenation alone, since the
// passed-through result is made by no event.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: kernel step [[STEP:[0-9]+]] piece 0
// CHECK-NEXT: permute step [[STEP]] piece 1
// CHECK-NEXT: kernel step [[STEP]] piece 2
// CHECK-NEXT: event [[LAST:[0-9]+]]: kernel step [[STEP]] piece 3
// CHECK-NEXT: kernel step {{[0-9]+}} seconds 0 bytes 0 inputs {{\[}}[[LAST]]{{\]}}
// CHECK: remark: events match the sum of parts
module {
  %a_axis = distributed.LogicalMeshAxes 4 : <4>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<4><4, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  "distributed.DistributedFunction"(%slot_a) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<4xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_a : !axis.factor_group<4>) : tensor<4xf32> -> tensor<1xf32>
    %1:2 = distributed.DistributedKernel (%0 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>, tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<4>) {
    ^bb0(%arg1: tensor<4xf32>):
      %t = distributed.Term "test_shift"(%arg1) roles <([i])->([i]) {i=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : (tensor<4xf32>) -> tensor<4xf32>
      distributed.DistributedYield (%t : tensor<4xf32>, %arg1 : tensor<4xf32>)
    }
    %2 = distributed.CastLocalToGlobal %1#0 axes (%slot_a : !axis.factor_group<4>) : tensor<1xf32> -> tensor<4xf32>
    %3 = distributed.CastLocalToGlobal %1#1 axes (%slot_a : !axis.factor_group<4>) : tensor<1xf32> -> tensor<4xf32>
    distributed.DistributedYield (%2 : tensor<4xf32>, %3 : tensor<4xf32>)
  }) : (!axis.factor_group<4>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}

// -----

// term_kernel_operand_reads: a term kernel's piece waits only on the operands it reads.
// sparse_pieces' stencil of 16 on 2 devices outside any unit, its data and
// filter made by two kernels: the run slicing the halo slabs waits on the
// data's producer alone, and the work that reads no received slab on the
// filter's alone, as a sparse unit's pieces do (sparse_pieces).
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: event [[DATA:[0-9]+]]: kernel step {{[0-9]+}} seconds
// CHECK-NEXT: event [[FILTER:[0-9]+]]: kernel step {{[0-9]+}} seconds
// CHECK-NEXT: event [[SLABS:[0-9]+]]: kernel step [[STEP:[0-9]+]] piece 0 {{.*}} inputs {{\[}}[[DATA]]{{\]}}
// CHECK-NEXT: permute step [[STEP]] piece 1 chain 0 {{.*}} after [[SLABS]] carries
// CHECK-NEXT: kernel step [[STEP]] piece 2 {{.*}} inputs {{\[}}[[FILTER]]{{\]}}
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
    }
    %5 = distributed.CastLocalToGlobal %4 axes (%slot_a : !axis.factor_group<2>) : tensor<8xf32> -> tensor<16xf32>
    distributed.DistributedYield (%5 : tensor<16xf32>)
  }) : (!axis.factor_group<2>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e6]}
}

// -----

// term_kernel_unfolded_glue: glue that doesn't fold is a piece of its own, and each kernel result is read after its own output's events.
// A stencil of 16 x 2 held along its 16 whose filter is reshaped twice before
// it. The term's first run doesn't read the filter, so the reshapes are a glue
// kernel of their own, the first event; the term's piece reading the filter
// waits on it. The kernel yields the term's result and its transpose, so the
// transpose doesn't fold and is the last event. The end reads that event and
// the term's last run, one per result.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: event [[GLUE:[0-9]+]]: kernel step [[STEP:[0-9]+]] piece 0 {{.*}} inputs []
// CHECK-NEXT: event [[SLABS:[0-9]+]]: kernel step [[STEP]] piece 1
// CHECK-NEXT: event [[RECEIVED:[0-9]+]]: permute step [[STEP]] piece 2 chain 0 {{.*}} after [[SLABS]] carries
// CHECK-NEXT: event [[INDEPENDENT:[0-9]+]]: kernel step [[STEP]] piece 3 {{.*}} inputs {{\[}}[[GLUE]]{{\]}}
// CHECK-NEXT: event [[LAST:[0-9]+]]: kernel step [[STEP]] piece 4 {{.*}} inputs {{\[}}[[RECEIVED]] [[INDEPENDENT]] [[SLABS]]{{\]}}
// CHECK-NEXT: event [[AFTER:[0-9]+]]: kernel step [[STEP]] piece 5 {{.*}} inputs {{\[}}[[LAST]]{{\]}}
// CHECK-NEXT: kernel step {{[0-9]+}} seconds 0 bytes 0 inputs {{\[}}[[AFTER]] [[LAST]]{{\]}}
// CHECK: remark: events match the sum of parts
module {
  %a_axis = distributed.LogicalMeshAxes 16 : <16>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<16><16, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<16>, 16, 1>)
  %b_axis = distributed.LogicalMeshAxes 2 : <2>
  %b = axis.factor %b_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_b = axis.product (%b : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  "distributed.DistributedFunction"(%slot_b, %slot_a) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, function_type = (tensor<2x16xf32>, tensor<3xf32>) -> (tensor<2x16xf32>, tensor<16x2xf32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<2x16xf32>, %arg1: tensor<3xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_b : !axis.factor_group<2>, %slot_a : !axis.factor_group<16>) : tensor<2x16xf32> -> tensor<1x1xf32>
    %1:2 = distributed.DistributedKernel (%0 : tensor<1x1xf32>, %arg1 : tensor<3xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>, tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>
      axes (%slot_b : !axis.factor_group<2>, %slot_a : !axis.factor_group<16>) {
    ^bb0(%x: tensor<2x16xf32>, %w: tensor<3xf32>):
      %t0 = stablehlo.transpose %x, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>} : (tensor<2x16xf32>) -> tensor<16x2xf32>
      %row = stablehlo.reshape %w {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>} : (tensor<3xf32>) -> tensor<1x3xf32>
      %n = stablehlo.reshape %row {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], []] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[]] : unreduced_axes = []>]>} : (tensor<1x3xf32>) -> tensor<3xf32>
      %s = distributed.Term "stencil"(%t0, %n) roles <([i, j], [k])->([i, j]) {i=16, j=2, k=3}> params {radius = 1, steps = 2} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>} : (tensor<16x2xf32>, tensor<3xf32>) -> tensor<16x2xf32>
      %t1 = stablehlo.transpose %s, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<16x2xf32>) -> tensor<2x16xf32>
      distributed.DistributedYield (%t1 : tensor<2x16xf32>, %s : tensor<16x2xf32>)
    }
    %2 = distributed.CastLocalToGlobal %1#0 axes (%slot_b : !axis.factor_group<2>, %slot_a : !axis.factor_group<16>) : tensor<1x1xf32> -> tensor<2x16xf32>
    %3 = distributed.CastLocalToGlobal %1#1 axes (%slot_a : !axis.factor_group<16>, %slot_b : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<16x2xf32>
    distributed.DistributedYield (%2 : tensor<2x16xf32>, %3 : tensor<16x2xf32>)
  }) : (!axis.factor_group<2>, !axis.factor_group<16>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}

// -----

// term_kernel_folded_glue: glue that folds into the term's runs has no event.
// A stencil of 16 x 2 held along its 16, transposed before and after it: both
// transposes fold into the term's runs, so the events are the term's four
// pieces, then the end.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: kernel step [[STEP:[0-9]+]] piece 0
// CHECK-NEXT: permute step [[STEP]] piece 1
// CHECK-NEXT: kernel step [[STEP]] piece 2
// CHECK-NEXT: kernel step [[STEP]] piece 3
// CHECK-NEXT: kernel step {{[0-9]+}} seconds 0 bytes 0
// CHECK: remark: events match the sum of parts
module {
  %a_axis = distributed.LogicalMeshAxes 16 : <16>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<16><16, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<16>, 16, 1>)
  %b_axis = distributed.LogicalMeshAxes 2 : <2>
  %b = axis.factor %b_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_b = axis.product (%b : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  "distributed.DistributedFunction"(%slot_b, %slot_a) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, function_type = (tensor<2x16xf32>, tensor<3xf32>) -> tensor<2x16xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<2x16xf32>, %arg1: tensor<3xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_b : !axis.factor_group<2>, %slot_a : !axis.factor_group<16>) : tensor<2x16xf32> -> tensor<1x1xf32>
    %1 = distributed.DistributedKernel (%0 : tensor<1x1xf32>, %arg1 : tensor<3xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%slot_b : !axis.factor_group<2>, %slot_a : !axis.factor_group<16>) {
    ^bb0(%x: tensor<2x16xf32>, %w: tensor<3xf32>):
      %t0 = stablehlo.transpose %x, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>} : (tensor<2x16xf32>) -> tensor<16x2xf32>
      %s = distributed.Term "stencil"(%t0, %w) roles <([i, j], [k])->([i, j]) {i=16, j=2, k=3}> params {radius = 1, steps = 2} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>} : (tensor<16x2xf32>, tensor<3xf32>) -> tensor<16x2xf32>
      %t1 = stablehlo.transpose %s, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<16x2xf32>) -> tensor<2x16xf32>
      distributed.DistributedYield (%t1 : tensor<2x16xf32>)
    }
    %2 = distributed.CastLocalToGlobal %1 axes (%slot_b : !axis.factor_group<2>, %slot_a : !axis.factor_group<16>) : tensor<1x1xf32> -> tensor<2x16xf32>
    distributed.DistributedYield (%2 : tensor<2x16xf32>)
  }) : (!axis.factor_group<2>, !axis.factor_group<16>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}

// -----

// negative_local_term_kernel: a term kernel whose term doesn't communicate is one kernel event.
// The folded-glue stencil with its batch dimension on the mesh digit instead:
// the stencil is local, so its kernel is one event, then the end.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: event [[KERNEL:[0-9]+]]: kernel step {{[0-9]+}} seconds {{.*}} carries
// CHECK-NEXT: kernel step {{[0-9]+}} seconds 0 bytes 0 inputs {{\[}}[[KERNEL]]{{\]}}
module {
  %b_axis = distributed.LogicalMeshAxes 2 : <2>
  %b = axis.factor %b_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_b = axis.product (%b : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %a_axis = distributed.LogicalMeshAxes 16 : <16>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<16><16, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<16>, 16, 1>)
  "distributed.DistributedFunction"(%slot_b, %slot_a) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, function_type = (tensor<2x16xf32>, tensor<3xf32>) -> tensor<2x16xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<2x16xf32>, %arg1: tensor<3xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_b : !axis.factor_group<2>, %slot_a : !axis.factor_group<16>) : tensor<2x16xf32> -> tensor<1x1xf32>
    %1 = distributed.DistributedKernel (%0 : tensor<1x1xf32>, %arg1 : tensor<3xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%slot_b : !axis.factor_group<2>, %slot_a : !axis.factor_group<16>) {
    ^bb0(%x: tensor<2x16xf32>, %w: tensor<3xf32>):
      %t0 = stablehlo.transpose %x, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>} : (tensor<2x16xf32>) -> tensor<16x2xf32>
      %s = distributed.Term "stencil"(%t0, %w) roles <([i, j], [k])->([i, j]) {i=16, j=2, k=3}> params {radius = 1, steps = 2} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>} : (tensor<16x2xf32>, tensor<3xf32>) -> tensor<16x2xf32>
      %t1 = stablehlo.transpose %s, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<16x2xf32>) -> tensor<2x16xf32>
      distributed.DistributedYield (%t1 : tensor<2x16xf32>)
    }
    %2 = distributed.CastLocalToGlobal %1 axes (%slot_b : !axis.factor_group<2>, %slot_a : !axis.factor_group<16>) : tensor<1x1xf32> -> tensor<2x16xf32>
    distributed.DistributedYield (%2 : tensor<2x16xf32>)
  }) : (!axis.factor_group<2>, !axis.factor_group<16>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}
