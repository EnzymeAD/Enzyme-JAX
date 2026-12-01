// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true" %s -o /dev/null 2>&1 | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true chunk-prices=all" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PRICES
// RUN: enzymexlamlir-opt --split-input-file --mlir-print-op-on-diagnostic=false --verify-each --distributed-print-plan-digits="plan=0 binding=0 events=true chunk-prices=all chunk-overlap=backend" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=BACKEND

// The classes hand-written kernels can be chunked along (`carries`) and,
// under PRICES, one chunk's price along each, with logical axis 0's major
// digit on mesh digit 0 in every case.

// classes_held_swap: a term kernel of a srt_swap of 2 x 4 whose swapped
// dimension (logical axis 0) is held, so its base case all-gathers the
// partner half. Its events are its pieces, which carry nothing: a piece is
// not chunked alone, so no chunk of it is priced.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: event 0: all-gather step 0 piece 0 {{.*}} carries []{{$}}
// CHECK-NEXT: event 1: kernel step 0 piece 1 {{.*}} carries []{{$}}
// CHECK-NEXT: event 2: kernel step 0 piece 2 {{.*}} carries []{{$}}
// PRICES-LABEL: remark: chunk prices
// PRICES-NOT: {{^  event [0-9]+ }}
module {
  %a_axis = distributed.LogicalMeshAxes 2 : <2>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  %b_axis = distributed.LogicalMeshAxes 4 : <4>
  %b = axis.factor %b_axis : !distributed.logical_mesh_axis<4><4, 1>
  %slot_b = axis.product (%b : !axis.axis_factor<!distributed.logical_mesh_axis<4>, 4, 1>)
  "distributed.DistributedFunction"(%slot_a, %slot_b) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, function_type = (tensor<2x4xf32>) -> tensor<2x4xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<2x4xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<4>) : tensor<2x4xf32> -> tensor<1x1xf32>
    %1 = distributed.DistributedKernel (%0 : tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xf32>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<4>) {
    ^bb0(%arg1: tensor<2x4xf32>):
      %t = distributed.Term "srt_swap"(%arg1) roles <([i, j])->([i, j]) {i=2, j=4}> params {descending = true} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<2x4xf32>) -> tensor<2x4xf32>
      distributed.DistributedYield (%t : tensor<2x4xf32>)
    }
    %2 = distributed.CastLocalToGlobal %1 axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<4>) : tensor<1x1xf32> -> tensor<2x4xf32>
    distributed.DistributedYield (%2 : tensor<2x4xf32>)
  }) : (!axis.factor_group<2>, !axis.factor_group<4>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}

// -----

// classes_region_capture: two kernels over logical axis 0, each negating its
// argument. The second also reduces the negation inside a stablehlo.if's
// branch, which captures it; the if's shardings don't describe that read, so
// that kernel carries nothing, while the first carries axis 0's local digit,
// along which only the first is priced.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: event 0: kernel step 0 {{.*}} carries [0@1x4]{{$}}
// CHECK-NEXT: event 1: kernel step 1 {{.*}} carries []{{$}}
// PRICES-LABEL: remark: chunk prices
// PRICES-NEXT: event 0 0@1x4: kernel K 4 query {{[0-9.e+-]+}}{{$}}
// PRICES-NOT: event 1
module {
  %a_axis = distributed.LogicalMeshAxes 8 : <8>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<8><8, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<8>, 8, 1>)
  "distributed.DistributedFunction"(%slot_a) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<8xf32>, tensor<8xf32>) -> (tensor<8xf32>, tensor<f32>), output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<8xf32>, %arg1: tensor<8xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_a : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
    %1 = distributed.DistributedKernel (%0 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<8>) {
    ^bb0(%x: tensor<8xf32>):
      %n = stablehlo.negate %x {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<8xf32>
      distributed.DistributedYield (%n : tensor<8xf32>)
    }
    %2 = distributed.CastLocalToGlobal %1 axes (%slot_a : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
    %3 = distributed.CastGlobalToLocal %arg1 axes (%slot_a : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
    %4 = distributed.DistributedKernel (%3 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<f32>) <[<dim_partitioning_axes = [] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<8>) {
    ^bb0(%x: tensor<8xf32>):
      %n = stablehlo.negate %x {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<8xf32>
      %t = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<true> : tensor<i1>
      %z = stablehlo.constant {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} dense<0.0> : tensor<f32>
      %i = "stablehlo.if"(%t) ({
        %s = stablehlo.reduce(%n init: %z) applies stablehlo.add across dimensions = [0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>, <dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} : (tensor<8xf32>, tensor<f32>) -> tensor<f32>
        stablehlo.return %s : tensor<f32>
      }, {
        stablehlo.return %z : tensor<f32>
      }) {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [] : unreduced_axes = []>]>} : (tensor<i1>) -> tensor<f32>
      distributed.DistributedYield (%i : tensor<f32>)
    }
    distributed.DistributedYield (%2 : tensor<8xf32>, %4 : tensor<f32>)
  }) : (!axis.factor_group<8>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}

// -----

// long_factor_carried_at_largest_count: a negate over logical axis 0 (512),
// its major digit held, on a mesh of 2^25 devices. Its local factor of 256
// would need a chunk mesh of 2^33 devices at its whole extent, past the
// device bound of 2^31 - 1, but at 8 chunks, the largest count, it needs
// 2^28: the factor is carried, and its chunk is queried at 8 chunks, an
// eighth of the negate.
// CHECK-LABEL: remark: events{{$}}
// CHECK-NEXT: event 0: kernel step 0 {{.*}} carries [0@1x256]{{$}}
// PRICES-LABEL: remark: events{{$}}
// PRICES-LABEL: remark: chunk prices
// PRICES-NEXT: event 0 0@1x256: kernel K 8 query {{[0-9.e+-]+}}{{$}}
// PRICES-LABEL: remark: chunk chords
// PRICES-NEXT: event 0 0@1x256: c1 0.682667 K 8 cK 0.0853333 w 0 {{.*}}{{$}}
module {
  %a_axis = distributed.LogicalMeshAxes 512 : <512>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<512><512, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<512>, 512, 1>)
  "distributed.DistributedFunction"(%slot_a) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, function_type = (tensor<512xf32>) -> tensor<512xf32>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<512xf32>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_a : !axis.factor_group<512>) : tensor<512xf32> -> tensor<1xf32>
    %1 = distributed.DistributedKernel (%0 : tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      -> (tensor<1xf32>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<512>) {
    ^bb0(%x: tensor<512xf32>):
      %n = stablehlo.negate %x {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>} : tensor<512xf32>
      distributed.DistributedYield (%n : tensor<512xf32>)
    }
    %2 = distributed.CastLocalToGlobal %1 axes (%slot_a : !axis.factor_group<512>) : tensor<1xf32> -> tensor<512xf32>
    distributed.DistributedYield (%2 : tensor<512xf32>)
  }) : (!axis.factor_group<512>) -> ()
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<16777216, 2>, !distributed.physical_comm_axis<2, 1>]
}

// -----

// chunk_below_share_kept: a term kernel of a twiddle of 2 x 16, logical axis
// 0's major digit (of 16) on the mesh, so its exponent multiplies axis 1's
// coordinate (i, of 2) by axis 0's (j). Chunked in 2 along i, i is a scalar
// on the chunk axis, so the exponent's index decode for it shrinks from
// per-element work to scalar arithmetic: the chunk costs 1948, below half the
// whole's 5116 (2558). The chord uses it as queried, with a negative width.
// Under BACKEND nothing is queried and the far end is the whole's share.
// PRICES-LABEL: remark: chunk chords
// PRICES-NEXT: event 0 1@1x2: c1 5116 K 2 cK 1948 w -0.238468 c(2) 1948{{$}}
// BACKEND: event 0 1@1x2: kernel K 2 not queried{{$}}
// BACKEND: remark: chunk chords
// BACKEND-NEXT: event 0 1@1x2: c1 5116 K 2 cK 2558 w 0 c(2) 2558{{$}}
module {
  %b_axis = distributed.LogicalMeshAxes 16 : <16>
  %b = axis.factor %b_axis : !distributed.logical_mesh_axis<16><16, 1>
  %slot_b = axis.product (%b : !axis.axis_factor<!distributed.logical_mesh_axis<16>, 16, 1>)
  %a_axis = distributed.LogicalMeshAxes 2 : <2>
  %a = axis.factor %a_axis : !distributed.logical_mesh_axis<2><2, 1>
  %slot_a = axis.product (%a : !axis.axis_factor<!distributed.logical_mesh_axis<2>, 2, 1>)
  "distributed.DistributedFunction"(%slot_a, %slot_b) <{argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, function_type = (tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>>, output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, sym_name = "main"}> ({
  ^bb0(%arg0: tensor<2x16xcomplex<f32>>):
    %0 = distributed.CastGlobalToLocal %arg0 axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<16>) : tensor<2x16xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
    %1 = distributed.DistributedKernel (%0 : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
      axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<16>) {
    ^bb0(%arg1: tensor<2x16xcomplex<f32>>):
      %t = distributed.Term "twiddle"(%arg1) roles <([i, j])->([i, j]) {i=2, j=16}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>>
      distributed.DistributedYield (%t : tensor<2x16xcomplex<f32>>)
    }
    %2 = distributed.CastLocalToGlobal %1 axes (%slot_a : !axis.factor_group<2>, %slot_b : !axis.factor_group<16>) : tensor<1x1xcomplex<f32>> -> tensor<2x16xcomplex<f32>>
    distributed.DistributedYield (%2 : tensor<2x16xcomplex<f32>>)
  }) : (!axis.factor_group<2>, !axis.factor_group<16>) -> ()
  distributed.PhysicalMesh @mesh2 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}
}

