// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=true" %s | FileCheck %s --implicit-check-not=distributed.Collective --implicit-check-not=distributed.DistributedKernel

// With per-device-lowering, an edge collective reaches the pipeline's collective
// lowering as the one atomic collective between its two layouts, and ends as
// the StableHLO primitive for that movement, with no distributed op left. The
// inputs are refined-form IR, as for distributed-per-device-lowering.

// A tensor of 8x8 held on both dimensions of an 8x8 mesh gathers its major
// dimension: the collective is an all-gather over the first axis, with
// one group of 8 devices per position on the second.
// CHECK-LABEL: module @all_gather_edge
// CHECK: "stablehlo.all_gather"(%{{.*}}) <{all_gather_dim = 0 : i64, {{.*}}replica_groups = dense<{{\[\[}}0, 8, 16, 24, 32, 40, 48, 56],
// CHECK-SAME: (tensor<1xf32>) -> tensor<8xf32>
module @all_gather_edge {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 8>, !distributed.physical_comm_axis<8, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 8>, !distributed.physical_comm_axis<8, 1>
  %local = distributed.DeviceLocalAxis 8 : !distributed.device_local_axis<8>
  %major = axis.factor %p#0 : !distributed.physical_comm_axis<8, 8> <8, 1>
  %minor = axis.factor %p#1 : !distributed.physical_comm_axis<8, 1> <8, 1>
  %gathered = axis.factor %local : !distributed.device_local_axis<8> <8, 1>
  %major_group = axis.product (%major : !axis.axis_factor<!distributed.physical_comm_axis<8, 8>, 8, 1>)
  %minor_group = axis.product (%minor : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %gathered_group = axis.product (%gathered : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_in = axis.product (%major : !axis.axis_factor<!distributed.physical_comm_axis<8, 8>, 8, 1>, %minor : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %mesh_out = axis.product (%gathered : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>, %minor : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %lhs = axis.product (%major : !axis.axis_factor<!distributed.physical_comm_axis<8, 8>, 8, 1>, %minor : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %rhs = axis.product (%gathered : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>, %minor : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<64>] [!axis.factor_group<64>]
  %global = stablehlo.constant dense<1.0> : tensor<8x8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%major_group : !axis.factor_group<8>, %minor_group : !axis.factor_group<8>) : tensor<8x8xf32> -> tensor<1x1xf32>
  %h = distributed.Collective %in : tensor<1x1xf32> on %mesh_in : <64> to tensor<1x1xf32> on %mesh_out : <64> reduces () maps %map : !axis.map
  %out = distributed.Await %h : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %result = distributed.CastLocalToGlobal %out axes (%gathered_group : !axis.factor_group<8>, %minor_group : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<8x8xf32>
}

// -----

// A tensor of 4x8 held on its first dimension by an axis of 4 moves to being
// held on its second: every device sends a quarter of its elements to each
// device, an all-to-all, with the dimension that gets gathered concatenated.
// CHECK-LABEL: module @all_to_all_edge
// CHECK: "stablehlo.all_to_all"(%{{.*}}) <{{.*}}concat_dimension = 0 : i64, replica_groups = dense<{{\[\[}}0, 1, 2, 3]]> : tensor<1x4xi64>, split_count = 4 : i64, split_dimension = 1 : i64}>
// CHECK-SAME: (tensor<1x4x2xf32>) -> tensor<4x1x2xf32>
module @all_to_all_edge {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p0 : !distributed.physical_comm_axis<4, 1> <4, 1>
  %held = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<1x8xf32> 1
  %tile_in_high = axis.factor %tile_in : !axis.shape_axis<tensor<1x8xf32>, 1> <4, 2>
  %tile_in_low = axis.factor %tile_in : !axis.shape_axis<tensor<1x8xf32>, 1> <2, 1>
  %tile_out0 = axis.getaxis tensor<4x2xf32> 0
  %tile_out0_f = axis.factor %tile_out0 : !axis.shape_axis<tensor<4x2xf32>, 0> <4, 1>
  %tile_out1 = axis.getaxis tensor<4x2xf32> 1
  %tile_out1_f = axis.factor %tile_out1 : !axis.shape_axis<tensor<4x2xf32>, 1> <2, 1>
  %lhs0 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %lhs1 = axis.product (%tile_in_high : !axis.axis_factor<!axis.shape_axis<tensor<1x8xf32>, 1>, 4, 2>)
  %lhs2 = axis.product (%tile_in_low : !axis.axis_factor<!axis.shape_axis<tensor<1x8xf32>, 1>, 2, 1>)
  %rhs0 = axis.product (%tile_out0_f : !axis.axis_factor<!axis.shape_axis<tensor<4x2xf32>, 0>, 4, 1>)
  %rhs1 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %rhs2 = axis.product (%tile_out1_f : !axis.axis_factor<!axis.shape_axis<tensor<4x2xf32>, 1>, 2, 1>)
  %map = axis.map %lhs0, %lhs1, %lhs2 to %rhs0, %rhs1, %rhs2 : [!axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<2>] [!axis.factor_group<4>, !axis.factor_group<4>, !axis.factor_group<2>]
  %global = stablehlo.constant dense<1.0> : tensor<4x8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%held : !axis.factor_group<4>, %none : !axis.factor_group<1>) : tensor<4x8xf32> -> tensor<1x8xf32>
  %h = distributed.Collective %in : tensor<1x8xf32> on %held : <4> to tensor<4x2xf32> on %held : <4> reduces () maps %map : !axis.map
  %out = distributed.Await %h : <tensor<4x2xf32>> -> tensor<4x2xf32>
  %result = distributed.CastLocalToGlobal %out axes (%none : !axis.factor_group<1>, %held : !axis.factor_group<4>) : tensor<4x2xf32> -> tensor<4x8xf32>
}

// -----

// A maximum over an axis of 16 that the tensor isn't held on, with its result
// replicated over it, ends as an all-reduce that keeps the maximum body.
// CHECK-LABEL: module @reduction_edge
// CHECK: "stablehlo.all_reduce"(%{{.*}}) <{{.*}}> ({
// CHECK: stablehlo.maximum
// CHECK: (tensor<1xf32>) -> tensor<1xf32>
module @reduction_edge {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 16>, !distributed.physical_comm_axis<16, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 16>, !distributed.physical_comm_axis<16, 1>
  %f8 = axis.factor %p#0 : !distributed.physical_comm_axis<8, 16> <8, 1>
  %f16 = axis.factor %p#1 : !distributed.physical_comm_axis<16, 1> <16, 1>
  %held = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<8, 16>, 8, 1>)
  %mesh_in = axis.product (%f8 : !axis.axis_factor<!distributed.physical_comm_axis<8, 16>, 8, 1>, %f16 : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 16, 1>)
  %reduced = axis.product (%f16 : !axis.axis_factor<!distributed.physical_comm_axis<16, 1>, 16, 1>)
  %map = axis.map %held to %held : [!axis.factor_group<8>] [!axis.factor_group<8>]
  %global = stablehlo.constant dense<1.0> : tensor<8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%held : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
  %h = distributed.Collective %in : tensor<1xf32> on %mesh_in : <128> to tensor<1xf32> on %held : <8> reduces (%reduced : !axis.factor_group<16>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.maximum %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<1xf32>> -> tensor<1xf32>
  %result = distributed.CastLocalToGlobal %out axes (%held : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
}

// -----

// A reduction over a physical digit whose output holds that digit is a
// reduce-scatter that keeps its body, over one group of the 4 devices.
// CHECK-LABEL: module @reduce_scatter_edge
// CHECK: "stablehlo.reduce_scatter"(%{{.*}}) <{{.*}}replica_groups = dense<{{\[\[}}0, 1, 2, 3]]> : tensor<1x4xi64>, scatter_dimension = 0 : i64{{.*}}> ({
// CHECK: stablehlo.add
// CHECK: (tensor<4x2xf32>) -> tensor<1x2xf32>
module @reduce_scatter_edge {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p : !distributed.physical_comm_axis<4, 1> <4, 1>
  %held = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<8xf32> 0
  %tile_out = axis.getaxis tensor<2xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %lhs = axis.product (%lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %rhs = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>, %rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<8>] [!axis.factor_group<8>]
  %global = stablehlo.constant dense<1.0> : tensor<8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%none : !axis.factor_group<1>) : tensor<8xf32> -> tensor<8xf32>
  %h = distributed.Collective %in : tensor<8xf32> on %held : <4> to tensor<2xf32> on %held : <4> reduces (%held : !axis.factor_group<4>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<2xf32>> -> tensor<2xf32>
  %result = distributed.CastLocalToGlobal %out axes (%held : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
}
