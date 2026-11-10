// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-op-assignments %s 2>&1 >/dev/null | FileCheck %s

// distributed-print-op-assignments reads a collective's input and output layout
// from the partitioning anchors around it: the op that produces its operand and
// the ops that consume its result. Each dimension's digits are the factors of
// its group, then a remainder digit of the local extent (dropped when it is 1).
// The two layouts are reported as the one input and the one output of an
// assignment, with the mesh digits the collective reduces over.
//
// The test IR is MaterializeDistributedCollectives output, with logical axes
// bound to physical ones and trimmed to a collective and its anchors.

// An all-gather of a tensor of 8x8 held on both dimensions (local 1x1): the
// output gathers the major dimension, which becomes device-local. With the
// remainders dropped, the digits alone don't say which dimension each belongs
// to; the anchors' per-dimension groups do.
// CHECK-LABEL: remark: collective assignment
// CHECK-SAME: digits = [array<i64: 0, 1, 8>, array<i64: 1, 1, 8>]
// CHECK-SAME: inputs = [{dims = [array<i64: 8>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64: 1, 0>], local = [array<i64>, array<i64>]}]
// CHECK-SAME: outputs = [{dims = [array<i64: 8>, array<i64: 8>], layout = [array<i64>, array<i64: 1, 0>], local = [array<i64: 0, 0>, array<i64>]}]
// CHECK-SAME: reduced []
module @all_gather_non_minor_dimension {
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

// A slice: the minor dimension is device-local in the input and held in the
// output.
// CHECK-LABEL: remark: collective assignment
// CHECK-SAME: inputs = [{dims = [array<i64: 8>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>], local = [array<i64>, array<i64: 1, 0>]}]
// CHECK-SAME: outputs = [{dims = [array<i64: 8>, array<i64: 8>], layout = [array<i64: 0, 0>, array<i64: 1, 0>], local = [array<i64>, array<i64>]}]
// CHECK-SAME: reduced []
module @slice_minor_dimension {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<8, 8>, !distributed.physical_comm_axis<8, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<8, 8>, !distributed.physical_comm_axis<8, 1>
  %local = distributed.DeviceLocalAxis 8 : !distributed.device_local_axis<8>
  %major = axis.factor %p#0 : !distributed.physical_comm_axis<8, 8> <8, 1>
  %minor = axis.factor %p#1 : !distributed.physical_comm_axis<8, 1> <8, 1>
  %sliced = axis.factor %local : !distributed.device_local_axis<8> <8, 1>
  %major_group = axis.product (%major : !axis.axis_factor<!distributed.physical_comm_axis<8, 8>, 8, 1>)
  %minor_group = axis.product (%minor : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %sliced_group = axis.product (%sliced : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_in = axis.product (%major : !axis.axis_factor<!distributed.physical_comm_axis<8, 8>, 8, 1>, %sliced : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %mesh_out = axis.product (%major : !axis.axis_factor<!distributed.physical_comm_axis<8, 8>, 8, 1>, %minor : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %lhs = axis.product (%major : !axis.axis_factor<!distributed.physical_comm_axis<8, 8>, 8, 1>, %sliced : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %rhs = axis.product (%major : !axis.axis_factor<!distributed.physical_comm_axis<8, 8>, 8, 1>, %minor : !axis.axis_factor<!distributed.physical_comm_axis<8, 1>, 8, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<64>] [!axis.factor_group<64>]
  %global = stablehlo.constant dense<1.0> : tensor<8x8xf32>
  %in = distributed.CastGlobalToLocal %global axes (%major_group : !axis.factor_group<8>, %sliced_group : !axis.factor_group<8>) : tensor<8x8xf32> -> tensor<1x1xf32>
  %h = distributed.Collective %in : tensor<1x1xf32> on %mesh_in : <64> to tensor<1x1xf32> on %mesh_out : <64> reduces () maps %map : !axis.map
  %out = distributed.Await %h : <tensor<1x1xf32>> -> tensor<1x1xf32>
  %result = distributed.CastLocalToGlobal %out axes (%major_group : !axis.factor_group<8>, %minor_group : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<8x8xf32>
}

// -----

// A reduction (the first half of a reduce-scatter): the input is held on the
// physical digit of 8 and holds partial sums over the digit of 16, which is
// listed as reduced. Neither layout holds it.
// CHECK-LABEL: remark: collective assignment
// CHECK-SAME: digits = [array<i64: 0, 1, 8>, array<i64: 1, 1, 16>]
// CHECK-SAME: inputs = [{dims = [array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>], local = [array<i64>]}]
// CHECK-SAME: outputs = [{dims = [array<i64: 8>], layout = [array<i64: 0, 0>, array<i64>], local = [array<i64>]}]
// CHECK-SAME: reduced [1]
module @reduce_over_digit {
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

// AnchorPartitioning ops declare the layout the same way casts do, on the
// collective's operand and on its result.
// CHECK-LABEL: remark: collective assignment
// CHECK-SAME: inputs = [{dims = [array<i64: 4, 2>], layout = [array<i64: 0, 0>], local = [array<i64: 0, 1>]}]
// CHECK-SAME: outputs = [{dims = [array<i64: 8>], layout = [array<i64>], local = [array<i64: 0, 0>]}]
module @anchor_neighbours {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p : !distributed.physical_comm_axis<4, 1> <4, 1>
  %group = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<2xf32> 0
  %tile_out = axis.getaxis tensor<8xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<8xf32>, 0> <8, 1>
  %lhs = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %rhs = axis.product (%rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<8xf32>, 0>, 8, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<8>] [!axis.factor_group<8>]
  %local = tensor.empty() : tensor<2xf32>
  %in = distributed.AnchorPartitioning %local axes (%group : !axis.factor_group<4>) : tensor<2xf32>
  %h = distributed.Collective %in : tensor<2xf32> on %group : <4> to tensor<8xf32> on %none : <1> reduces () maps %map : !axis.map
  %out = distributed.Await %h : <tensor<8xf32>> -> tensor<8xf32>
  %result = distributed.AnchorPartitioning %out axes (%none : !axis.factor_group<1>) : tensor<8xf32>
}

// -----

// A reduction over a device-local factor records no mesh digit, since the
// kernel that produced the operand has already reduced over it.
// CHECK-LABEL: remark: collective assignment
// CHECK-SAME: reduced []
module @reduce_over_device_local_factor {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<2xf32> 0
  %tile_out = axis.getaxis tensor<4xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %rhs = axis.product (%rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<4>] [!axis.factor_group<4>]
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %fl = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %local_group = axis.product (%fl : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %mesh_in = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %fl : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %local = stablehlo.constant dense<1.0> : tensor<2xf32>
  %in = distributed.DistributedKernel (%local : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%group : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4xf32>):
    distributed.DistributedYield (%arg0 : tensor<4xf32>)
  }
  %h = distributed.Collective %in : tensor<2xf32> on %mesh_in : <4> to tensor<4xf32> on %none : <1> reduces (%local_group : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<4xf32>> -> tensor<4xf32>
  %result = distributed.CastLocalToGlobal %out axes (%none : !axis.factor_group<1>) : tensor<4xf32> -> tensor<4xf32>
}

// -----

// A reduction over a device-local factor behind an identity cast records no
// mesh digit: the cast only restates the layout, so the kernel that reduced it
// is still the producer.
// CHECK-LABEL: remark: collective assignment
// CHECK-SAME: reduced []
module @reduce_over_device_local_factor_behind_identity_cast {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f2 = axis.factor %p : !distributed.physical_comm_axis<2, 1> <2, 1>
  %group = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %none = axis.product ()
  %tile_in = axis.getaxis tensor<2xf32> 0
  %tile_out = axis.getaxis tensor<4xf32> 0
  %lhs_tile = axis.factor %tile_in : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %rhs_tile = axis.factor %tile_out : !axis.shape_axis<tensor<4xf32>, 0> <4, 1>
  %lhs = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %lhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %rhs = axis.product (%rhs_tile : !axis.axis_factor<!axis.shape_axis<tensor<4xf32>, 0>, 4, 1>)
  %map = axis.map %lhs to %rhs : [!axis.factor_group<4>] [!axis.factor_group<4>]
  %local_axis = distributed.DeviceLocalAxis 2 : !distributed.device_local_axis<2>
  %fl = axis.factor %local_axis : !distributed.device_local_axis<2> <2, 1>
  %local_group = axis.product (%fl : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %mesh_in = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>, %fl : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %local = stablehlo.constant dense<1.0> : tensor<2xf32>
  %in = distributed.DistributedKernel (%local : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%group : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4xf32>):
    distributed.DistributedYield (%arg0 : tensor<4xf32>)
  }
  %unit = distributed.CastGlobalToLocal %in axes (%none : !axis.factor_group<1>) : tensor<2xf32> -> tensor<2xf32>
  %h = distributed.Collective %unit : tensor<2xf32> on %mesh_in : <4> to tensor<4xf32> on %none : <1> reduces (%local_group : !axis.factor_group<2>) maps %map : !axis.map {
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }
  %out = distributed.Await %h : <tensor<4xf32>> -> tensor<4xf32>
  %result = distributed.CastLocalToGlobal %out axes (%none : !axis.factor_group<1>) : tensor<4xf32> -> tensor<4xf32>
}

// -----

// The producer may be a kernel, and the consumers (a cast and a kernel) may
// spell the same layout with different factors: the physical digit of 4 is
// one factor on the cast and two on the kernel's slots. The layouts agree. The
// kernels' own assignments are reported too.
// CHECK-LABEL: remark: kernel assignment
// CHECK: remark: collective assignment
// CHECK-SAME: digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>]
// CHECK-SAME: inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>], local = [array<i64: 0, 2>]}]
// CHECK-SAME: outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64: 0, 0>, array<i64: 0, 1>], local = [array<i64: 0, 2>]}]
// CHECK: remark: kernel assignment
// CHECK-SAME: digits = [array<i64: 0, 2, 2>, array<i64: 0, 1, 2>]
module @kernel_producer_and_consumers {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  %p = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<4, 1>
  %f4 = axis.factor %p : !distributed.physical_comm_axis<4, 1> <4, 1>
  %fa = axis.factor %p : !distributed.physical_comm_axis<4, 1> <2, 2>
  %fb = axis.factor %p : !distributed.physical_comm_axis<4, 1> <2, 1>
  %group = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>)
  %ga = axis.product (%fa : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 2>)
  %gb = axis.product (%fb : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 2, 1>)
  %none = axis.product ()
  %tile = axis.getaxis tensor<2xf32> 0
  %tf = axis.factor %tile : !axis.shape_axis<tensor<2xf32>, 0> <2, 1>
  %side = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<4, 1>, 4, 1>, %tf : !axis.axis_factor<!axis.shape_axis<tensor<2xf32>, 0>, 2, 1>)
  %map = axis.map %side to %side : [!axis.factor_group<8>] [!axis.factor_group<8>]
  %c = stablehlo.constant dense<1.0> : tensor<2xf32>
  %k = distributed.DistributedKernel (%c : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    axes (%group : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8xf32>):
    distributed.DistributedYield (%arg0 : tensor<8xf32>)
  }
  %h = distributed.Collective %k : tensor<2xf32> on %group : <4> to tensor<2xf32> on %group : <4> reduces () maps %map : !axis.map
  %out = distributed.Await %h : <tensor<2xf32>> -> tensor<2xf32>
  %r1 = distributed.CastLocalToGlobal %out axes (%group : !axis.factor_group<4>) : tensor<2xf32> -> tensor<8xf32>
  %k2 = distributed.DistributedKernel (%out : tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<2xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%ga : !axis.factor_group<2>, %gb : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<8xf32>):
    distributed.DistributedYield (%arg0 : tensor<8xf32>)
  }
}
