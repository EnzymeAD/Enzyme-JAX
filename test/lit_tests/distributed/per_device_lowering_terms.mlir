// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering %s | FileCheck %s

// distributed-per-device-lowering lowers a program-form distributed.Term
// through its kind's base case, in a manual computation, like a recognized
// fft. A term's roles list every dimension of its tensors, its batch as
// both-sided axes after its role dimensions.

// A batched dft term: the transformed dimension is device-local and the batch
// is held by the physical axis of 2. The base case squeezes the device's batch
// of one away before the fft.
// CHECK-LABEL: module @dft_term
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<8x1xcomplex<f32>>)
// CHECK-NOT: distributed.Term
// CHECK: stablehlo.fft %{{.*}}, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
// CHECK: distributed.DistributedYield (%{{.*}} : tensor<8x1xcomplex<f32>>)
module @dft_term {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %batch = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %in = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l2 = distributed.DeviceLocalAxis 8 : <8>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<8><8, 1>
  %out = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %global = stablehlo.constant dense<(1.0, 0.0)> : tensor<8x2xcomplex<f32>>
  %x = distributed.CastGlobalToLocal %global axes (%in : !axis.factor_group<8>, %batch : !axis.factor_group<2>) : tensor<8x2xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
  %r = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [0]] : unreduced_axes = []>]>
    axes (%batch : !axis.factor_group<2>, %in : !axis.factor_group<8>, %out : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<8x2xcomplex<f32>>):
    %t = distributed.Term "dft"(%arg0) roles <([i, k])->([j, k]) {i=8, j=8, k=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [0]] : unreduced_axes = []>]>} : (tensor<8x2xcomplex<f32>>) -> tensor<8x2xcomplex<f32>>
    distributed.DistributedYield (%t : tensor<8x2xcomplex<f32>>)
  }
  %y = distributed.CastLocalToGlobal %r axes (%out : !axis.factor_group<8>, %batch : !axis.factor_group<2>) : tensor<1x1xcomplex<f32>> -> tensor<8x2xcomplex<f32>>
}

// -----

// A twiddle term with its row dimension held: the base case decodes the
// device's row from its partition id, and that row, times the column index,
// scales the angle step of the whole twiddle (-2*pi/8).
// CHECK-LABEL: module @twiddle_term
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<1x4xcomplex<f32>>)
// CHECK-NOT: distributed.Term
// CHECK: %[[PARTITION:.*]] = stablehlo.partition_id
// CHECK: %[[PARTITION64:.*]] = stablehlo.convert %[[PARTITION]]
// CHECK: %[[QUOTIENT:.*]] = stablehlo.divide %[[PARTITION64]]
// CHECK: %[[COORDINATE:.*]] = stablehlo.remainder %[[QUOTIENT]]
// CHECK: %[[ROW_PART:.*]] = stablehlo.multiply %[[COORDINATE]]
// CHECK: %[[ROW:.*]] = stablehlo.add %{{.*}}, %[[ROW_PART]]
// CHECK: %[[ROWS:.*]] = stablehlo.broadcast_in_dim %[[ROW]]
// CHECK: %[[PRODUCT:.*]] = stablehlo.multiply %[[ROWS]], %{{.*}} : tensor<1x4xi64>
// CHECK: %[[REAL_PRODUCT:.*]] = stablehlo.convert %[[PRODUCT]]
// CHECK: %[[STEP:.*]] = stablehlo.constant dense<-0.785398185> : tensor<1x4xf32>
// CHECK: %[[ANGLE:.*]] = stablehlo.multiply %[[REAL_PRODUCT]], %[[STEP]]
// CHECK: stablehlo.cosine %[[ANGLE]]
// CHECK: stablehlo.sine %[[ANGLE]]
// CHECK: distributed.DistributedYield (%{{.*}} : tensor<1x4xcomplex<f32>>)
module @twiddle_term {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %row = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %column = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %global = stablehlo.constant dense<(1.0, 0.0)> : tensor<2x4xcomplex<f32>>
  %x = distributed.CastGlobalToLocal %global axes (%row : !axis.factor_group<2>, %column : !axis.factor_group<4>) : tensor<2x4xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
  %r = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%row : !axis.factor_group<2>, %column : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<2x4xcomplex<f32>>):
    %t = distributed.Term "twiddle"(%arg0) roles <([i, j])->([i, j]) {i=2, j=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<2x4xcomplex<f32>>) -> tensor<2x4xcomplex<f32>>
    distributed.DistributedYield (%t : tensor<2x4xcomplex<f32>>)
  }
  %y = distributed.CastLocalToGlobal %r axes (%row : !axis.factor_group<2>, %column : !axis.factor_group<4>) : tensor<1x1xcomplex<f32>> -> tensor<2x4xcomplex<f32>>
}

// -----

// A twiddle term with a held batch dimension after its row and column: the
// batch takes no part in the angle, which is the row and column's alone, and
// each device holds one batch slice.
// CHECK-LABEL: module @twiddle_term_batch
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<1x4x1xcomplex<f32>>)
// CHECK-NOT: distributed.Term
// CHECK: %[[PARTITION:.*]] = stablehlo.partition_id
// CHECK: %[[PARTITION64:.*]] = stablehlo.convert %[[PARTITION]]
// CHECK: %[[QUOTIENT:.*]] = stablehlo.divide %[[PARTITION64]]
// CHECK: %[[COORDINATE:.*]] = stablehlo.remainder %[[QUOTIENT]]
// CHECK: %[[ROW_PART:.*]] = stablehlo.multiply %[[COORDINATE]]
// CHECK: %[[ROW:.*]] = stablehlo.add %{{.*}}, %[[ROW_PART]]
// CHECK: %[[ROWS:.*]] = stablehlo.broadcast_in_dim %[[ROW]]
// CHECK: %[[PRODUCT:.*]] = stablehlo.multiply %[[ROWS]], %{{.*}} : tensor<1x4x1xi64>
// CHECK: %[[REAL_PRODUCT:.*]] = stablehlo.convert %[[PRODUCT]]
// CHECK: %[[STEP:.*]] = stablehlo.constant dense<-0.785398185> : tensor<1x4x1xf32>
// CHECK: %[[ANGLE:.*]] = stablehlo.multiply %[[REAL_PRODUCT]], %[[STEP]]
// CHECK: stablehlo.cosine %[[ANGLE]]
// CHECK: stablehlo.sine %[[ANGLE]]
// CHECK: distributed.DistributedYield (%{{.*}} : tensor<1x4x1xcomplex<f32>>)
module @twiddle_term_batch {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  %p:2 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p#0 : !distributed.physical_comm_axis<2, 2> <2, 1>
  %row = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f1 = axis.factor %p#1 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %batch = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 4 : <4>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
  %column = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %global = stablehlo.constant dense<(1.0, 0.0)> : tensor<2x4x2xcomplex<f32>>
  %x = distributed.CastGlobalToLocal %global axes (%row : !axis.factor_group<2>, %column : !axis.factor_group<4>, %batch : !axis.factor_group<2>) : tensor<2x4x2xcomplex<f32>> -> tensor<1x1x1xcomplex<f32>>
  %r = distributed.DistributedKernel (%x : tensor<1x1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>
    axes (%row : !axis.factor_group<2>, %column : !axis.factor_group<4>, %batch : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x4x2xcomplex<f32>>):
    %t = distributed.Term "twiddle"(%arg0) roles <([i, j, k])->([i, j, k]) {i=2, j=4, k=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>} : (tensor<2x4x2xcomplex<f32>>) -> tensor<2x4x2xcomplex<f32>>
    distributed.DistributedYield (%t : tensor<2x4x2xcomplex<f32>>)
  }
  %y = distributed.CastLocalToGlobal %r axes (%row : !axis.factor_group<2>, %column : !axis.factor_group<4>, %batch : !axis.factor_group<2>) : tensor<1x1x1xcomplex<f32>> -> tensor<2x4x2xcomplex<f32>>
}
