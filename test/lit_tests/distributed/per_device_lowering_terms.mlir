// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-per-device-lowering %s | FileCheck %s

// distributed-per-device-lowering lowers a term kernel (one program-form
// distributed.Term and the reshapes and transposes around it) through its
// kind's base case, without Shardy:
// - the term is cut at its collectives into local kernels, with the
//   collectives between them at function level;
// - the glue before and after the term folds into the term's first and last
//   kernels, where its transposes compose with the term's own, or goes in a
//   local kernel of its own next to a collective.
// A term's roles list every dimension of its tensors, its batch as both-sided
// axes after its role dimensions.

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

// A batched dft whose glue transposes undo its own: the glue before the term
// makes the batch minor, which the base case's input transpose makes major
// again, and the glue after the term undoes its output transpose. Each pair
// composes to the identity, so the term's one run holds no transpose.
// CHECK-LABEL: module @fold_dft_glue_cancels
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<2x8xcomplex<f32>>)
// CHECK-NOT: stablehlo.transpose
// CHECK: stablehlo.fft %{{.*}}, type = FFT, length = [8] : (tensor<2x8xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
// CHECK-NOT: stablehlo.transpose
// CHECK: distributed.DistributedYield (%{{.*}} : tensor<2x8xcomplex<f32>>)
// CHECK-NOT: distributed.DistributedKernel
module @fold_dft_glue_cancels {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %replica = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %fb = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %batch = axis.product (%fb : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %in = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l2 = distributed.DeviceLocalAxis 8 : <8>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<8><8, 1>
  %out = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %global = stablehlo.constant dense<(1.0, 0.0)> : tensor<2x8xcomplex<f32>>
  %x = distributed.CastGlobalToLocal %global axes (%batch : !axis.factor_group<2>, %in : !axis.factor_group<8>) : tensor<2x8xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
  %r = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [2]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [3]] : unreduced_axes = []>]>
    axes (%replica : !axis.factor_group<2>, %batch : !axis.factor_group<2>, %in : !axis.factor_group<8>, %out : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<2x8xcomplex<f32>>):
    %0 = stablehlo.transpose %arg0, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [1]] : unreduced_axes = []>]>} : (tensor<2x8xcomplex<f32>>) -> tensor<8x2xcomplex<f32>>
    %t = distributed.Term "dft"(%0) roles <([i, k])->([j, k]) {i=8, j=8, k=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [1]] : unreduced_axes = []>]>} : (tensor<8x2xcomplex<f32>>) -> tensor<8x2xcomplex<f32>>
    %1 = stablehlo.transpose %t, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [3]] : unreduced_axes = []>]>} : (tensor<8x2xcomplex<f32>>) -> tensor<2x8xcomplex<f32>>
    distributed.DistributedYield (%1 : tensor<2x8xcomplex<f32>>)
  }
  %y = distributed.CastLocalToGlobal %r axes (%batch : !axis.factor_group<2>, %out : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<2x8xcomplex<f32>>
}

// -----

// A batched dft whose glue transposes compose with its own to a permutation
// other than the identity: the glue swaps the two leading dimensions and merges
// the last two, so the term's batch is split across two dimensions. The run
// keeps one transpose on each side of the fft, and the glue folds into it, so
// the term kernel becomes a single run kernel.
// CHECK-LABEL: module @fold_dft_glue_composes
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<2x8x4xcomplex<f32>>)
// CHECK: ^bb0(%[[ARG:.*]]: tensor<2x8x4xcomplex<f32>>):
// CHECK: %[[IN:.*]] = stablehlo.transpose %[[ARG]], dims = [0, 2, 1] : (tensor<2x8x4xcomplex<f32>>) -> tensor<2x4x8xcomplex<f32>>
// CHECK-NEXT: %[[FFT:.*]] = stablehlo.fft %[[IN]], type = FFT, length = [8]
// CHECK-NEXT: %[[OUT:.*]] = stablehlo.transpose %[[FFT]], dims = [0, 2, 1] : (tensor<2x4x8xcomplex<f32>>) -> tensor<2x8x4xcomplex<f32>>
// CHECK-NEXT: distributed.DistributedYield (%[[OUT]] : tensor<2x8x4xcomplex<f32>>)
// CHECK-NOT: distributed.DistributedKernel
module @fold_dft_glue_composes {
  func.func @main() {
    return
  }
  distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !distributed.physical_comm_axis<2, 1>
  %f0 = axis.factor %p0 : !distributed.physical_comm_axis<2, 1> <2, 1>
  %replica = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %lk = distributed.DeviceLocalAxis 2 : <2>
  %fk = axis.factor %lk : !distributed.device_local_axis<2><2, 1>
  %kk = axis.product (%fk : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %in = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l2 = distributed.DeviceLocalAxis 8 : <8>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<8><8, 1>
  %out = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %lm = distributed.DeviceLocalAxis 4 : <4>
  %fm = axis.factor %lm : !distributed.device_local_axis<4><4, 1>
  %mm = axis.product (%fm : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %global = stablehlo.constant dense<(1.0, 0.0)> : tensor<2x8x4xcomplex<f32>>
  %x = distributed.CastGlobalToLocal %global axes (%kk : !axis.factor_group<2>, %in : !axis.factor_group<8>, %mm : !axis.factor_group<4>) : tensor<2x8x4xcomplex<f32>> -> tensor<1x1x1xcomplex<f32>>
  %r = distributed.DistributedKernel (%x : tensor<1x1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [2], [4]] : unreduced_axes = []>]>
    -> (tensor<1x1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [3], [4]] : unreduced_axes = []>]>
    axes (%replica : !axis.factor_group<2>, %kk : !axis.factor_group<2>, %in : !axis.factor_group<8>, %out : !axis.factor_group<8>, %mm : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<2x8x4xcomplex<f32>>):
    %0 = stablehlo.transpose %arg0, dims = [1, 0, 2] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [2], [4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [1], [4]] : unreduced_axes = []>]>} : (tensor<2x8x4xcomplex<f32>>) -> tensor<8x2x4xcomplex<f32>>
    %1 = stablehlo.reshape %0 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [1], [4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [1, 4]] : unreduced_axes = []>]>} : (tensor<8x2x4xcomplex<f32>>) -> tensor<8x8xcomplex<f32>>
    %t = distributed.Term "dft"(%1) roles <([i, k])->([j, k]) {i=8, j=8, k=8}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [1, 4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [1, 4]] : unreduced_axes = []>]>} : (tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>>
    %2 = stablehlo.reshape %t {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [1, 4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [1], [4]] : unreduced_axes = []>]>} : (tensor<8x8xcomplex<f32>>) -> tensor<8x2x4xcomplex<f32>>
    %3 = stablehlo.transpose %2, dims = [1, 0, 2] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [1], [4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [3], [4]] : unreduced_axes = []>]>} : (tensor<8x2x4xcomplex<f32>>) -> tensor<2x8x4xcomplex<f32>>
    distributed.DistributedYield (%3 : tensor<2x8x4xcomplex<f32>>)
  }
  %y = distributed.CastLocalToGlobal %r axes (%kk : !axis.factor_group<2>, %out : !axis.factor_group<8>, %mm : !axis.factor_group<4>) : tensor<1x1x1xcomplex<f32>> -> tensor<2x8x4xcomplex<f32>>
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

// -----

// An srt_swap term whose swapped digit (the top one) the mesh holds, with the
// glue ManifestUnits builds around it. The base case gathers the device's
// partner half, so the kernel becomes these pieces, each keeping the
// manifest's term tag:
// - the glue kernel before the term, which can't fold into the gather;
// - the gather at function level;
// - a kernel computing the parity of the device's coordinate, which reads no
//   collective result and so sits between the gather and its reader;
// - a kernel that keeps the minimum or the maximum of the gathered pair by
//   that parity, with the glue after the term folded in.
// The glue's transposes move only the device's extent-1 slice of the held
// dimension, so both are reshapes.
// CHECK-LABEL: func.func @srt_swap_held_swapped_digit
// CHECK: %[[GLUE_IN:.*]] = distributed.DistributedKernel (%{{.*}} : tensor<4x1xf32>)
// CHECK-NOT: stablehlo.transpose
// CHECK: stablehlo.reshape %{{.*}} : (tensor<4x1xf32>) -> tensor<1x2x2xf32>
// CHECK-NOT: stablehlo.transpose
// CHECK: } {distributed.derivation_term = array<i64: 0, 1>}
// CHECK: %[[TOKEN:.*]] = distributed.Collective %[[GLUE_IN]] : tensor<1x2x2xf32> {{.*}} to tensor<1x2x2x2xf32>
// CHECK-NEXT: %[[PAIR:.*]] = distributed.Await %[[TOKEN]] {distributed.derivation_term = array<i64: 0, 1>}
// CHECK-NEXT: %[[PARITY:.*]] = distributed.DistributedKernel ()
// CHECK-NEXT: -> (tensor<1x2x2xi1>)
// CHECK: %[[PARTITION:.*]] = stablehlo.partition_id
// CHECK-NEXT: %[[PARTITION64:.*]] = stablehlo.convert %[[PARTITION]]
// CHECK: %[[QUOTIENT:.*]] = stablehlo.divide %[[PARTITION64]]
// CHECK: %[[COORDINATE:.*]] = stablehlo.remainder %[[QUOTIENT]]
// CHECK: stablehlo.multiply %[[COORDINATE]]
// CHECK: %[[KEEPS_MINIMUM:.*]] = stablehlo.compare EQ
// CHECK-NEXT: distributed.DistributedYield (%[[KEEPS_MINIMUM]] : tensor<1x2x2xi1>)
// CHECK: } {distributed.derivation_term = array<i64: 0, 1>}
// CHECK-NEXT: %[[SWAPPED:.*]] = distributed.DistributedKernel (%[[PAIR]] : tensor<1x2x2x2xf32>, %[[PARITY]] : tensor<1x2x2xi1>)
// CHECK: ^bb0(%{{.*}}: tensor<1x2x2x2xf32>, %[[PARITY_ARG:.*]]: tensor<1x2x2xi1>):
// CHECK-NOT: stablehlo.partition_id
// CHECK: %[[KEPT:.*]] = stablehlo.select %[[PARITY_ARG]]
// CHECK-NEXT: stablehlo.reshape %[[KEPT]] : (tensor<1x2x2xf32>) -> tensor<2x2x1xf32>
// CHECK-NOT: stablehlo.transpose
// CHECK: } {distributed.derivation_term = array<i64: 0, 1>}
// CHECK-NOT: distributed.Collective
// CHECK-NOT: distributed.DistributedKernel
// CHECK: distributed.CastLocalToGlobal %[[SWAPPED]]
!p0 = !distributed.physical_comm_axis<2, 1>
!l2 = !distributed.device_local_axis<2>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @srt_swap_held_swapped_digit(%g: tensor<4x2xf32>) -> tensor<4x2xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %a1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %a1 : !l2 <2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!l2, 2, 1>)
  %a2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %a2 : !l2 <2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!l2, 2, 1>)
  %a3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %a3 : !l2 <2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!l2, 2, 1>)
  %a4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %a4 : !l2 <2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!l2, 2, 1>)
  %in = axis.product (%f1 : !axis.axis_factor<!l2, 2, 1>, %f2 : !axis.axis_factor<!l2, 2, 1>)
  %out = axis.product (%f3 : !axis.axis_factor<!l2, 2, 1>, %f4 : !axis.axis_factor<!l2, 2, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%in : !axis.factor_group<4>, %held : !axis.factor_group<2>) : tensor<4x2xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 2], [0]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3, 4], [0]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg1: tensor<4x2xf32>):
    %0 = stablehlo.reshape %arg1 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 2], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [2], [0]] : unreduced_axes = []>]>} : (tensor<4x2xf32>) -> tensor<2x2x2xf32>
    %1 = stablehlo.transpose %0, dims = [2, 0, 1] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [2], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>} : (tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
    %2 = distributed.Term "srt_swap"(%1) roles <([i, j, k])->([i, j, k]) {i=2, j=2, k=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [3], [4]] : unreduced_axes = []>]>} : (tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
    %3 = stablehlo.transpose %2, dims = [1, 2, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [3], [4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [4], [0]] : unreduced_axes = []>]>} : (tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
    %4 = stablehlo.reshape %3 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3], [4], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[3, 4], [0]] : unreduced_axes = []>]>} : (tensor<2x2x2xf32>) -> tensor<4x2xf32>
    distributed.DistributedYield (%4 : tensor<4x2xf32>)
  } {distributed.derivation_term = array<i64: 0, 1>}
  %y = distributed.CastLocalToGlobal %r axes (%out : !axis.factor_group<4>, %held : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<4x2xf32>
  return %y : tensor<4x2xf32>
}

// -----

// A stencil term with the top digit of its data held. Its base case cuts at
// its one halo permute, which on a pair carries both slabs:
// - the first run slices the device's first and last slabs, stacked for the
//   permute, and exports the device's block;
// - the work that reads no received slab (the predicates for the pair's ends,
//   the reshaped filter, whether the device holds the first and the last
//   block) is a kernel of its own, the only one that reads the partition id;
// - the convolutions' kernel reads the received slabs and the block.
// CHECK-LABEL: func.func @stencil_held_top_digit
// CHECK: %[[FILTER:.*]] = distributed.CastGlobalToLocal %{{.*}} -> tensor<3xf32>
// CHECK: %[[SLABS:.*]]:2 = distributed.DistributedKernel (%{{.*}} : tensor<8xf32>)
// CHECK-NOT: stablehlo.partition_id
// CHECK: %[[RECEIVED:.*]] = "stablehlo.collective_permute"(%[[SLABS]]#1)
// CHECK-NEXT: %[[INDEPENDENT:[0-9]+]]:{{[0-9]+}} = distributed.DistributedKernel (%[[FILTER]] : tensor<3xf32>)
// CHECK: stablehlo.partition_id
// CHECK: } {distributed.derivation_term = array<i64: 0, 0>}
// CHECK-NEXT: %[[RESULT:.*]] = distributed.DistributedKernel (%[[RECEIVED]] : {{.*}}%[[SLABS]]#0 : tensor<1x8xf32>
// CHECK-NOT: stablehlo.partition_id
// CHECK: stablehlo.convolution
// CHECK-NOT: distributed.Collective
// CHECK: distributed.CastLocalToGlobal %[[RESULT]]
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @stencil_held_top_digit(%g: tensor<16xf32>, %w: tensor<3xf32>) -> tensor<16xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %a1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %a1 : !distributed.device_local_axis<8> <8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %a2 = distributed.DeviceLocalAxis 3 : <3>
  %f2 = axis.factor %a2 : !distributed.device_local_axis<3> <3, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %a3 = distributed.DeviceLocalAxis 8 : <8>
  %f3 = axis.factor %a3 : !distributed.device_local_axis<8> <8, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %in = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %out = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%in : !axis.factor_group<16>) : tensor<16xf32> -> tensor<1xf32>
  %k = distributed.CastGlobalToLocal %w axes (%s2 : !axis.factor_group<3>) : tensor<3xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1xf32>, %k : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<3>, %s3 : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<16xf32>, %arg1: tensor<3xf32>):
    %t = distributed.Term "stencil"(%arg0, %arg1) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 2} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3]] : unreduced_axes = []>]>} : (tensor<16xf32>, tensor<3xf32>) -> tensor<16xf32>
    distributed.DistributedYield (%t : tensor<16xf32>)
  } {distributed.derivation_term = array<i64: 0, 0>}
  %y = distributed.CastLocalToGlobal %r axes (%out : !axis.factor_group<16>) : tensor<1xf32> -> tensor<16xf32>
  return %y : tensor<16xf32>
}

// -----

// A twiddle term between two transposes, the shape of most fft term kernels:
// no collective, so one run kernel. The kernel yields the glue's output, the
// glue's input to the term and the term's own output, so its body is not a
// chain and the glue stays in two kernels of its own around the run. Each cast
// reads the piece that computes its value. The transposes move only the
// device's batch of one, so each glue kernel holds a reshape.
// CHECK-LABEL: func.func @twiddle_glue_several_results
// CHECK: %[[TILE:.*]] = distributed.CastGlobalToLocal
// CHECK: %[[GLUE_IN:.*]] = distributed.DistributedKernel (%[[TILE]] : tensor<4x1xcomplex<f32>>)
// CHECK: stablehlo.reshape %{{.*}} : (tensor<4x1xcomplex<f32>>) -> tensor<1x4xcomplex<f32>>
// CHECK: %[[TWIDDLED:.*]] = distributed.DistributedKernel (%[[GLUE_IN]] : tensor<1x4xcomplex<f32>>)
// CHECK: stablehlo.partition_id
// CHECK: %[[GLUE_OUT:.*]] = distributed.DistributedKernel (%[[TWIDDLED]] : tensor<1x4xcomplex<f32>>)
// CHECK: stablehlo.reshape %{{.*}} : (tensor<1x4xcomplex<f32>>) -> tensor<4x1xcomplex<f32>>
// CHECK: distributed.CastLocalToGlobal %[[GLUE_OUT]]
// CHECK: distributed.CastLocalToGlobal %[[GLUE_IN]]
// CHECK: distributed.CastLocalToGlobal %[[TWIDDLED]]
!p0 = !distributed.physical_comm_axis<2, 1>
!l4 = !distributed.device_local_axis<4>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @twiddle_glue_several_results(%g: tensor<4x2xcomplex<f32>>) -> (tensor<4x2xcomplex<f32>>, tensor<2x4xcomplex<f32>>, tensor<2x4xcomplex<f32>>) {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %row = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %a1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %a1 : !l4 <4, 1>
  %column = axis.product (%f1 : !axis.axis_factor<!l4, 4, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%column : !axis.factor_group<4>, %row : !axis.factor_group<2>) : tensor<4x2xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
  %r:3 = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>, tensor<1x1xcomplex<f32>>, tensor<1x1xcomplex<f32>>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%row : !axis.factor_group<2>, %column : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<4x2xcomplex<f32>>):
    %0 = stablehlo.transpose %arg0, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<4x2xcomplex<f32>>) -> tensor<2x4xcomplex<f32>>
    %t = distributed.Term "twiddle"(%0) roles <([i, j])->([i, j]) {i=2, j=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<2x4xcomplex<f32>>) -> tensor<2x4xcomplex<f32>>
    %1 = stablehlo.transpose %t, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [0]] : unreduced_axes = []>]>} : (tensor<2x4xcomplex<f32>>) -> tensor<4x2xcomplex<f32>>
    distributed.DistributedYield (%1 : tensor<4x2xcomplex<f32>>, %0 : tensor<2x4xcomplex<f32>>, %t : tensor<2x4xcomplex<f32>>)
  } {distributed.derivation_term = array<i64: 0, 0>}
  %y0 = distributed.CastLocalToGlobal %r#0 axes (%column : !axis.factor_group<4>, %row : !axis.factor_group<2>) : tensor<1x1xcomplex<f32>> -> tensor<4x2xcomplex<f32>>
  %y1 = distributed.CastLocalToGlobal %r#1 axes (%row : !axis.factor_group<2>, %column : !axis.factor_group<4>) : tensor<1x1xcomplex<f32>> -> tensor<2x4xcomplex<f32>>
  %y2 = distributed.CastLocalToGlobal %r#2 axes (%row : !axis.factor_group<2>, %column : !axis.factor_group<4>) : tensor<1x1xcomplex<f32>> -> tensor<2x4xcomplex<f32>>
  return %y0, %y1, %y2 : tensor<4x2xcomplex<f32>>, tensor<2x4xcomplex<f32>>, tensor<2x4xcomplex<f32>>
}

// -----

// A test_shift term with the top digit of its data held:
// - the slice of the device's last element is a run kernel;
// - the permute sits at function level with literal pairs, a channel of its
//   own and its summary;
// - the slice of the device's other element reads no permuted value, a run
//   kernel of its own;
// - the concatenation is a run kernel reading the permute and that slice.
// CHECK-LABEL: func.func @shift_held_top_digit
// CHECK: %[[LAST:.*]] = distributed.DistributedKernel (%[[TILE:.*]] : tensor<2xf32>)
// CHECK: stablehlo.slice
// CHECK: %[[RECEIVED:.*]] = "stablehlo.collective_permute"(%[[LAST]])
// CHECK-SAME: channel_handle = #stablehlo.channel_handle<handle = {{[0-9]+}}, type = 0>
// CHECK-SAME: source_target_pairs = dense<{{\[}}[0, 1], [1, 0]]> : tensor<2x2xi64>
// CHECK-SAME: distributed.communication
// CHECK: %[[REST:.*]] = distributed.DistributedKernel (%[[TILE]] : tensor<2xf32>)
// CHECK: %[[RESULT:.*]] = distributed.DistributedKernel (%[[RECEIVED]] : tensor<1xf32>, %[[REST]] : tensor<1xf32>)
// CHECK: stablehlo.concatenate
// CHECK: distributed.CastLocalToGlobal %[[RESULT]]
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @shift_held_top_digit(%g: tensor<4xf32>) -> tensor<4xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %a1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %a1 : !distributed.device_local_axis<2> <2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %whole = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%whole : !axis.factor_group<4>) : tensor<4xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s1 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<4xf32>):
    %t = distributed.Term "test_shift"(%arg0) roles <([i])->([i]) {i=4}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<4xf32>) -> tensor<4xf32>
    distributed.DistributedYield (%t : tensor<4xf32>)
  } {distributed.derivation_term = array<i64: 0, 0>}
  %y = distributed.CastLocalToGlobal %r axes (%whole : !axis.factor_group<4>) : tensor<1xf32> -> tensor<4xf32>
  return %y : tensor<4xf32>
}

// -----

// A transpose before a test_shift term. The term reads its input in two runs,
// the slice before the permute and the slice of the other rows after it. The
// glue folds into the first run, which exports the transposed tile to the run
// after the permute, so no kernel of its own holds the glue.
// CHECK-LABEL: func.func @shift_glue_before
// CHECK: %[[GLUED:.*]]:2 = distributed.DistributedKernel
// CHECK: %[[TRANSPOSED:.*]] = stablehlo.transpose
// CHECK: %[[LAST:.*]] = stablehlo.slice %[[TRANSPOSED]]
// CHECK: distributed.DistributedYield (%[[TRANSPOSED]] : {{.*}}, %[[LAST]] :
// CHECK: "stablehlo.collective_permute"(%[[GLUED]]#1)
// CHECK-NEXT: distributed.DistributedKernel (%[[GLUED]]#0 : tensor<2x2xf32>)
// CHECK-NOT: stablehlo.transpose
// CHECK: return
!p0 = !distributed.physical_comm_axis<2, 1>
!l2 = !distributed.device_local_axis<2>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @shift_glue_before(%g: tensor<2x4xf32>) -> tensor<4x2xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %a1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %a1 : !l2 <2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!l2, 2, 1>)
  %a2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %a2 : !l2 <2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!l2, 2, 1>)
  %whole = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!l2, 2, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%s2 : !axis.factor_group<2>, %whole : !axis.factor_group<4>) : tensor<2x4xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [0, 1]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x4xf32>):
    %0 = stablehlo.transpose %arg0, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>} : (tensor<2x4xf32>) -> tensor<4x2xf32>
    %t = distributed.Term "test_shift"(%0) roles <([i, j])->([i, j]) {i=4, j=2}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [2]] : unreduced_axes = []>]>} : (tensor<4x2xf32>) -> tensor<4x2xf32>
    distributed.DistributedYield (%t : tensor<4x2xf32>)
  } {distributed.derivation_term = array<i64: 0, 0>}
  %y = distributed.CastLocalToGlobal %r axes (%whole : !axis.factor_group<4>, %s2 : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<4x2xf32>
  return %y : tensor<4x2xf32>
}

// -----

// A stencil term with its data held over a group of 4, whose halos need a
// permute each way. Both slabs are sliced in the first run, so the two
// permutes follow each other with no run between them.
// CHECK-LABEL: func.func @stencil_held_group_of_four
// CHECK: %[[SLABS:.*]]:3 = distributed.DistributedKernel (%{{.*}} : tensor<4xf32>)
// CHECK: %[[FROM_BEFORE:.*]] = "stablehlo.collective_permute"(%[[SLABS]]#2) {{.*}}source_target_pairs = dense<{{\[}}[0, 1], [1, 2], [2, 3], [3, 0]]>
// CHECK-NEXT: %[[FROM_AFTER:.*]] = "stablehlo.collective_permute"(%[[SLABS]]#1) {{.*}}source_target_pairs = dense<{{\[}}[0, 3], [1, 0], [2, 1], [3, 2]]>
// CHECK-NEXT: distributed.DistributedKernel
// CHECK: distributed.DistributedKernel (%[[FROM_BEFORE]] : {{.*}}%[[FROM_AFTER]] : {{.*}}%[[SLABS]]#0 : tensor<1x4xf32>
// CHECK: stablehlo.convolution
!p0 = !distributed.physical_comm_axis<4, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @stencil_held_group_of_four(%g: tensor<16xf32>, %w: tensor<3xf32>) -> tensor<16xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <4, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!p0, 4, 1>)
  %a1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %a1 : !distributed.device_local_axis<4> <4, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %a2 = distributed.DeviceLocalAxis 3 : <3>
  %f2 = axis.factor %a2 : !distributed.device_local_axis<3> <3, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %a3 = distributed.DeviceLocalAxis 4 : <4>
  %f3 = axis.factor %a3 : !distributed.device_local_axis<4> <4, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %in = axis.product (%f0 : !axis.axis_factor<!p0, 4, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %out = axis.product (%f0 : !axis.axis_factor<!p0, 4, 1>, %f3 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%in : !axis.factor_group<16>) : tensor<16xf32> -> tensor<1xf32>
  %k = distributed.CastGlobalToLocal %w axes (%s2 : !axis.factor_group<3>) : tensor<3xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1xf32>, %k : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<4>, %s1 : !axis.factor_group<4>, %s2 : !axis.factor_group<3>, %s3 : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<16xf32>, %arg1: tensor<3xf32>):
    %t = distributed.Term "stencil"(%arg0, %arg1) roles <([i], [j])->([i]) {i=16, j=3}> params {radius = 1, steps = 2} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3]] : unreduced_axes = []>]>} : (tensor<16xf32>, tensor<3xf32>) -> tensor<16xf32>
    distributed.DistributedYield (%t : tensor<16xf32>)
  } {distributed.derivation_term = array<i64: 0, 0>}
  %y = distributed.CastLocalToGlobal %r axes (%out : !axis.factor_group<16>) : tensor<1xf32> -> tensor<16xf32>
  return %y : tensor<16xf32>
}

// -----

// A transpose before a stencil's data, its first operand; the filter is read
// as a kernel argument. The data's glue is a chain of its own, so it folds
// into the term's first run, which reads the untransposed tile, composes the
// transpose with the term's own and exports the transposed data to the run
// after the halo permute. No kernel of its own holds the glue.
// CHECK-LABEL: func.func @stencil_glue
// CHECK-NOT: distributed.DistributedKernel
// CHECK: %[[SLABS:.*]]:2 = distributed.DistributedKernel (%{{.*}} : tensor<2x8xf32>)
// CHECK: %[[RECEIVED:.*]] = "stablehlo.collective_permute"(%[[SLABS]]#1)
// CHECK: distributed.DistributedKernel (%[[RECEIVED]] : {{.*}}%[[SLABS]]#0 :
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @stencil_glue(%g: tensor<2x16xf32>, %w: tensor<3xf32>) -> tensor<16x2xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %a1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %a1 : !distributed.device_local_axis<8> <8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %a2 = distributed.DeviceLocalAxis 3 : <3>
  %f2 = axis.factor %a2 : !distributed.device_local_axis<3> <3, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %a3 = distributed.DeviceLocalAxis 8 : <8>
  %f3 = axis.factor %a3 : !distributed.device_local_axis<8> <8, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %a4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %a4 : !distributed.device_local_axis<2> <2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %in = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %out = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%s4 : !axis.factor_group<2>, %in : !axis.factor_group<16>) : tensor<2x16xf32> -> tensor<1x1xf32>
  %k = distributed.CastGlobalToLocal %w axes (%s2 : !axis.factor_group<3>) : tensor<3xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>, %k : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4], [0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3], [4]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<3>, %s3 : !axis.factor_group<8>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x16xf32>, %arg1: tensor<3xf32>):
    %0 = stablehlo.transpose %arg0, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4], [0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [4]] : unreduced_axes = []>]>} : (tensor<2x16xf32>) -> tensor<16x2xf32>
    %t = distributed.Term "stencil"(%0, %arg1) roles <([i, k], [j])->([i, k]) {i=16, j=3, k=2}> params {radius = 1, steps = 2} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [4]] : unreduced_axes = []>, <dim_partitioning_axes = [[2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3], [4]] : unreduced_axes = []>]>} : (tensor<16x2xf32>, tensor<3xf32>) -> tensor<16x2xf32>
    distributed.DistributedYield (%t : tensor<16x2xf32>)
  } {distributed.derivation_term = array<i64: 0, 0>}
  %y = distributed.CastLocalToGlobal %r axes (%out : !axis.factor_group<16>, %s4 : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<16x2xf32>
  return %y : tensor<16x2xf32>
}

// -----

// Glue before both of a stencil's operands. The data's transpose folds into
// the first run, which reads the untransposed tile; the filter, which only a
// later run reads, keeps its two reshapes in a kernel of their own, emitted
// before the first run.
// CHECK-LABEL: func.func @stencil_glue_both_operands
// CHECK: %[[TILE:.*]] = distributed.CastGlobalToLocal %{{.*}} -> tensor<2x8xf32>
// CHECK: %[[FILTER:.*]] = distributed.CastGlobalToLocal %{{.*}} -> tensor<3xf32>
// CHECK-NEXT: %[[GLUED:.*]] = distributed.DistributedKernel (%[[FILTER]] : tensor<3xf32>)
// CHECK: stablehlo.reshape {{.*}} : (tensor<3xf32>) -> tensor<1x3xf32>
// CHECK-NEXT: stablehlo.reshape {{.*}} : (tensor<1x3xf32>) -> tensor<3xf32>
// CHECK: %[[SLABS:.*]]:2 = distributed.DistributedKernel (%[[TILE]] : tensor<2x8xf32>)
// CHECK: "stablehlo.collective_permute"(%[[SLABS]]#1)
// CHECK-NEXT: distributed.DistributedKernel (%[[GLUED]] : tensor<3xf32>)
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @stencil_glue_both_operands(%g: tensor<2x16xf32>, %w: tensor<3xf32>) -> tensor<16x2xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %a1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %a1 : !distributed.device_local_axis<8> <8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %a2 = distributed.DeviceLocalAxis 3 : <3>
  %f2 = axis.factor %a2 : !distributed.device_local_axis<3> <3, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %a3 = distributed.DeviceLocalAxis 8 : <8>
  %f3 = axis.factor %a3 : !distributed.device_local_axis<8> <8, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %a4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %a4 : !distributed.device_local_axis<2> <2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %in = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %out = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%s4 : !axis.factor_group<2>, %in : !axis.factor_group<16>) : tensor<2x16xf32> -> tensor<1x1xf32>
  %k = distributed.CastGlobalToLocal %w axes (%s2 : !axis.factor_group<3>) : tensor<3xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1x1xf32>, %k : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4], [0, 1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3], [4]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<3>, %s3 : !axis.factor_group<8>, %s4 : !axis.factor_group<2>) {
  ^bb0(%arg0: tensor<2x16xf32>, %arg1: tensor<3xf32>):
    %0 = stablehlo.transpose %arg0, dims = [1, 0] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4], [0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [4]] : unreduced_axes = []>]>} : (tensor<2x16xf32>) -> tensor<16x2xf32>
    %row = stablehlo.reshape %arg1 {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [2]] : unreduced_axes = []>]>} : (tensor<3xf32>) -> tensor<1x3xf32>
    %n = stablehlo.reshape %row {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[], [2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2]] : unreduced_axes = []>]>} : (tensor<1x3xf32>) -> tensor<3xf32>
    %t = distributed.Term "stencil"(%0, %n) roles <([i, k], [j])->([i, k]) {i=16, j=3, k=2}> params {radius = 1, steps = 2} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1], [4]] : unreduced_axes = []>, <dim_partitioning_axes = [[2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 3], [4]] : unreduced_axes = []>]>} : (tensor<16x2xf32>, tensor<3xf32>) -> tensor<16x2xf32>
    distributed.DistributedYield (%t : tensor<16x2xf32>)
  } {distributed.derivation_term = array<i64: 0, 0>}
  %y = distributed.CastLocalToGlobal %r axes (%out : !axis.factor_group<16>, %s4 : !axis.factor_group<2>) : tensor<1x1xf32> -> tensor<16x2xf32>
  return %y : tensor<16x2xf32>
}
