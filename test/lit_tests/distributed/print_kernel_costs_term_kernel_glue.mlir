// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --split-input-file --verify-each "--distributed-print-kernel-costs=dump-kernel-modules-to=%t.dir" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COST
// RUN: cat %t.dir/term-kernel-glue-*.mlir | FileCheck %s --check-prefix=GLUE
// RUN: cat %t.dir/term-kernel-??????.mlir | FileCheck %s --check-prefix=RUNS
// RUN: ls %t.dir | FileCheck %s --check-prefix=FILES

// distributed-print-kernel-costs prices a term kernel whose term communicates
// as the per-device lowering emits it: its term's cut, with the glue around
// the term inside the run next to it where it folds there (RUNS, the runs
// dumped as term-kernel), and each glue kernel the lowering emits for glue
// that can't fold, dumped as term-kernel-glue (GLUE), once per such side
// (FILES).
// FILES-COUNT-2: term-kernel-glue-
// FILES-NOT: term-kernel-glue-

// An srt_swap whose swapped digit the mesh holds: its cut starts at the
// gather, so the glue before it can't fold and is priced as a kernel holding
// the glue's reshape. The glue after it folds into the last run.
// COST: remark: kernel cost {{[0-9.]+}} slots
// GLUE-DAG: func.func @kernel(%{{.*}}: tensor<4x1xf32>) -> tensor<1x2x2xf32>
// GLUE-DAG: stablehlo.reshape %{{.*}} : (tensor<4x1xf32>) -> tensor<1x2x2xf32>
!p0 = !distributed.physical_comm_axis<2, 1>
!l2 = !distributed.device_local_axis<2>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @no_fold_glue_before_srt_swap(%g: tensor<4x2xf32>) -> tensor<4x2xf32> {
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

// A stencil whose data is transposed before it: the glue folds into the cut's
// first run, which is priced reading the data's tile before the transpose
// (2x8, where the term reads 8x2), the transpose composed into its ops.
// COST: remark: kernel cost {{[0-9.]+}} slots
// RUNS: func.func @kernel({{.*}}: tensor<2x8xf32>{{.*}}) ->
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @fold_glue_before_stencil(%g: tensor<2x16xf32>, %w: tensor<3xf32>) -> tensor<16x2xf32> {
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

// A stencil with glue before both operands: its first run reads the data, so
// the data's transpose folds into it, but not the filter, which only a later
// run reads. The filter's two reshapes are priced as a kernel of their own,
// the kernel the lowering emits for them (per_device_lowering_terms.mlir).
// COST: remark: kernel cost {{[0-9.]+}} slots
// GLUE-DAG: func.func @kernel(%{{.*}}: tensor<3xf32>) -> tensor<3xf32>
// GLUE-DAG: stablehlo.reshape %{{.*}} : (tensor<3xf32>) -> tensor<1x3xf32>
// GLUE-DAG: stablehlo.reshape %{{.*}} : (tensor<1x3xf32>) -> tensor<3xf32>
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @fold_data_glue_filter_glue_kernel(%g: tensor<2x16xf32>, %w: tensor<3xf32>) -> tensor<16x2xf32> {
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
