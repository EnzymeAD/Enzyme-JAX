// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-kernel-costs=unit-plans=fixed "--distributed-manifest-units=record-unit-entries=true unit-plans=fixed" --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CHECKED --implicit-check-not=error
// RUN: enzymexlamlir-opt --split-input-file --verify-each "--distributed-manifest-units=record-unit-entries=true unit-plans=fixed" --refine-partitioning-slots --distributed-per-device-lowering=check-lowered-units=true --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=SKIPPED --implicit-check-not=error
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-kernel-costs=unit-plans=fixed "--distributed-search-lowering-pipeline=check-lowered-units=true unit-plans=fixed" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=PIPELINE --implicit-check-not=error
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-kernel-costs=unit-plans=fixed --distributed-manifest-units=unit-plans=fixed "--distributed-search-lowering-pipeline=check-lowered-units=true unit-plans=fixed" --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EARLIER --implicit-check-not=error

// check-lowered-units compares each term kernel the per-device lowering cuts
// with the term its unit was priced at: the assignment, and per piece its kind,
// its reads and its run's kernel text or its collective's normal form.
// - The CHECKED run: distributed-print-kernel-costs prices each unit from its
//   fixed plan first, which leaves the entry the manifest keeps
//   (record-unit-entries).
// - The SKIPPED run: without that pricing no entry is kept, so the units are
//   skipped and counted.
// - The PIPELINE run: in the lowering pipeline, a report after fusion also
//   counts the term collectives fused or dropped.
// - The EARLIER run: the units were manifested before the pipeline, whose own
//   manifest run then records none, so they are skipped and counted.

// A sort of 8 whose top digit the mesh's one axis holds: its fixed plan holds
// the digit in its swaps, one of which gathers its partner half, so the unit
// has a term that communicates.
// CHECKED: remark: check-lowered-units: unit 0: {{[0-9]+}} terms compared with their priced plan; {{[0-9]+}} glue ops outside the comparison
// CHECKED: (S) {{[1-9][0-9]*}} terms-checked
// CHECKED: (S) 0 units-skipped
// SKIPPED: remark: check-lowered-units: unit 0: no priced entry was kept, so its {{[0-9]+}} terms are not compared
// SKIPPED: (S) 0 terms-checked
// SKIPPED: (S) 1 units-skipped
// PIPELINE: remark: check-lowered-units: unit 0: {{[0-9]+}} terms compared with their priced plan
// PIPELINE: remark: check-lowered-units: unit 0: {{[0-9]+}} of {{[1-9][0-9]*}} term collectives fused or dropped
// EARLIER: remark: check-lowered-units: unit 0: no priced entry was kept, so its {{[0-9]+}} terms are not compared
// EARLIER: (S) 1 units-skipped
!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!p0]
func.func @sort_chain(%g: tensor<8xf32>) -> tensor<8xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh0 : !p0
  %f0 = axis.factor %p0 : !p0 <2, 1>
  %held = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %local = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %whole = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%whole : !axis.factor_group<8>) : tensor<8xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%held : !axis.factor_group<2>, %local : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<8xf32>):
    %t = distributed.Term "sort"(%arg0) roles <([i])->([i]) {i=8}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<8xf32>) -> tensor<8xf32>
    distributed.DistributedYield (%t : tensor<8xf32>)
  } {distributed.derivation_unit}
  %y = distributed.CastLocalToGlobal %r axes (%whole : !axis.factor_group<8>) : tensor<1xf32> -> tensor<8xf32>
  return %y : tensor<8xf32>
}

// -----

// A 4x8 fft, length [8], with its input local and its output held by both
// mesh digits: its fixed plan's dfts and twiddles are local runs. Its glue
// (reshapes and transposes) all folds into the runs next to it, so none is
// left outside the comparison, and those runs are compared through their
// terms emitted without it.
// CHECKED: remark: check-lowered-units: unit 0: {{[0-9]+}} terms compared with their priced plan; 0 glue ops outside the comparison; {{[1-9][0-9]*}} runs hold folded glue and are compared through their term emitted without it
// CHECKED: (S) {{[1-9][0-9]*}} terms-checked
// CHECKED: (S) 0 units-skipped
// SKIPPED: remark: check-lowered-units: unit 0: no priced entry was kept, so its {{[0-9]+}} terms are not compared
// SKIPPED: (S) 0 terms-checked
// SKIPPED: (S) 1 units-skipped
// PIPELINE: remark: check-lowered-units: unit 0: {{[0-9]+}} terms compared with their priced plan
// PIPELINE-NOT: term collectives fused or dropped
// EARLIER: remark: check-lowered-units: unit 0: no priced entry was kept, so its {{[0-9]+}} terms are not compared
// EARLIER: (S) 1 units-skipped

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_held_output(%g: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f5 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %f6 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
  %in1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %out1 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f5 : !axis.axis_factor<!p0, 2, 1>, %f6 : !axis.axis_factor<!p1, 2, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%s0 : !axis.factor_group<4>, %in1 : !axis.factor_group<8>) : tensor<4x8xcomplex<f32>> -> tensor<1x1xcomplex<f32>>
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  %r = distributed.CastLocalToGlobal %y axes (%s0 : !axis.factor_group<4>, %out1 : !axis.factor_group<8>) : tensor<1x1xcomplex<f32>> -> tensor<4x8xcomplex<f32>>
  return %r : tensor<4x8xcomplex<f32>>
}

