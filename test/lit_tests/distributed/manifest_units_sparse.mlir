// Under unit-plans=sparse with no search before it, the pass prices each unit
// in solve mode as the first answer of a sparse deriver of its own, and lowers
// that segment plan as a given one. The units are a 16-point fft and a sort of
// 16 on a 2x2 mesh, held on both mesh digits at both ends, and an add scan of
// 16 held on a mesh of one two-way axis. At a budget of one unreplicated tile
// (unit-budget-doublings=0) no plan holds a whole tensor on one device, so
// each plan distributes its operator; the scan's first answer is expected to
// keep its scanned dimension cut, going through a derivation whose combine
// reads two terms, though nothing checks which plan it is. No plan or price is
// pinned.

// alone: each unit lowers to term kernels, solved here since nothing was
// cached.
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-manifest-units="unit-plans=sparse unit-budget-doublings=0" --mlir-pass-statistics --mlir-pass-statistics-display=list %s 2>%t.stats | FileCheck %s --check-prefix=ALONE --implicit-check-not=distributed.derivation_unit
// RUN: FileCheck %s --check-prefix=ALONE_STATS < %t.stats
// ALONE-LABEL: func.func @fft_held
// ALONE: distributed.Term
// ALONE: return
// ALONE-LABEL: func.func @sort_held
// ALONE: distributed.Term
// ALONE: return
// ALONE-LABEL: func.func @scan_held
// ALONE: distributed.Term
// ALONE: return
// ALONE_STATS: ManifestUnitsPass
// ALONE_STATS-NEXT: (S) 0 units-cached
// ALONE_STATS-NEXT: (S) 1 units-solved
// ALONE_STATS: ManifestUnitsPass
// ALONE_STATS-NEXT: (S) 0 units-cached
// ALONE_STATS-NEXT: (S) 1 units-solved
// ALONE_STATS: ManifestUnitsPass
// ALONE_STATS-NEXT: (S) 0 units-cached
// ALONE_STATS-NEXT: (S) 1 units-solved

// cached: after a solve-mode price at the same key in the same context, the
// pass reads the unit level of the cost cache instead of deriving again.
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-kernel-costs="unit-plans=sparse unit-budget-doublings=0" --distributed-manifest-units="unit-plans=sparse unit-budget-doublings=0" --mlir-pass-statistics --mlir-pass-statistics-display=list %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CACHED
// CACHED: ManifestUnitsPass
// CACHED-NEXT: (S) 1 units-cached
// CACHED-NEXT: (S) 0 units-solved
// CACHED: ManifestUnitsPass
// CACHED-NEXT: (S) 1 units-cached
// CACHED-NEXT: (S) 0 units-solved
// CACHED: ManifestUnitsPass
// CACHED-NEXT: (S) 1 units-cached
// CACHED-NEXT: (S) 0 units-solved

// pipeline: through the whole lowering pipeline no term, kernel or abstract
// collective is left, and check-lowered-units compares each unit's term
// kernels with the plan it was priced at, with the pieces the manifest prices
// it with.
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-search-lowering-pipeline="unit-plans=sparse unit-budget-doublings=0 check-lowered-units=true" %s 2>%t.check | FileCheck %s --check-prefix=PIPELINE --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective
// RUN: FileCheck %s --check-prefix=CHECKED --implicit-check-not=error < %t.check
// PIPELINE-LABEL: func.func @fft_held
// PIPELINE: return
// PIPELINE-LABEL: func.func @sort_held
// PIPELINE: return
// PIPELINE-LABEL: func.func @scan_held
// PIPELINE: return
// CHECKED: remark: check-lowered-units: unit 0: {{[1-9][0-9]*}} terms compared with their priced plan
// CHECKED: remark: check-lowered-units: unit 0: {{[1-9][0-9]*}} terms compared with their priced plan
// CHECKED: remark: check-lowered-units: unit 0: {{[1-9][0-9]*}} terms compared with their priced plan

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @fft_held(%g: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh#0 : !p0 <2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!p0, 2, 1>)
  %f3 = axis.factor %mesh#1 : !p1 <2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!p1, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %in = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!p0, 2, 1>, %f3 : !axis.axis_factor<!p1, 2, 1>)
  %out = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>, %f2 : !axis.axis_factor<!p0, 2, 1>, %f3 : !axis.axis_factor<!p1, 2, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%in : !axis.factor_group<16>) : tensor<16xcomplex<f32>> -> tensor<1xcomplex<f32>>
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 5, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 5, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  %r = distributed.CastLocalToGlobal %y axes (%out : !axis.factor_group<16>) : tensor<1xcomplex<f32>> -> tensor<16xcomplex<f32>>
  return %r : tensor<16xcomplex<f32>>
}

// -----

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @sort_held(%g: tensor<16xf32>) -> tensor<16xf32> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %f0 = axis.factor %mesh#0 : !p0 <2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %f1 = axis.factor %mesh#1 : !p1 <2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!p1, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 4 : <4>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %whole = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!p1, 2, 1>, %f2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%whole : !axis.factor_group<16>) : tensor<16xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<16xf32>):
    %t = distributed.Term "sort"(%arg0) roles <([i])->([i]) {i=16}> {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2]] : unreduced_axes = []>]>} : (tensor<16xf32>) -> tensor<16xf32>
    distributed.DistributedYield (%t : tensor<16xf32>)
  } {distributed.derivation_unit}
  %y = distributed.CastLocalToGlobal %r axes (%whole : !axis.factor_group<16>) : tensor<1xf32> -> tensor<16xf32>
  return %y : tensor<16xf32>
}

// -----

!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0]
func.func @scan_held(%g: tensor<16xf32>) -> tensor<16xf32> {
  %mesh = distributed.GetPhysicalMeshAxes @mesh : !p0
  %f0 = axis.factor %mesh : !p0 <2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %whole = axis.product (%f0 : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %x = distributed.CastGlobalToLocal %g axes (%whole : !axis.factor_group<16>) : tensor<16xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%x : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<8>) {
  ^bb0(%arg0: tensor<16xf32>):
    %t = distributed.Term "scan"(%arg0) roles <([i])->([i]) {i=16}> params {monoid = "add"} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>} : (tensor<16xf32>) -> tensor<16xf32>
    distributed.DistributedYield (%t : tensor<16xf32>)
  } {distributed.derivation_unit}
  %y = distributed.CastLocalToGlobal %r axes (%whole : !axis.factor_group<16>) : tensor<1xf32> -> tensor<16xf32>
  return %y : tensor<16xf32>
}
