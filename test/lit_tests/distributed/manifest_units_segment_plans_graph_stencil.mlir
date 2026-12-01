// RUN: enzymexlamlir-opt --split-input-file --verify-each "--distributed-manifest-units=segment-plan=base|-" %s | FileCheck %s --check-prefix=BASE --implicit-check-not=distributed.derivation_unit
// RUN: enzymexlamlir-opt --split-input-file --verify-each "--distributed-manifest-units=segment-plan=tblock,base,base|-" %s | FileCheck %s --check-prefix=TBLOCK --implicit-check-not=distributed.derivation_unit
// RUN: enzymexlamlir-opt --split-input-file --verify-each "--distributed-search-lowering-pipeline=segment-plan=tblock,base,base|- check-lowered-units=true" %s 2>%t.checked | FileCheck %s --check-prefix=PER-DEVICE --implicit-check-not=distributed.Term --implicit-check-not=distributed.DistributedKernel --implicit-check-not=distributed.Collective
// RUN: FileCheck %s --check-prefix=CHECKED --implicit-check-not=error < %t.checked

// Stencils of radius 1 and four steps: terms with two inputs. The first two
// splits are 8x8 data and a 3x3 kernel held nowhere on a mesh of one two-way
// axis; the third is 64x4 data and a 1-D kernel of 3 on a three-way axis.
// Each plan applies to every split, and each split checks one; a case ends at
// the next split's label, since SSA names repeat from split to split.

// The base step is one kernel reading both of the unit's operands.
// BASE-LABEL: func.func @lower_stencil_base_two_operands
// BASE-NOT: distributed.Collective
// BASE: %[[DATA:.*]] = distributed.CastGlobalToLocal
// BASE: %[[KERNEL:.*]] = distributed.CastGlobalToLocal
// BASE: %[[OUT:.*]] = distributed.DistributedKernel (%[[DATA]] : {{.*}}, %[[KERNEL]] :
// BASE: distributed.Term "stencil"
// BASE-NOT: distributed.DistributedKernel
// BASE-NOT: distributed.Collective
// BASE: distributed.CastLocalToGlobal %[[OUT]]
// BASE-LABEL: func.func @lower_stencil_tblock_shared_kernel

// tblock splits the steps into two blocks of two: one kernel per block, each
// reading the unit's kernel operand, the second the first's result, with no
// edge between them.
// TBLOCK-LABEL: func.func @lower_stencil_tblock_shared_kernel
// TBLOCK-NOT: distributed.Collective
// TBLOCK: %[[DATA:.*]] = distributed.CastGlobalToLocal
// TBLOCK: %[[KERNEL:.*]] = distributed.CastGlobalToLocal
// TBLOCK: %[[FIRST:.*]] = distributed.DistributedKernel (%[[DATA]] : {{.*}}, %[[KERNEL]] :
// TBLOCK: distributed.Term "stencil"{{.*}}steps = 2
// TBLOCK: %[[SECOND:.*]] = distributed.DistributedKernel (%[[FIRST]] : {{.*}}, %[[KERNEL]] :
// TBLOCK: distributed.Term "stencil"{{.*}}steps = 2
// TBLOCK-NOT: distributed.Collective
// TBLOCK: distributed.CastLocalToGlobal %[[SECOND]]
// TBLOCK-LABEL: func.func @lower_stencil_moving_kernel_end

// A 1-D kernel the contract holds on a three-way mesh digit and a plan that
// holds nothing: input end 1 gathers the kernel once, tagged after the two
// terms (2 + 1), and both blocks' kernels read the gathered kernel.
// TBLOCK: %[[DATA:.*]] = distributed.CastGlobalToLocal
// TBLOCK: distributed.Collective
// TBLOCK-NEXT: %[[KERNEL:.*]] = distributed.Await {{.*}} {distributed.derivation_term = array<i64: 0, 3>}
// TBLOCK-NEXT: %[[FIRST:.*]] = distributed.DistributedKernel (%[[DATA]] : {{.*}}, %[[KERNEL]] :
// TBLOCK-NOT: distributed.Collective
// TBLOCK: distributed.DistributedKernel (%[[FIRST]] : {{.*}}, %[[KERNEL]] :
// TBLOCK-NOT: distributed.Collective
// TBLOCK: return

// Through the search's lowering pipeline, tblock lowers per device and
// check-lowered-units finds both kernels of each split lowered as they were
// priced.
// PER-DEVICE-LABEL: func.func @lower_stencil_base_two_operands
// PER-DEVICE-LABEL: func.func @lower_stencil_tblock_shared_kernel
// PER-DEVICE-LABEL: func.func @lower_stencil_moving_kernel_end
// CHECKED-COUNT-3: check-lowered-units: unit 0: 2 terms compared with their priced plan

!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0]
func.func @lower_stencil_base_two_operands(%ga: tensor<8x8xf32>, %gk: tensor<3x3xf32>) -> tensor<8x8xf32> {
  %l0 = distributed.DeviceLocalAxis 8 : <8>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<8><8, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l2 = distributed.DeviceLocalAxis 3 : <3>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<3><3, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l3 = distributed.DeviceLocalAxis 3 : <3>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<3><3, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %a = distributed.CastGlobalToLocal %ga axes (%s0 : !axis.factor_group<8>, %s1 : !axis.factor_group<8>) : tensor<8x8xf32> -> tensor<1x1xf32>
  %k = distributed.CastGlobalToLocal %gk axes (%s2 : !axis.factor_group<3>, %s3 : !axis.factor_group<3>) : tensor<3x3xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%a : tensor<1x1xf32>, %k : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<8>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<3>, %s3 : !axis.factor_group<3>) {
  ^bb0(%arg0: tensor<8x8xf32>, %arg1: tensor<3x3xf32>):
    %t = distributed.Term "stencil"(%arg0, %arg1) roles <([i, j], [k, l])->([i, j]) {i=8, j=8, k=3, l=3}> params {radius = 1, steps = 4} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<8x8xf32>, tensor<3x3xf32>) -> tensor<8x8xf32>
    distributed.DistributedYield (%t : tensor<8x8xf32>)
  } {distributed.derivation_unit}
  %y = distributed.CastLocalToGlobal %r axes (%s0 : !axis.factor_group<8>, %s1 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<8x8xf32>
  return %y : tensor<8x8xf32>
}

// -----

!p0 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0]
func.func @lower_stencil_tblock_shared_kernel(%ga: tensor<8x8xf32>, %gk: tensor<3x3xf32>) -> tensor<8x8xf32> {
  %l0 = distributed.DeviceLocalAxis 8 : <8>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<8><8, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l2 = distributed.DeviceLocalAxis 3 : <3>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<3><3, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %l3 = distributed.DeviceLocalAxis 3 : <3>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<3><3, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<3>, 3, 1>)
  %a = distributed.CastGlobalToLocal %ga axes (%s0 : !axis.factor_group<8>, %s1 : !axis.factor_group<8>) : tensor<8x8xf32> -> tensor<1x1xf32>
  %k = distributed.CastGlobalToLocal %gk axes (%s2 : !axis.factor_group<3>, %s3 : !axis.factor_group<3>) : tensor<3x3xf32> -> tensor<1x1xf32>
  %r = distributed.DistributedKernel (%a : tensor<1x1xf32>, %k : tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<8>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<3>, %s3 : !axis.factor_group<3>) {
  ^bb0(%arg0: tensor<8x8xf32>, %arg1: tensor<3x3xf32>):
    %t = distributed.Term "stencil"(%arg0, %arg1) roles <([i, j], [k, l])->([i, j]) {i=8, j=8, k=3, l=3}> params {radius = 1, steps = 4} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>, <dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>} : (tensor<8x8xf32>, tensor<3x3xf32>) -> tensor<8x8xf32>
    distributed.DistributedYield (%t : tensor<8x8xf32>)
  } {distributed.derivation_unit}
  %y = distributed.CastLocalToGlobal %r axes (%s0 : !axis.factor_group<8>, %s1 : !axis.factor_group<8>) : tensor<1x1xf32> -> tensor<8x8xf32>
  return %y : tensor<8x8xf32>
}

// -----

!p0 = !distributed.physical_comm_axis<3, 1>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0]
func.func @lower_stencil_moving_kernel_end(%ga: tensor<64x4xf32>, %gk: tensor<3xf32>) -> tensor<64x4xf32> {
  %p0 = distributed.GetPhysicalMeshAxes @mesh : !p0
  %fp = axis.factor %p0 : !p0 <3, 1>
  %sp = axis.product (%fp : !axis.axis_factor<!p0, 3, 1>)
  %l0 = distributed.DeviceLocalAxis 64 : <64>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<64><64, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<64>, 64, 1>)
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %a = distributed.CastGlobalToLocal %ga axes (%s0 : !axis.factor_group<64>, %s1 : !axis.factor_group<4>) : tensor<64x4xf32> -> tensor<1x1xf32>
  %k = distributed.CastGlobalToLocal %gk axes (%sp : !axis.factor_group<3>) : tensor<3xf32> -> tensor<1xf32>
  %r = distributed.DistributedKernel (%a : tensor<1x1xf32>, %k : tensor<1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<1x1xf32>) #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [2]] : unreduced_axes = []>]>
    axes (%sp : !axis.factor_group<3>, %s0 : !axis.factor_group<64>, %s1 : !axis.factor_group<4>) {
  ^bb0(%arg0: tensor<64x4xf32>, %arg1: tensor<3xf32>):
    %t = distributed.Term "stencil"(%arg0, %arg1) roles <([i, j], [k])->([i, j]) {i=64, j=4, k=3}> params {radius = 1, steps = 4} {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [2]] : unreduced_axes = []>, <dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1], [2]] : unreduced_axes = []>]>} : (tensor<64x4xf32>, tensor<3xf32>) -> tensor<64x4xf32>
    distributed.DistributedYield (%t : tensor<64x4xf32>)
  } {distributed.derivation_unit}
  %y = distributed.CastLocalToGlobal %r axes (%s0 : !axis.factor_group<64>, %s1 : !axis.factor_group<4>) : tensor<1x1xf32> -> tensor<64x4xf32>
  return %y : tensor<64x4xf32>
}
