// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-manifest-units=unit-plans=fixed %s | FileCheck %s --implicit-check-not=distributed.derivation_unit

// distributed-manifest-units replaces each derivation unit by its fixed plan:
// one kernel per dft or twiddle term, holding the term as a distributed.Term
// over slots that bind every digit of the term's assignment by SSA, and one
// edge collective per run of relayouts. Values between kernels are in their
// producer's view; each kernel's prologue reshapes and transposes its operand
// to its term's view, and the last kernel's epilogue to the unit's output view.

// A 4x8 fft whose batch is held by mesh digit 1 and an input digit by mesh
// digit 0 (print_unit_plans: dft, twiddle, relayout, dft, twiddle, relayout,
// dft). The first kernel takes the unit's operand in the contract's view and
// regroups it into the first dft's (2)(2@0)(2)(2@1 2); the second needs no
// glue; each relayout is an edge between two kernels.
// CHECK-LABEL: func.func @fft2d_held_batch_and_input(
// CHECK-SAME: %[[UNIT_INPUT:.*]]: tensor<1x1xcomplex<f32>>)
// The input's own mesh axes, then the manifest's.
// CHECK: distributed.GetPhysicalMeshAxes @mesh4
// CHECK: %[[MESH:.*]]:2 = distributed.GetPhysicalMeshAxes @mesh4
// CHECK-NEXT: %[[FACTOR0:.*]] = axis.factor %[[MESH]]#0
// CHECK-NEXT: %[[SLOT0:.*]] = axis.product (%[[FACTOR0]] :
// CHECK-NEXT: %[[FACTOR1:.*]] = axis.factor %[[MESH]]#1
// CHECK-NEXT: %[[SLOT1:.*]] = axis.product (%[[FACTOR1]] :
// CHECK: %[[DFT0:.*]] = distributed.DistributedKernel (%[[UNIT_INPUT]] : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = {{\[\[1, 4\], \[2, 0, 3\]\]}}
// CHECK-NEXT: -> (tensor<1x1x1x1xcomplex<f32>>)
// CHECK-NEXT: axes (%[[SLOT0]] : !axis.factor_group<2>, %[[SLOT1]] : !axis.factor_group<2>,
// CHECK-NEXT: ^bb0(%[[ARG0:.*]]: tensor<4x8xcomplex<f32>>):
// CHECK-NEXT: %[[ATOMS:.*]] = stablehlo.reshape %[[ARG0]] {{.*}} : (tensor<4x8xcomplex<f32>>) -> tensor<2x2x2x2x2xcomplex<f32>>
// CHECK-NEXT: %[[PERMUTED:.*]] = stablehlo.transpose %[[ATOMS]], dims = [2, 3, 4, 0, 1]
// CHECK-NEXT: %[[VIEW:.*]] = stablehlo.reshape %[[PERMUTED]] {{.*}} -> tensor<2x2x2x4xcomplex<f32>>
// CHECK-NEXT: %[[TERM0:.*]] = distributed.Term "dft"(%[[VIEW]]) roles <([i, k, l, m])->([j, k, l, m]) {i=2, j=2, k=2, l=2, m=4}>
// CHECK-NEXT: distributed.DistributedYield (%[[TERM0]] : tensor<2x2x2x4xcomplex<f32>>)
// CHECK-NEXT: } {distributed.derivation_term = array<i64: 0, 0>}
// CHECK: %[[TWIDDLE1:.*]] = distributed.DistributedKernel (%[[DFT0]] : tensor<1x1x1x1xcomplex<f32>>)
// CHECK: ^bb0(%[[ARG1:.*]]: tensor<2x2x2x4xcomplex<f32>>):
// CHECK-NEXT: distributed.Term "twiddle"(%[[ARG1]]) roles <([i, j, k, l])->([i, j, k, l]) {i=2, j=2, k=2, l=4}>
// CHECK: } {distributed.derivation_term = array<i64: 0, 1>}
// CHECK: %[[EDGE2:.*]] = distributed.Collective %[[TWIDDLE1]] : tensor<1x1x1x1xcomplex<f32>>
// CHECK-NEXT: %[[MOVED2:.*]] = distributed.Await %[[EDGE2]] {distributed.derivation_term = array<i64: 0, 2>}
// CHECK: distributed.DistributedKernel (%[[MOVED2]] : tensor<1x1x1x1xcomplex<f32>>)
// CHECK: distributed.Term "dft"
// CHECK: } {distributed.derivation_term = array<i64: 0, 3>}
// CHECK: distributed.Term "twiddle"
// CHECK: } {distributed.derivation_term = array<i64: 0, 4>}
// CHECK: distributed.Collective
// CHECK-NEXT: %[[MOVED5:.*]] = distributed.Await %{{.*}} {distributed.derivation_term = array<i64: 0, 5>}
// The last kernel converts the last dft's (2)(4)(2@1 2) back to the contract's
// output view: batch (2@1 2), then the transformed (2)(4).
// CHECK: %[[DFT6:.*]] = distributed.DistributedKernel (%[[MOVED5]] : tensor<1x1x1xcomplex<f32>>)
// CHECK-NEXT: -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = {{\[\[1, 7\], \[5, 6\]\]}}
// CHECK: %[[TERM6:.*]] = distributed.Term "dft"
// CHECK-NEXT: %[[OUTPUT_ATOMS:.*]] = stablehlo.reshape %[[TERM6]] {{.*}} -> tensor<2x4x2x2xcomplex<f32>>
// CHECK-NEXT: %[[OUTPUT_PERMUTED:.*]] = stablehlo.transpose %[[OUTPUT_ATOMS]], dims = [2, 3, 0, 1]
// CHECK-NEXT: %[[OUTPUT:.*]] = stablehlo.reshape %[[OUTPUT_PERMUTED]] {{.*}} -> tensor<4x8xcomplex<f32>>
// CHECK-NEXT: distributed.DistributedYield (%[[OUTPUT]] : tensor<4x8xcomplex<f32>>)
// CHECK-NEXT: } {distributed.derivation_term = array<i64: 0, 6>}
// CHECK-NEXT: return %[[DFT6]]

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_held_batch_and_input(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %f0 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!p1, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f3 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f3 : !axis.axis_factor<!p0, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 4 : <4>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<4><4, 1>
  %s5 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}


// -----

// The same fft with its output held and its input local. The plan's first
// relayout moves nothing, so the twiddle's kernel feeds the next dft's directly;
// the second becomes the one edge.
// CHECK-LABEL: func.func @fft2d_held_output
// CHECK: } {distributed.derivation_term = array<i64: 0, 0>}
// CHECK: %[[TWIDDLE1:.*]] = distributed.DistributedKernel
// CHECK: } {distributed.derivation_term = array<i64: 0, 1>}
// CHECK-NOT: distributed.Collective
// CHECK: distributed.DistributedKernel (%[[TWIDDLE1]] :
// CHECK: } {distributed.derivation_term = array<i64: 0, 3>}
// CHECK: } {distributed.derivation_term = array<i64: 0, 4>}
// CHECK: distributed.Collective
// CHECK-NEXT: distributed.Await %{{.*}} {distributed.derivation_term = array<i64: 0, 5>}
// CHECK-NOT: distributed.Collective
// CHECK: } {distributed.derivation_term = array<i64: 0, 6>}
// CHECK-NEXT: return

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_held_output(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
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
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [4, 5]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}


// -----

// A fully local 4x8 fft, length [4, 8]: the base string admits the contract, so
// the unit is one kernel holding the dft term, with no relayout edge.
// CHECK-LABEL: func.func @fft2d_local
// CHECK: distributed.DistributedKernel
// CHECK: distributed.Term "dft"
// CHECK-NOT: distributed.Collective
// CHECK: } {distributed.derivation_term = array<i64: 0, 0>}
// CHECK-NEXT: return

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_local(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l1 = distributed.DeviceLocalAxis 8 : <8>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<8><8, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l2 = distributed.DeviceLocalAxis 4 : <4>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l3 = distributed.DeviceLocalAxis 8 : <8>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<8><8, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [4, 8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}

// -----

// A 4x8 fft, length [4, 8], whose input digit of extent 2 in the last dimension
// is held by mesh digit 0. A dft's output
// lists one dimension per atom, while the relayout after it groups the atoms of
// an fft dimension together, (2)(2 2 2)(2) -> (2)(8)(2): the dft's kernel
// converts into the relayout's input view in its epilogue, and the edge runs at
// that view.
// CHECK-LABEL: func.func @fft2d_held_input_regrouped
// CHECK: } {distributed.derivation_term = array<i64: 0, 7>}
// CHECK: %[[DFT9:.*]] = distributed.DistributedKernel
// CHECK: %[[TERM9:.*]] = distributed.Term "dft"
// CHECK-NEXT: %[[PERMUTED9:.*]] = stablehlo.transpose %[[TERM9]], dims = [4, 0, 1, 2, 3]
// CHECK-NEXT: %[[GROUPED9:.*]] = stablehlo.reshape %[[PERMUTED9]] {{.*}} -> tensor<2x8x2xcomplex<f32>>
// CHECK-NEXT: distributed.DistributedYield (%[[GROUPED9]] : tensor<2x8x2xcomplex<f32>>)
// CHECK-NEXT: } {distributed.derivation_term = array<i64: 0, 9>}
// CHECK: %[[EDGE10:.*]] = distributed.Collective %[[DFT9]] : tensor<1x1x1xcomplex<f32>>
// CHECK-NEXT: %[[MOVED10:.*]] = distributed.Await %[[EDGE10]] {distributed.derivation_term = array<i64: 0, 10>}
// CHECK-NEXT: distributed.DistributedKernel (%[[MOVED10]] : tensor<1x1x1xcomplex<f32>>)
// CHECK: ^bb0(%[[ARG11:.*]]: tensor<2x8x2xcomplex<f32>>):
// CHECK-NEXT: distributed.Term "dft"(%[[ARG11]])
// CHECK: } {distributed.derivation_term = array<i64: 0, 11>}
// CHECK-NEXT: return

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @fft2d_held_input_regrouped(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %fm = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %s1 = axis.product (%fm : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l2 = distributed.DeviceLocalAxis 4 : <4>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l3 = distributed.DeviceLocalAxis 8 : <8>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<8><8, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [4, 8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1x1xcomplex<f32>>
}

// -----

// Two units in a chain, each with a held digit so each is a multi-kernel
// chain: each is manifested with its own ordinal, and the second unit's first
// kernel takes the first unit's last kernel's result, which that kernel's
// epilogue left in the contract's layout.
// CHECK-LABEL: func.func @two_units_chained
// CHECK: %[[EDGE0:.*]] = distributed.Await {{.*}}distributed.derivation_term = array<i64: 0, 10>
// CHECK-NEXT: %[[LAST0:.*]] = distributed.DistributedKernel (%[[EDGE0]] :
// CHECK: } {distributed.derivation_term = array<i64: 0, 11>}
// CHECK: %[[FIRST1:.*]] = distributed.DistributedKernel (%[[LAST0]] : tensor<1x1xcomplex<f32>>)
// CHECK: } {distributed.derivation_term = array<i64: 1, 0>}
// CHECK: distributed.DistributedKernel (%[[FIRST1]] : tensor<1x1x1xcomplex<f32>>)
// CHECK: } {distributed.derivation_term = array<i64: 1, 1>}
// CHECK: %[[EDGE1:.*]] = distributed.Await {{.*}}distributed.derivation_term = array<i64: 1, 10>
// CHECK-NEXT: %[[LAST1:.*]] = distributed.DistributedKernel (%[[EDGE1]] :
// CHECK: } {distributed.derivation_term = array<i64: 1, 11>}
// CHECK-NEXT: return %[[LAST1]]

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @two_units_chained(%x: tensor<1x1xcomplex<f32>>) -> tensor<1x1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 4 : <4>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<4><4, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %fm = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %s1 = axis.product (%fm : !axis.axis_factor<!p0, 2, 1>, %f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l2 = distributed.DeviceLocalAxis 4 : <4>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<4><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l3 = distributed.DeviceLocalAxis 8 : <8>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<8><8, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<8>, 8, 1>)
  %l4 = distributed.DeviceLocalAxis 4 : <4>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<4><4, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %fn = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %l5 = distributed.DeviceLocalAxis 4 : <4>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<4><4, 1>
  %s5 = axis.product (%fn : !axis.axis_factor<!p1, 2, 1>, %f5 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<4>, %s1 : !axis.factor_group<8>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [4, 8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  %z = distributed.DistributedKernel (%y : tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>
    -> (tensor<1x1xcomplex<f32>>) <[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>
    axes (%s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<8>, %s4 : !axis.factor_group<4>, %s5 : !axis.factor_group<8>) {
  ^bb0(%arg: tensor<4x8xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [4, 8] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0], [1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[2], [3]] : unreduced_axes = []>]>} : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4x8xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %z : tensor<1x1xcomplex<f32>>
}

// -----

// A 64-point fft on the 16-device mesh (axes of extent 4) with its output held
// by both mesh axes. The term kernels bind the mesh in prime digits: each axis
// of extent 4 is two sub-factors, <2, 2> and <2, 1>, of one GetPhysicalMeshAxes
// result, and the first kernel takes the unit's operand, which is local.
// CHECK-LABEL: func.func @fft64_held_output_4x4(
// The input's own mesh axes, then the manifest's.
// CHECK: distributed.GetPhysicalMeshAxes @mesh16
// CHECK: %[[MESH:.*]]:2 = distributed.GetPhysicalMeshAxes @mesh16
// CHECK: %[[F0H:.*]] = axis.factor %[[MESH]]#0 : !distributed.physical_comm_axis<4, 4><2, 2>
// CHECK-NEXT: %[[S0H:.*]] = axis.product (%[[F0H]] :
// CHECK-NEXT: %[[F0L:.*]] = axis.factor %[[MESH]]#0 : !distributed.physical_comm_axis<4, 4><2, 1>
// CHECK-NEXT: %[[S0L:.*]] = axis.product (%[[F0L]] :
// CHECK-NEXT: %[[F1H:.*]] = axis.factor %[[MESH]]#1 : !distributed.physical_comm_axis<4, 1><2, 2>
// CHECK-NEXT: %[[S1H:.*]] = axis.product (%[[F1H]] :
// CHECK-NEXT: %[[F1L:.*]] = axis.factor %[[MESH]]#1 : !distributed.physical_comm_axis<4, 1><2, 1>
// CHECK-NEXT: %[[S1L:.*]] = axis.product (%[[F1L]] :
// The first term kernel takes the unit's operand and binds those four sub-factors.
// CHECK: distributed.DistributedKernel (%{{.*}} : tensor<1xcomplex<f32>>)
// CHECK: axes (%[[S0H]] : {{.*}}, %[[S0L]] : {{.*}}, %[[S1H]] : {{.*}}, %[[S1L]] : {{.*}}
// CHECK: distributed.Term "dft"
// CHECK: } {distributed.derivation_term = array<i64: 0, 0>}
!p0 = !distributed.physical_comm_axis<4, 4>
!p1 = !distributed.physical_comm_axis<4, 1>
distributed.PhysicalMesh @mesh16 device_target "cpu" axes [!p0, !p1]
func.func @fft64_held_output_4x4(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh16 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 64 : <64>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<64><64, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<64>, 64, 1>)
  %l1 = distributed.DeviceLocalAxis 4 : <4>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<4><4, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %f2 = axis.factor %mesh#0 : !distributed.physical_comm_axis<4, 4><4, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!p0, 4, 1>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<4, 1><4, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!p1, 4, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<64>, %s1 : !axis.factor_group<4>, %s2 : !axis.factor_group<4>, %s3 : !axis.factor_group<4>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 2, 3]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}

