// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=2,3;3,2;1,0;0,1;0,2;3,1 brute-force=true" %s 2>&1 >/dev/null | FileCheck --check-prefix=BRUTE-FORCE %s

// A 16-point fft on a 2x2 mesh, both ends (2)(2)(2@0)(2@1): 4 positions, 5
// lattice points. The pass prices every legal flat plan over the six layouts
// term by term and fails unless the solve's cost is their minimum. Counting
// the plans by hand: a run of one position may take the 3 layouts that avoid
// it, a run of positions 0-1 or 2-3 takes 2 and one of 1-2 none, and no
// layout avoids three positions, so the paths 1-1-1-1, 1-1-2, 1-2-1, 2-1-1
// and 2-2 give 3*3*3*3 + 3*3*2 + 3*0*3 + 2*3*3 + 2*2 = 121.
// BRUTE-FORCE: remark: flat plan: runs {{[0-9]+}} cost {{[0-9.]+}}
// BRUTE-FORCE: solve: states 30 cost {{[0-9.]+}} re-price {{[0-9.]+}}
// BRUTE-FORCE-NEXT: brute force: plans 121 minimum {{[0-9.]+}}

// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=1,2 brute-force=true" %s 2>&1 >/dev/null | FileCheck --check-prefix=NONE %s

// Over the one layout [1 2], every run consuming position 1 or 2 is illegal,
// so no flat plan is: the solve and the brute force both find none.
// NONE: remark: flat plan: none legal over the alphabet
// NONE-NEXT: solve: states 5 cost inf
// NONE-NEXT: brute force: plans 0 minimum inf

// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=2,3;1,0;-,-;-,0;3,- brute-force=true" %s 2>&1 >/dev/null | FileCheck --check-prefix=REPLICATED %s

// Two injective layouts, the decline and two replicating one mask digit: the
// solve equals the brute force over replicated layouts too. [- -] avoids
// every run's positions, [- 0] those without position 0 and [3 -] those
// without position 3, which gives 265 legal plans.
// REPLICATED: remark: flat plan: runs {{[0-9]+}} cost {{[0-9.]+}}
// REPLICATED: solve: states 25 cost {{[0-9.]+}} re-price {{[0-9.]+}}
// REPLICATED-NEXT: brute force: plans 265 minimum {{[0-9.]+}}

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @b16(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f2 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f3 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[4, 5, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[4, 5, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
