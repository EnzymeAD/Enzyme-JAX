// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans %s 2>&1 >/dev/null | FileCheck --check-prefix=INJECTIVE %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="replicated=true" %s 2>&1 >/dev/null | FileCheck --check-prefix=REPLICATED %s

// A 4-point fft on a 2x2x2 mesh, in (2@0)(2@1) out (2@1)(2@0), mesh digit 2
// holding nothing on either end: 2 positions for 3 mask digits.

// No layout holds a distinct position on every mask digit, so the injective
// alphabet is empty and no plan is legal.
// INJECTIVE: remark: flat plan: none legal over the alphabet
// INJECTIVE-NEXT: solve: states 0 cost inf

// With replication there are 3 x 2 + 3 x 2 + 1 = 13 layouts over 3 lattice
// points, and every plan replicates a mask digit.
// REPLICATED: remark: flat plan: runs {{[0-9]+}} cost {{[0-9.]+}}
// REPLICATED: peak: replication {{[1-9]}} bytes {{[0-9]+}}
// REPLICATED-NEXT: solve: states 39 cost {{[0-9.]+}} re-price {{[0-9.]+}}

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2]
func.func @k4(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %f0 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %f1 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f2 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[1, 0]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<4xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [4] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[1, 0]] : unreduced_axes = []>]>} : (tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<4xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
