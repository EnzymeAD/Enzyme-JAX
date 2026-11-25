// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=1 order=forward links=true" %s 2> %t.forward1 >/dev/null
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=1 order=reverse links=true" %s 2> %t.reverse1 >/dev/null
// RUN: FileCheck --check-prefix=SHARED %s < %t.forward1
// RUN: awk '/ guide store: frontier / { for (i = 1; i <= NF; i++) if ($i == "frontier") key = $(i + 1); if ($0 ~ / built 1 /) { sub(/.* cap /, "cap "); print key, $0 } } $1 == "key" || $1 == "setting" || $1 == "member" { print key, $0 }' %t.forward1 | sort > %t.forward1.members
// RUN: awk '/ guide store: frontier / { for (i = 1; i <= NF; i++) if ($i == "frontier") key = $(i + 1); if ($0 ~ / built 1 /) { sub(/.* cap /, "cap "); print key, $0 } } $1 == "key" || $1 == "setting" || $1 == "member" { print key, $0 }' %t.reverse1 | sort > %t.reverse1.members
// RUN: diff %t.forward1.members %t.reverse1.members
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=2 order=forward links=true" %s 2> %t.forward2 >/dev/null
// RUN: enzymexlamlir-opt --verify-each --distributed-print-guide-store="stage=frontier rounds=1 samples=0 widen-rounds=1 tile-doublings=2 order=reverse links=true" %s 2> %t.reverse2 >/dev/null
// RUN: FileCheck --check-prefix=SHARED %s < %t.forward2
// RUN: awk '/ guide store: frontier / { for (i = 1; i <= NF; i++) if ($i == "frontier") key = $(i + 1); if ($0 ~ / built 1 /) { sub(/.* cap /, "cap "); print key, $0 } } $1 == "key" || $1 == "setting" || $1 == "member" { print key, $0 }' %t.forward2 | sort > %t.forward2.members
// RUN: awk '/ guide store: frontier / { for (i = 1; i <= NF; i++) if ($i == "frontier") key = $(i + 1); if ($0 ~ / built 1 /) { sub(/.* cap /, "cap "); print key, $0 } } $1 == "key" || $1 == "setting" || $1 == "member" { print key, $0 }' %t.reverse2 | sort > %t.reverse2.members
// RUN: diff %t.forward2.members %t.reverse2.members

// Two 16-point ffts on a 2x2x2 mesh whose three axes have different links,
// each holding a position on one mesh axis and replicated on the other two
// at both ends: @held_on_first_axis on the mesh's first axis,
// @held_on_last_axis on its last. The two share a key, whose lines for the
// replicated axes tie. In each order the other unit solves the frontier, at
// caps 1 and 2. The orders print the same frontiers, so ties in the solve
// break over the key's slots, independent of the solving unit's mask digits.

// The two units share one key, built once.
// SHARED-LABEL: remark: guide store: frontier 0 built 1 budget {{[0-9]+}} cap {{[12]}} solves
// SHARED: member 0
// SHARED-LABEL: remark: guide store: frontier 0 built 0 budget {{[0-9]+}} cap {{[12]}} solves 0

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<2, 2>
!p2 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1, !p2] {axis_bandwidths = [1.0e10, 2.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6, 3.0e-6]}
func.func @held_on_first_axis(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 4><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 4>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
func.func @held_on_last_axis(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:3 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1, !p2
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#2 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<16xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [16] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3]] : unreduced_axes = []>]>} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<16xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
