// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=2,3;0,1 widen=1" %s 2>&1 >/dev/null | FileCheck --check-prefix=WIDEN %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=2,3;0,1 widen=1 prune=check" %s 2>&1 >/dev/null | FileCheck --check-prefix=WIDEN %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=2,3;0,1 widen=1 relayout-key=check" %s 2>&1 >/dev/null | FileCheck --check-prefix=WIDEN %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=2,3;0,1 widen=1 tables=check" %s 2>&1 >/dev/null | FileCheck --check-prefixes=WIDEN,TABLES %s

// A 16-point fft on a 2x2 mesh, both ends (2)(2)(2@0)(2@1): 4 positions, 2
// mask digits. Over [2 3] and [0 1] every legal plan uses both layouts: the
// first run consumes position 0, which [0 1] holds, and the last consumes
// position 3, which [2 3] holds. Their one-digit changes (each mask digit to
// nothing or another position, swapping with the mask digit holding it) are
// 7 each with [2 1] and [0 3] in both, so 12 distinct changes, which with the
// 2 originals make a widened alphabet of 14 layouts.
// Every round's solve is re-priced, and the plan and solve line are those of
// the cheaper of the two solves. Under prune=check every round's solve fails
// unless the pruned and unpruned DPs agree at every state, and under
// relayout-key=check unless every relayout prices and plans by its own
// tensors as by its pattern. Under tables=check every round's table fails
// unless its alphabet, slice sources and run prices are those the round
// builds on its own; the widened round finds the first round's layouts' runs
// already priced.
// WIDEN: remark: flat plan: runs {{[0-9]+}} cost {{[0-9.]+}}
// WIDEN: solve: states {{[0-9]+}} cost {{[0-9.]+}} re-price {{[0-9.]+}}
// WIDEN-NEXT: widen: rounds 1 layouts 14 cost {{[0-9.]+}} -> {{[0-9.]+}}
// TABLES-NEXT: tables: run keys 1 columns priced {{[0-9]+}} reused {{[1-9][0-9]*}}

// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=2,3;0,1 widen=1 max-replicated=0" %s 2>&1 >/dev/null | FileCheck --check-prefix=INJECTIVE %s

// The same under a budget replicating no mask digit: the four changes to
// nothing are dropped, so the widened winner replicates nothing.
// INJECTIVE: remark: flat plan: runs {{[0-9]+}} cost {{[0-9.]+}}
// INJECTIVE: peak: replication 0
// INJECTIVE-NEXT: solve: states {{[0-9]+}} cost {{[0-9.]+}} re-price {{[0-9.]+}}
// INJECTIVE-NEXT: widen: rounds 1 layouts 10 cost {{[0-9.]+}} -> {{[0-9.]+}}

// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=2,3;0,1 widen=1 max-replicated=0" %s 2> %t.widen >/dev/null
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=0,1;0,2;0,3;1,0;1,3;2,0;2,1;2,3;3,1;3,2 brute-force=true" %s 2> %t.exact >/dev/null
// RUN: cat %t.widen %t.exact | FileCheck --check-prefix=EXACT %s

// The injective widening's winner is the minimum over the alphabet it widened
// to: the brute force over those 10 layouts ([2 3], [0 1] and their 8
// distinct injective changes) finds no cheaper plan.
// EXACT: widen: rounds 1 layouts 10 cost {{[0-9.]+}} -> [[COST:[0-9.]+]]
// EXACT: brute force: plans {{[0-9]+}} minimum [[COST]]

// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=2,3;0,1" %s 2>&1 >/dev/null | FileCheck --check-prefix=NO-WIDEN %s

// Without `widen` the solve is not widened and prints no widen line.
// NO-WIDEN: solve: states 10 cost {{[0-9.]+}} re-price {{[0-9.]+}}
// NO-WIDEN-NOT: widen:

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
