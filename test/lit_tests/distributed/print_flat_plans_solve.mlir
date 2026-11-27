// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans %s 2>&1 >/dev/null | FileCheck --check-prefix=SOLVE %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="prune=check" %s 2>&1 >/dev/null | FileCheck --check-prefixes=SOLVE,PRUNED %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="relayout-key=check" %s 2>&1 >/dev/null | FileCheck --check-prefix=SOLVE %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="relayout-key=off" %s 2>&1 >/dev/null | FileCheck --check-prefix=SOLVE %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="tables=check" %s 2>&1 >/dev/null | FileCheck --check-prefix=SOLVE %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="term-key=check" %s 2>&1 >/dev/null | FileCheck --check-prefix=SOLVE %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="term-key=off" %s 2>&1 >/dev/null | FileCheck --check-prefix=SOLVE %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="max-bytes=1 tables=check" %s 2>&1 >/dev/null | FileCheck --check-prefix=NONE %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="settings=1 relayout-key=off" %s 2> %t.off >/dev/null
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="settings=1 relayout-key=check" %s 2> %t.check >/dev/null
// RUN: cat %t.off %t.check | awk '/ remark: settings / { for (i = 1; i <= NF; i++) { if ($i == "forms") forms[++runs] = $(i + 1); if ($i == "patterns") patterns = $(i + 1); if ($i == "checked") checked = $(i + 1) } } END { print "patterns", (patterns < forms[1] ? "below" : "not below"), "full keys, checked", checked }' | FileCheck --check-prefix=PATTERNS %s

// Without `plan`, the pass solves each unit over every injective layout. A
// 64-point fft on a 2x2 mesh, both ends (2)(2)(2)(2)(2@0)(2@1): 7 lattice
// points and 6 x 5 = 30 layouts give 210 states. The solution is a legal flat
// plan, and its re-price ran: the solve fails unless the winner priced term
// by term agrees with the DP's cost. Which plan wins is the prices' choice.
// SOLVE: remark: flat plan: runs {{[0-9]+}} cost {{[0-9.]+}}
// SOLVE-NEXT: mask digits [0 1] in [4 5] out [1 0]
// SOLVE: derivation block(
// SOLVE-NEXT: peak: replication 0 bytes 128
// SOLVE-NEXT: solve: states 210 cost {{[0-9.]+}} re-price {{[0-9.]+}}

// Under prune=check the pruned and unpruned DPs agree at every state (the
// pass fails otherwise), and the floor bound skips some changes the unpruned
// DP prices.
// PRUNED-SAME: changes {{[0-9]+}} pruned {{[1-9][0-9]*}}

// Under relayout-key=check every relayout priced by a pattern another
// relayout met first is priced by its own tensors too, and the pass fails on
// any difference in price or steps. The solve prices fewer patterns than
// relayout-key=off builds forms by full key, and compares some relayouts.
// PATTERNS: patterns below full keys, checked {{[1-9][0-9]*}}

// Under tables=check the solve's table fails unless its alphabet, slice
// sources and run prices are those it builds on its own probes.

// Under term-key=check every term priced from another assignment with its
// canonical key is priced at its own assignment too, and the pass fails on
// any difference; term-key=off lowers every assignment. Both solve alike.

// A byte budget no layout fits leaves an empty alphabet, so no plan; check
// compares the two empty tables.
// NONE: remark: flat plan: none legal over the alphabet

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
module {
distributed.PhysicalMesh @mesh device_target "cpu" axes [!p0, !p1]
func.func @e3(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l1 = distributed.DeviceLocalAxis 2 : <2>
  %f1 = axis.factor %l1 : !distributed.device_local_axis<2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l2 = distributed.DeviceLocalAxis 2 : <2>
  %f2 = axis.factor %l2 : !distributed.device_local_axis<2><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 2 : <2>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<2><2, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f4 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.physical_comm_axis<2, 2>, 2, 1>)
  %f5 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 2 : <2>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<2><2, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l7 = distributed.DeviceLocalAxis 2 : <2>
  %f7 = axis.factor %l7 : !distributed.device_local_axis<2><2, 1>
  %s7 = axis.product (%f7 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l8 = distributed.DeviceLocalAxis 2 : <2>
  %f8 = axis.factor %l8 : !distributed.device_local_axis<2><2, 1>
  %s8 = axis.product (%f8 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l9 = distributed.DeviceLocalAxis 2 : <2>
  %f9 = axis.factor %l9 : !distributed.device_local_axis<2><2, 1>
  %s9 = axis.product (%f9 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[6, 7, 8, 9, 4, 5]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<2>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<2>, %s7 : !axis.factor_group<2>, %s8 : !axis.factor_group<2>, %s9 : !axis.factor_group<2>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = FFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4, 5]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[6, 7, 8, 9, 4, 5]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
}
