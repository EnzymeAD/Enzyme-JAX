// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="plan=6:-,-" %s 2>&1 >/dev/null | FileCheck --check-prefix=DECLINE %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="plan=2:-,-;6:0,1" %s 2>&1 >/dev/null | FileCheck --check-prefix=SLICE %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="plan=2:4,5;4:-,5;6:-,-" %s 2>&1 >/dev/null | FileCheck --check-prefix=GATHER %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=-,-" %s 2>&1 >/dev/null | FileCheck --check-prefix=DECLINE-ONLY %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="replicated=true" %s 2>&1 >/dev/null | FileCheck --check-prefix=EVERY %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="replicated=true prune=check" %s 2>&1 >/dev/null | FileCheck --check-prefix=EVERY %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="replicated=true relayout-key=check" %s 2>&1 >/dev/null | FileCheck --check-prefix=EVERY %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="layouts=-,-;0,1 prune=check" %s 2>&1 >/dev/null | FileCheck --check-prefix=SLICE-FIRST %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="replicated=true max-bytes=128" %s 2>&1 >/dev/null | FileCheck --check-prefix=BYTES-128 %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="replicated=true max-bytes=64" %s 2>&1 >/dev/null | FileCheck --check-prefix=BYTES-64 %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-flat-plans="replicated=true max-replicated=1" %s 2>&1 >/dev/null | FileCheck --check-prefix=REPLICATE-ONE %s

// Flat plans whose layouts replicate mask digits (`-`), on a 64-point
// complex<f32> fft on a 2x2 mesh, in [4 5] out [1 0]: 512 bytes in all, 128
// per device at an injective layout, 256 replicating one mask digit and 512
// replicating both.

// Decline: one run at the all-replicated layout, entered by a gather and left
// by a local slice, which moves nothing and is free.
// DECLINE: remark: flat plan: runs 1 cost {{[0-9.]+}}
// DECLINE: run 0 to 6 at [- -] cost {{[0-9.]+}}
// DECLINE-NEXT: leave [- -] -> [1 0] cost 0.000
// DECLINE: peak: replication 2 bytes 512

// A change from the all-replicated layout to a held one is a pure slice.
// SLICE: remark: flat plan: runs 2 cost {{[0-9.]+}}
// SLICE: change [- -] -> [0 1] cost 0.000
// SLICE: peak: replication 2 bytes 512

// A change replicating one held mask digit is a gather, which moves bytes.
// GATHER: remark: flat plan: runs 3 cost {{[0-9.]+}}
// GATHER: change [4 5] -> [- 5] cost {{[1-9][0-9.]*}}
// GATHER: peak: replication 2 bytes 512

// Over the decline alone, the solve's plan runs at [- -]: its last run leaves
// by a free slice. The re-price ran: the solve fails unless the winner
// priced term by term agrees with the DP's cost.
// DECLINE-ONLY: remark: flat plan: runs {{[0-9]+}} cost {{[0-9.]+}}
// DECLINE-ONLY: leave [- -] -> [1 0] cost 0.000
// DECLINE-ONLY: peak: replication 2 bytes 512
// DECLINE-ONLY-NEXT: solve: states 7 cost {{[0-9.]+}} re-price {{[0-9.]+}}

// Every layout: 30 injective, 2 x 6 replicating one mask digit and 1
// replicating both, 43 layouts over 7 lattice points. Under prune=check the
// pass fails unless the pruned and unpruned DPs agree at every state. Under
// relayout-key=check it fails unless gathers, slices and moves price and plan
// alike by pattern and by their own tensors.
// EVERY: remark: flat plan: runs {{[0-9]+}} cost {{[0-9.]+}}
// EVERY: solve: states 301 cost {{[0-9.]+}} re-price {{[0-9.]+}}

// The decline beside one held layout: at some points [- -] is consumed less
// than a launch below [0 1], so the change into [0 1] is cheapest as a slice
// from [- -], which a floor of one launch would skip. The pruned DP prices
// slices first, so under prune=check it still agrees with the unpruned one.
// SLICE-FIRST: solve: states 14 cost {{[0-9.]+}} re-price {{[0-9.]+}} changes {{[0-9]+}} pruned {{[0-9]+}}

// At most 128 bytes per device keeps the 30 injective layouts.
// BYTES-128: remark: flat plan: runs {{[0-9]+}} cost {{[0-9.]+}}
// BYTES-128: peak: replication 0 bytes 128
// BYTES-128-NEXT: solve: states 210 cost {{[0-9.]+}} re-price {{[0-9.]+}}

// No layout holds 64 bytes or fewer, so no plan fits.
// BYTES-64: remark: flat plan: none legal over the alphabet
// BYTES-64-NEXT: solve: states 0 cost inf

// At most one replicated mask digit keeps 30 + 12 layouts.
// REPLICATE-ONE: remark: flat plan: runs {{[0-9]+}} cost {{[0-9.]+}}
// REPLICATE-ONE: solve: states 294 cost {{[0-9.]+}} re-price {{[0-9.]+}}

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
