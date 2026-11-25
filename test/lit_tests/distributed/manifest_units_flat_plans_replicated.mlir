// RUN: enzymexlamlir-opt --verify-each --distributed-manifest-units="flat-plan=2:4,5;6:1,0" %s | FileCheck %s --check-prefix=NO-ENDS --implicit-check-not=distributed.derivation_unit
// RUN: enzymexlamlir-opt --verify-each --distributed-manifest-units="flat-plan=2:4,5;4:-,5;6:-,-" %s | FileCheck %s --check-prefix=GATHER --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Collective --implicit-check-not=distributed.DistributedKernel
// RUN: enzymexlamlir-opt --verify-each --distributed-manifest-units="flat-plan=6:-,-" %s | FileCheck %s --check-prefix=DECLINE --implicit-check-not=distributed.derivation_unit --implicit-check-not=distributed.Collective --implicit-check-not=distributed.DistributedKernel

// Given flat plans on a 64-point fft on a 2x2 mesh, in [4 5] out [1 0], some
// of whose layouts replicate mask digits (`-`). Each end relayout that moves
// something becomes an edge at the unit's boundary; each change between runs
// that moves something becomes an edge between the runs' kernels.

// A plan whose first layout is the contract's input and whose last is its
// output: no edge before the first kernel or after the last.
// NO-ENDS-LABEL: func.func @e3
// NO-ENDS-SAME: (%[[X:[a-z0-9]+]]:
// NO-ENDS-NOT: distributed.Collective
// NO-ENDS: %[[K0:.*]] = distributed.DistributedKernel (%[[X]] :
// NO-ENDS: %[[K1:.*]] = distributed.DistributedKernel (%[[K0]] :
// NO-ENDS: %[[CHANGE:.*]] = distributed.Collective %[[K1]]
// NO-ENDS-NEXT: %[[CHANGED:.*]] = distributed.Await %[[CHANGE]]
// NO-ENDS-NEXT: %[[K2:.*]] = distributed.DistributedKernel (%[[CHANGED]] :
// NO-ENDS-NOT: distributed.Collective
// NO-ENDS: return %[[K2]]

// Gathers to the all-replicated layout over two changes, then leaves by the
// free slice [- -] -> [1 0], which still moves something and gets its edge.
// GATHER-LABEL: func.func @e3
// GATHER-SAME: (%[[X:[a-z0-9]+]]:
// GATHER: %[[K0:.*]] = distributed.DistributedKernel (%[[X]] :
// GATHER: %[[K1:.*]] = distributed.DistributedKernel (%[[K0]] :
// GATHER: %[[HALF:.*]] = distributed.Collective %[[K1]]
// GATHER-NEXT: %[[HALVED:.*]] = distributed.Await %[[HALF]]
// GATHER-NEXT: %[[K2:.*]] = distributed.DistributedKernel (%[[HALVED]] :
// GATHER: %[[K3:.*]] = distributed.DistributedKernel (%[[K2]] :
// GATHER: %[[GATHER:.*]] = distributed.Collective %[[K3]]
// GATHER-NEXT: %[[GATHERED:.*]] = distributed.Await %[[GATHER]]
// GATHER-NEXT: %[[K4:.*]] = distributed.DistributedKernel (%[[GATHERED]] :
// GATHER: %[[LEAVE:.*]] = distributed.Collective %[[K4]]
// GATHER-NEXT: %[[LEFT:.*]] = distributed.Await %[[LEAVE]]
// GATHER-NEXT: return %[[LEFT]]

// Decline: one run at the all-replicated layout, entered by a gather and left
// by a free slice.
// DECLINE-LABEL: func.func @e3
// DECLINE-SAME: (%[[X:[a-z0-9]+]]:
// DECLINE: %[[ENTER:.*]] = distributed.Collective %[[X]]
// DECLINE-NEXT: %[[ENTERED:.*]] = distributed.Await %[[ENTER]]
// DECLINE-NEXT: %[[K0:.*]] = distributed.DistributedKernel (%[[ENTERED]] :
// DECLINE: %[[LEAVE:.*]] = distributed.Collective %[[K0]]
// DECLINE-NEXT: %[[LEFT:.*]] = distributed.Await %[[LEAVE]]
// DECLINE-NEXT: return %[[LEFT]]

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
