// RUN: enzymexlamlir-opt --pass-pipeline='builtin.module(distributed-print-flat-plans{plan=3:4,5;6:1,0},distributed-print-general-plans{mode=price derivation=block,base,base,base,base holdings=7,13;7,13;7,13;9,15;9,15})' %s 2>&1 >/dev/null | FileCheck %s

// RUN: enzymexlamlir-opt "--distributed-print-general-plans=derivation=block,base,base,base,base" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=DESCRIBE

// distributed-print-general-plans prices a dft unit's derivation and
// holdings as distributed-print-flat-plans prices the flat plan they spell.
// The unit is print_flat_plans.mlir's 64-point fft on a 2x2 mesh, at the plan
// 3:4,5;6:1,0, whose ends move nothing (the general plan has no end
// relayouts). Its derivation is the block step splitting off 8 points (the
// rule's first choice) with base children. Plan digits, as describe lists
// them: the input's positions 4 and 5 are d7 and d13, which the first run's
// three tensors hold; the output digits 4 and 5, the mirrors of positions 1
// and 0, are d9 and d15, which the change and the second run hold.
// CHECK: remark: flat plan: runs 2 cost [[TOTAL:[0-9.]+]]
// CHECK: remark: general plan: derivation block(array<i64: 8>)[base, base, base, base]

// Each dft term is one run: reshape, transpose, fft, transpose, reshape, on 16
// complex<f32> per device. The output transpose goes to the term's output, so
// it is fused and free; the input transpose lays out the fft's operand and
// stays priced. At the default 3000 bytes/ns, the input transpose (256 bytes
// moved) and the memory-bound fft cost 0.0853 ns each: 0.171, not the 0.256 a
// priced output transpose would make it.
// CHECK-NEXT: term 0 dft cost 0.171 fused transposes 1{{$}}
// CHECK: term 3 dft cost 0.171 fused transposes 1{{$}}
// CHECK: total [[TOTAL]]

// The boundary lines list the fft's input and output digits major-first:
// the input's are the positions 0 to 5, the output's the digits the
// positions' mirrors name. The relayout pairs block 1's output digits with
// k_bot's and j_bot's with block 2's fresh input digits.
// DESCRIBE: boundary input 0 = tensor 0: dim 0 [d0 d6 d12 d1 d7 d13]
// DESCRIBE-NEXT: boundary output 0 = tensor 4: dim 0 [d2 d8 d14 d3 d9 d15]
// DESCRIBE-NEXT: relayout term 2: d4->d3 d10->d9 d16->d15 d1->d5 d7->d11 d13->d17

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
