// RUN: enzymexlamlir-opt --split-input-file --distributed-print-derivations=statistics=2 %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-manifest-units=unit-plans=fixed %s | FileCheck %s --check-prefix=MANIFEST

// A dft's direction reaches only its lowering, so an inverse dft key takes
// the set of its forward twin, entry for entry, and nothing below it is
// derived again: the only statistics line that mentions inverse is its own,
// right after its forward twin's, and it reports 0 steps.
// CHECK-LABEL: remark: derivations of dft roles
// CHECK-NEXT: 0: [[E0:.*]] by block([[C0:.*]])
// CHECK-NEXT: 1: [[E1:.*]] by block([[C1:.*]])
// CHECK: remark: derivations of dft params {inverse = true} roles
// CHECK-NEXT: 0: [[E0]] by block([[C0]])
// CHECK-NEXT: 1: [[E1]] by block([[C1]])
// CHECK-LABEL: remark: derivation statistics:
// CHECK-NOT: inverse
// CHECK: {{^ *}}dft roles {{.*}} {i=8, j=8, k=8, l=8}> {{.*}}: {{[1-9][0-9]*}} steps
// CHECK-NEXT: dft params {inverse = true} roles {{.*}} {i=8, j=8, k=8, l=8}> {{.*}}: 0 steps, 0 products
func.func @dft_inverse_twin(%a: tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8, 8] : (tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>>
  %1 = stablehlo.fft %0, type = IFFT, length = [8, 8] : (tensor<8x8xcomplex<f32>>) -> tensor<8x8xcomplex<f32>>
  return %1 : tensor<8x8xcomplex<f32>>
}

// -----

// A plan chosen on an inverse dft's frontier is materialized on the inverse
// key's own steps: every dft and twiddle term it builds is inverse.
// MANIFEST-LABEL: func.func @ifft64_plan
// MANIFEST: distributed.Term "dft"({{.*}}) roles <{{.*}}> params {inverse = true}
// MANIFEST: distributed.Term "twiddle"({{.*}}) roles <{{.*}}> params {inverse = true}
// MANIFEST-NOT: distributed.Term "{{dft|twiddle}}"{{.*}}}> {distributed
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @ifft64_plan(%x: tensor<1xcomplex<f32>>) -> tensor<1xcomplex<f32>> {
  %mesh:2 = distributed.GetPhysicalMeshAxes @mesh4 : !p0, !p1
  %l0 = distributed.DeviceLocalAxis 2 : <2>
  %f0 = axis.factor %l0 : !distributed.device_local_axis<2><2, 1>
  %s0 = axis.product (%f0 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %f1 = axis.factor %mesh#0 : !distributed.physical_comm_axis<2, 2><2, 1>
  %s1 = axis.product (%f1 : !axis.axis_factor<!p0, 2, 1>)
  %f2 = axis.factor %mesh#1 : !distributed.physical_comm_axis<2, 1><2, 1>
  %s2 = axis.product (%f2 : !axis.axis_factor<!p1, 2, 1>)
  %l3 = distributed.DeviceLocalAxis 4 : <4>
  %f3 = axis.factor %l3 : !distributed.device_local_axis<4><4, 1>
  %s3 = axis.product (%f3 : !axis.axis_factor<!distributed.device_local_axis<4>, 4, 1>)
  %l4 = distributed.DeviceLocalAxis 2 : <2>
  %f4 = axis.factor %l4 : !distributed.device_local_axis<2><2, 1>
  %s4 = axis.product (%f4 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l5 = distributed.DeviceLocalAxis 2 : <2>
  %f5 = axis.factor %l5 : !distributed.device_local_axis<2><2, 1>
  %s5 = axis.product (%f5 : !axis.axis_factor<!distributed.device_local_axis<2>, 2, 1>)
  %l6 = distributed.DeviceLocalAxis 32 : <32>
  %f6 = axis.factor %l6 : !distributed.device_local_axis<32><32, 1>
  %s6 = axis.product (%f6 : !axis.axis_factor<!distributed.device_local_axis<32>, 32, 1>)
  %y = distributed.DistributedKernel (%x : tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[0, 1, 2, 3, 4]] : unreduced_axes = []>]>
    -> (tensor<1xcomplex<f32>>) <[<dim_partitioning_axes = [[5, 6]] : unreduced_axes = []>]>
    axes (%s0 : !axis.factor_group<2>, %s1 : !axis.factor_group<2>, %s2 : !axis.factor_group<2>, %s3 : !axis.factor_group<4>, %s4 : !axis.factor_group<2>, %s5 : !axis.factor_group<2>, %s6 : !axis.factor_group<32>) {
  ^bb0(%arg: tensor<64xcomplex<f32>>):
    %f = stablehlo.fft %arg, type = IFFT, length = [64] {distributed.argument_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[0, 1, 2, 3, 4]] : unreduced_axes = []>]>, distributed.output_shardings = #distributed.indexed_tensor_sharding_per_value<[<dim_partitioning_axes = [[5, 6]] : unreduced_axes = []>]>} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
    distributed.DistributedYield (%f : tensor<64xcomplex<f32>>)
  } {distributed.derivation_unit}
  return %y : tensor<1xcomplex<f32>>
}
