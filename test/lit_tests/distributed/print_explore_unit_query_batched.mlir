// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore="frontier=true unit-query=true binding=1,0 batch=2" %s 2>&1 >/dev/null | FileCheck %s

// Both units have a volume of 2 (batch elements per device), which the `batch`
// option names. The plan's U at `binding` and `batch` equals the lookup price.

// A batch dimension of 4 whose digit is held by a mesh digit at both ends:
// that digit is not in the key, and the volume is the batch over it.
// CHECK: remark: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK: mesh digit 0: extent 2 in 0:2@2 out 1:2@4
// CHECK-NEXT: mesh digit 1: extent 2 in 0:2@4 out 1:2@2
// CHECK: unit query
// CHECK-NEXT: mesh digit map [2 0]
// CHECK-NEXT: binding [1 0]
// CHECK-NEXT: volume batch 2
// CHECK-NEXT: lookup: plan [[BEST:[0-9]+]] price [[PRICE:[0-9.e+-]+]]
// CHECK: plan [[BEST]]:
// CHECK: U of binding [1 0] at batch 2: [[PRICE]]

!p0 = !distributed.physical_comm_axis<2, 4>
!p1 = !distributed.physical_comm_axis<4, 1>
distributed.PhysicalMesh @mesh8 device_target "cpu" axes [!p0, !p1]
func.func @unit_batch_held(%a: tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh8, digits = [array<i64: 0, 1, 2>, array<i64: 1, 2, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2, 2, 2>], layout = [array<i64: 1, 1>, array<i64: 0, 0>, array<i64: 1, 2>]}],
    outputs = [{dims = [array<i64: 2, 2>, array<i64: 2, 2, 2, 2>], layout = [array<i64: 1, 2>, array<i64: 0, 0>, array<i64: 1, 1>]}]}} : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
  return %0 : tensor<4x16xcomplex<f32>>
}

// -----

// A batch dimension of 2 that no mesh digit holds: all of it is per device.
// CHECK: remark: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK: unit query
// CHECK-NEXT: mesh digit map [1 0]
// CHECK-NEXT: binding [1 0]
// CHECK-NEXT: volume batch 2
// CHECK-NEXT: lookup: plan [[BEST:[0-9]+]] price [[PRICE:[0-9.e+-]+]]
// CHECK: plan [[BEST]]:
// CHECK: U of binding [1 0] at batch 2: [[PRICE]]

!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @unit_batch_local(%a: tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2>, array<i64: 2, 2, 2, 2>], layout = [array<i64: 1, 1>, array<i64: 1, 2>]}],
    outputs = [{dims = [array<i64: 2>, array<i64: 2, 2, 2, 2>], layout = [array<i64: 1, 2>, array<i64: 1, 1>]}]}} : (tensor<2x16xcomplex<f32>>) -> tensor<2x16xcomplex<f32>>
  return %0 : tensor<2x16xcomplex<f32>>
}
