// RUN: enzymexlamlir-opt --split-input-file --verify-each --distributed-print-explore=proposals=true %s 2>&1 >/dev/null | FileCheck %s

// With nothing held every survivor's relayout moves nothing, so its raw price
// is 0, below one launch. A price below one launch counts as one launch, so
// every survivor is at ratio 1 at every volume class.
// CHECK-LABEL: explore key of dft roles {{.*}}{i=8, j=8}
// CHECK: survivors {{[0-9]+}} at excess
// CHECK-NEXT: surrogate 1{{$}}
// CHECK-NEXT: ratio at batch 1: 1{{$}}
// CHECK-NEXT: ratio at batch {{[0-9]+}}: 1{{$}}
// CHECK-NEXT: ratio at batch {{[0-9]+}}: 1{{$}}
// CHECK-NOT: nan
// CHECK-NOT: ratio at {{.*}}: {{0|inf|[0-9.]+e-}}
// CHECK: chosen
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!p0, !p1]
func.func @clamped_nothing_held(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.term_assignment = {mesh = @mesh4, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64>, array<i64>]}],
    outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64>, array<i64>]}]}} : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

// With a launch latency of 0 the floor of the ratio is 0 and two zero prices
// meet there: the ratio is 1, not NaN. The batch class is then 1, so the
// volume classes repeat the key's tile and are listed once each.
// CHECK-LABEL: explore key of dft roles {{.*}}{i=8, j=8}
// CHECK: volumes
// CHECK-NEXT: batch 1
// CHECK-NEXT: batch 100
// CHECK-NEXT: applications
// CHECK: survivors {{[0-9]+}} at excess
// CHECK-NEXT: surrogate 1{{$}}
// CHECK-NEXT: ratio at batch 1: 1{{$}}
// CHECK-NEXT: ratio at batch 100: 1{{$}}
// CHECK-NOT: nan
// CHECK: chosen
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4zero device_target "cpu" axes [!p0, !p1] {launch_latency = 0.0}
func.func @zero_launch_nothing_held(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] {distributed.term_assignment = {mesh = @mesh4zero, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64>, array<i64>]}],
    outputs = [{dims = [array<i64: 2, 2, 2>], layout = [array<i64>, array<i64>]}]}} : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

// A launch latency of 0 with prices above 0: the ratios are the plain price
// ratios, at least 1, the best survivor at 1, and none is NaN or infinite.
// CHECK-LABEL: explore key of dft roles {{.*}}{i=16, j=16}
// CHECK: survivors {{[0-9]+}} at excess
// CHECK-NEXT: block{{.*}} surrogate 1{{$}}
// CHECK-NEXT: ratio at batch 1: 1{{$}}
// CHECK-NEXT: ratio at batch 100: 1{{$}}
// CHECK-NOT: nan
// CHECK-NOT: ratio at {{.*}}: {{0|inf|[0-9.]+e-}}
// CHECK: chosen
!p0 = !distributed.physical_comm_axis<2, 2>
!p1 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh4zero device_target "cpu" axes [!p0, !p1] {launch_latency = 0.0}
func.func @zero_launch_priced(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] {distributed.term_assignment = {mesh = @mesh4zero, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 2>, array<i64: 0, 1>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2>], layout = [array<i64: 0, 1>, array<i64: 0, 2>]}]}} : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}
