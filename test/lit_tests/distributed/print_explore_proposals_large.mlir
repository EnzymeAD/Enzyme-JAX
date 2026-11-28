// RUN: enzymexlamlir-opt --verify-each --distributed-print-explore=proposals=true %s 2>&1 >/dev/null | FileCheck %s

// A 64-point dft on four mesh digits. The best survivors move the same payload
// over the same digits and so tie at the best price at every volume class.
// Their price is above one launch at the key's tile, so the launch clamp is not
// reached here (print_explore_proposals_launch.mlir covers it): the check is
// that tied survivors all rank at ratio 1 at every class, and that no ratio is
// below 1 or infinite. Prices are not checked.
// CHECK: survivors {{[0-9]+}} at excess
// CHECK-NEXT: surrogate 1{{$}}
// CHECK-NEXT: ratio at batch 1: 1{{$}}
// CHECK-NEXT: ratio at batch {{[0-9]+}}: 1{{$}}
// CHECK-NEXT: ratio at batch {{[0-9]+}}: 1{{$}}
// CHECK-NOT: surrogate {{0|inf|[0-9.]+e-}}
// CHECK-NOT: ratio at {{.*}}: {{0|inf|[0-9.]+e-}}
// CHECK: chosen

!p0 = !distributed.physical_comm_axis<2, 8>
!p1 = !distributed.physical_comm_axis<2, 4>
!p2 = !distributed.physical_comm_axis<2, 2>
!p3 = !distributed.physical_comm_axis<2, 1>
distributed.PhysicalMesh @mesh16 device_target "cpu" axes [!p0, !p1, !p2, !p3]
func.func @fft64_four_digits(%a: tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [64] {distributed.term_assignment = {mesh = @mesh16, digits = [array<i64: 0, 1, 2>, array<i64: 1, 1, 2>, array<i64: 2, 1, 2>, array<i64: 3, 1, 2>],
    inputs = [{dims = [array<i64: 2, 2, 2, 2, 2, 2>], layout = [array<i64>, array<i64: 0, 4>, array<i64: 0, 5>, array<i64: 0, 3>]}],
    outputs = [{dims = [array<i64: 2, 2, 2, 2, 2, 2>], layout = [array<i64>, array<i64: 0, 2>, array<i64: 0, 1>, array<i64>]}]}} : (tensor<64xcomplex<f32>>) -> tensor<64xcomplex<f32>>
  return %0 : tensor<64xcomplex<f32>>
}
