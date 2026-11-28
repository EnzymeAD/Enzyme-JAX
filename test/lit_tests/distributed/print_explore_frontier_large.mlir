// RUN: enzymexlamlir-opt --verify-each --distributed-print-explore="frontier=true" %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --verify-each --distributed-print-explore="check-u=true" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=CHECKU

// A 64-point dft on four mesh digits: one holds nothing, two hold a digit at
// each end, one only at the input. This is a larger key than
// print_explore_frontier.mlir explores, with several collectives. Prices and
// which plans win are not checked; check-u covers U.
// CHECK: remark: explore key of dft roles {{.*}}{i=64, j=64}
// CHECK: mesh digit 0: extent 2 in none out none
// CHECK: legality: admitted
// CHECK: frontier {{[1-4]}}
// CHECK: plan {{[0-9]+}}: block(array<i64: {{[0-9]+}}>)
// CHECK-NEXT: relayout {{[0-9]+}} in [{{.*}}] out [{{.*}}]
// CHECK: child 0 dft plan {{[0-9]+}}
// CHECK: child 1 twiddle plan {{[0-9]+}}
// CHECK: child 3 dft plan {{[0-9]+}}
// CHECK-NEXT: summary: kernels {{[0-9.e+-]+}} collectives {{[1-9]}}
// CHECK: U per sample: {{[0-9.e+-]+}}

// CHECKU: check-u: checked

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
