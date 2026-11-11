// RUN: not enzymexlamlir-opt --verify-each --distributed-print-structure=price-terms %s 2>&1 >/dev/null | FileCheck %s

// Without a physical mesh there is nothing to price on, so the pass fails with an error.
// CHECK: error: expected exactly one distributed physical mesh in module, found 0
// CHECK-NOT: term price
func.func @negative_no_mesh(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}
