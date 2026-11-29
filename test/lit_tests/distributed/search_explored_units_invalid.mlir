// RUN: not enzymexlamlir-opt --distributed-manifest-units="unit-plans=bogus" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MANIFEST
// RUN: not enzymexlamlir-opt --distributed-print-kernel-costs="unit-plans=bogus" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=COSTS

// An unknown unit-plans value is rejected by the manifest pass and
// distributed-print-kernel-costs.
// MANIFEST: distributed-manifest-units: unknown unit-plans 'bogus' (known: fixed, explored, guide, sparse)
// COSTS: unknown unit-plans 'bogus' (known: fixed, explored, guide, sparse)
func.func @main(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}
