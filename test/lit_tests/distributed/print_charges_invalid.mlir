// RUN: not enzymexlamlir-opt --distributed-print-charges=depth=deep %s 2>&1 >/dev/null | FileCheck %s --check-prefix=DEPTH
// RUN: not enzymexlamlir-opt --distributed-print-charges=policy=nearest %s 2>&1 >/dev/null | FileCheck %s --check-prefix=POLICY
// RUN: not enzymexlamlir-opt --distributed-print-charges=frontier-size=0 %s 2>&1 >/dev/null | FileCheck %s --check-prefix=SIZE
// RUN: not enzymexlamlir-opt --distributed-print-charges=link-price=-1 %s 2>&1 >/dev/null | FileCheck %s --check-prefix=LINK
// RUN: not enzymexlamlir-opt --distributed-print-charges=max-items=0 %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ITEMS
// RUN: not enzymexlamlir-opt --distributed-print-charges=tolerance=-0.5 %s 2>&1 >/dev/null | FileCheck %s --check-prefix=TOLERANCE

// The options are validated before any key is charged, so each bad value fails
// the pass with an error naming what is accepted and prints no charges.
// DEPTH: error: unknown depth 'deep'; expected recursive or root
// POLICY: error: unknown policy 'nearest'; expected one of soft-cover strict all
// SIZE: error: frontier-size must be at least 1
// LINK: error: link-price must not be negative
// ITEMS: error: max-items must be at least 1
// TOLERANCE: error: tolerance must not be negative
// DEPTH-NOT: charges of
// POLICY-NOT: charges of
// SIZE-NOT: charges of
// LINK-NOT: charges of
// ITEMS-NOT: charges of
// TOLERANCE-NOT: charges of
func.func @negative_bad_options(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}
