// RUN: not enzymexlamlir-opt --distributed-print-explore="proposals=true mask-proposal=charges" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=MASKS
// RUN: not enzymexlamlir-opt --distributed-print-explore="proposals=true placement=optimal" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=PLACEMENT
// RUN: not enzymexlamlir-opt --distributed-print-explore="proposals=true explore-applications=0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=APPLICATIONS
// RUN: not enzymexlamlir-opt --distributed-print-explore="proposals=true explore-layouts=0" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=LAYOUTS
// RUN: not enzymexlamlir-opt --distributed-print-explore="proposals=true link-price=-1" %s 2>&1 >/dev/null | FileCheck %s --check-prefix=LINK

// The proposal options are validated before any key is reported, so each bad
// value fails the pass with an error naming what is accepted and reports no
// key.
// MASKS: error: unknown mask proposal 'charges'; expected one of class-patterns
// PLACEMENT: error: unknown placement policy 'optimal'; expected one of greedy
// APPLICATIONS: error: explore-applications and explore-layouts must be at least 1
// LAYOUTS: error: explore-applications and explore-layouts must be at least 1
// LINK: error: link-price must not be negative
// MASKS-NOT: explore key
// PLACEMENT-NOT: explore key
// APPLICATIONS-NOT: explore key
// LAYOUTS-NOT: explore key
// LINK-NOT: explore key
func.func @negative_bad_options(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}
