// RUN: enzymexlamlir-opt --split-input-file --distributed-print-derivations=statistics=1 %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-derivations=statistics=2 %s 2>&1 >/dev/null | FileCheck %s --check-prefix=KEYS
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-derivations %s 2>&1 >/dev/null | FileCheck %s --check-prefix=OFF

// distributed-print-derivations=statistics counts the work behind the pass's
// derivations in one remark per module, and statistics=2 adds a line per key
// derived. Without the option there is no such remark.
// OFF-NOT: derivation statistics

// Two adds share a key: one lookup derives it and the other hits the cache.
// A Shardy-described kind has no rules, so its set is the base string alone,
// with no step and nothing to prune.
// CHECK-LABEL: remark: derivation statistics: 1 keys derived, 2 set lookups (1 hits, 1 misses), 0 steps, 0 products of 0 strings, 0 dominance checks
// KEYS-LABEL: remark: derivation statistics: 1 keys derived
// KEYS-NEXT: sdy.stablehlo.add roles
func.func @statistics_shared_key(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x8xf32>
  %1 = stablehlo.add %0, %b : tensor<4x8xf32>
  return %1 : tensor<4x8xf32>
}

// -----

// An 8-point fft derives through the block rule: 8 splits as 4·2 and 2·4, a
// 4-point dft as 2·2, and a 2-point dft not at all, pruning the strings the
// splits form. Each key is listed once its set is complete, after the keys it
// derives on the way.
// CHECK-LABEL: remark: derivation statistics: {{.*}} {{[1-9][0-9]*}} dominance checks
// KEYS-LABEL: remark: derivation statistics:
// KEYS: dft roles {{.*}} {i=2, j=2}>
// KEYS: dft roles {{.*}} {i=4, j=4}>
// KEYS: dft roles {{.*}} {i=8, j=8}>
func.func @statistics_fft_block(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}
