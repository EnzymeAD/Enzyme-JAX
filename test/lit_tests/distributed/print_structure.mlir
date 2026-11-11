// RUN: enzymexlamlir-opt --split-input-file --distributed-print-structure %s 2>&1 >/dev/null | FileCheck %s
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-structure=all-applications %s 2>&1 >/dev/null | FileCheck %s --check-prefix=ALL
// RUN: enzymexlamlir-opt --split-input-file --distributed-print-structure %s 2>&1 >/dev/null | awk '/remark: structure of/ {delete seen} /^  selected/ {total++; if (seen[$0]++) duplicates++} END {print "duplicate selections:", duplicates + 0, "of", total + 0}' | FileCheck %s --check-prefix=DISTINCT

// distributed-print-structure reports, for each op (or grammar term) whose key
// has derivation rules, the applications (rule steps) of its key. For the
// applications it selects, it reports their classes: the sub-digits of the
// key's axes that the step's stars give the same role tuple. A sub-digit is
// written <extent>@<stride>.
// A dft's block step has two classes, which are its two child blocks: class 0
// is what the first dft transforms (the input's high digits, the output's low
// digits) and class 1 is what the second does. The roles are per occurrence of
// the step: dft, twiddle, relayout, dft.
//
// With all-applications (the ALL prefix) every application is listed with its
// classes, so those checks don't depend on which applications the selection
// takes. The checks on the default output only count the selected
// applications, and the DISTINCT run checks that none repeats within an op.
// DISTINCT: duplicate selections: 0 of 17

// An 8-point dft has two applications, so both are taken whole. Each class
// holds the same number of sub-digits on both axes as its child block has.
// CHECK: structure of dft roles {{.*}}{i=8, j=8}{{.*}}: 2 applications
// CHECK-NEXT: selected block(array<i64: 2>) breaks [2]
// CHECK-NEXT: class 0 roles [2:local, 1:parallel, 2:custom-terminal, batch]
// CHECK-NEXT: axis 0: [2@4]
// CHECK-NEXT: axis 1: [2@1]
// CHECK-NEXT: class 1 roles [batch, 1:parallel, 2:custom-terminal, 2:local]
// CHECK-NEXT: axis 0: [2@2 2@1]
// CHECK-NEXT: axis 1: [2@4 2@2]
// CHECK-NEXT: selected block(array<i64: 4>) breaks [2]
// CHECK-NEXT: class 0
// CHECK-NEXT: axis 0: [2@4 2@2]
// CHECK-NEXT: axis 1: [2@2 2@1]
// CHECK-NEXT: class 1
// CHECK-NEXT: axis 0: [2@1]
// CHECK-NEXT: axis 1: [2@4]
func.func @dft_8(%a: tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<8xcomplex<f32>>) -> tensor<8xcomplex<f32>>
  return %0 : tensor<8xcomplex<f32>>
}

// -----

// A 16-point dft: three applications, all taken. The 4x4 split's classes are
// 2 high input digits with 2 low output digits, and 2 low input digits with 2
// high output digits; the 2x8 and 8x2 splits move the border.
// CHECK: structure of dft roles {{.*}}{i=16, j=16}{{.*}}: 3 applications
// CHECK-NEXT: selected block(array<i64: 4>) breaks [2]
// CHECK-NEXT: class 0 roles [2:local, 1:parallel, 2:custom-terminal, batch]
// CHECK-NEXT: axis 0: [2@8 2@4]
// CHECK-NEXT: axis 1: [2@2 2@1]
// CHECK-NEXT: class 1 roles [batch, 1:parallel, 2:custom-terminal, 2:local]
// CHECK-NEXT: axis 0: [2@2 2@1]
// CHECK-NEXT: axis 1: [2@8 2@4]
// CHECK-NEXT: selected block(array<i64: 2>)
// CHECK-NEXT: class 0
// CHECK-NEXT: axis 0: [2@8]
// CHECK-NEXT: axis 1: [2@1]
// CHECK-NEXT: class 1
// CHECK-NEXT: axis 0: [2@4 2@2 2@1]
// CHECK-NEXT: axis 1: [2@8 2@4 2@2]
// CHECK-NEXT: selected block(array<i64: 8>)
func.func @dft_16(%a: tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] : (tensor<16xcomplex<f32>>) -> tensor<16xcomplex<f32>>
  return %0 : tensor<16xcomplex<f32>>
}

// -----

// A batched dft has the key of the unbatched one: the batch digits are peeled,
// so they are in no class and the key has only the transformed axes.
// CHECK: structure of dft roles {{.*}}{i=16, j=16}{{.*}}: 3 applications
// CHECK-NEXT: selected block(array<i64: 4>) breaks [2]
// CHECK-NEXT: class 0 roles [2:local, 1:parallel, 2:custom-terminal, batch]
// CHECK-NEXT: axis 0: [2@8 2@4]
// CHECK-NEXT: axis 1: [2@2 2@1]
// CHECK-NEXT: class 1
// CHECK-NEXT: axis 0: [2@2 2@1]
// CHECK-NEXT: axis 1: [2@8 2@4]
// CHECK-NOT: axis 2
func.func @dft_16_batched(%a: tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [16] : (tensor<4x16xcomplex<f32>>) -> tensor<4x16xcomplex<f32>>
  return %0 : tensor<4x16xcomplex<f32>>
}

// -----

// A 4x4 dft, whose key has the axes i, j (input) and k, l (output). In the
// step that splits only the second dimension, the first is transformed by the
// second dft alone, so its digits form one class that holds the input axis 0
// and the output axis 2; the second dimension's two blocks give a class each,
// on axes 1 and 3.
// CHECK: structure of dft roles {{.*}}{i=4, j=4, k=4, l=4}{{.*}}: 7 applications
// CHECK-COUNT-3: selected block
// CHECK-NOT: selected
// ALL: structure of dft roles {{.*}}{i=4, j=4, k=4, l=4}{{.*}}: 7 applications
// ALL: application block(array<i64: 1, 2>)
// ALL-NEXT: class 0 roles [batch, batch, 2:custom-terminal, 2:local]
// ALL-NEXT: axis 0: [2@2 2@1]
// ALL-NEXT: axis 2: [2@2 2@1]
// ALL-NEXT: class 1 roles [2:local, 1:parallel, 2:custom-terminal, batch]
// ALL-NEXT: axis 1: [2@2]
// ALL-NEXT: axis 3: [2@1]
// ALL-NEXT: class 2 roles [batch, 1:parallel, 2:custom-terminal, 2:local]
// ALL-NEXT: axis 1: [2@1]
// ALL-NEXT: axis 3: [2@2]
func.func @dft_4x4(%a: tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [4, 4] : (tensor<4x4xcomplex<f32>>) -> tensor<4x4xcomplex<f32>>
  return %0 : tensor<4x4xcomplex<f32>>
}

// -----

// A 12-point dft is mixed radix: its canonical sub-digits are 2*2*3. The 3x4
// split's atoms don't fall on those borders, so they are made of their own
// primes (3@4 on the input, 2@2 2@1 for the 4); the 4x3 split's do, and use
// the canonical sub-digits.
// CHECK: structure of dft roles {{.*}}{i=12, j=12}{{.*}}: 4 applications
// CHECK-COUNT-3: selected block
// CHECK-NOT: selected
// ALL: structure of dft roles {{.*}}{i=12, j=12}{{.*}}: 4 applications
// ALL: application block(array<i64: 3>)
// ALL-NEXT: class 0 roles [2:local, 1:parallel, 2:custom-terminal, batch]
// ALL-NEXT: axis 0: [3@4]
// ALL-NEXT: axis 1: [3@1]
// ALL-NEXT: class 1 roles [batch, 1:parallel, 2:custom-terminal, 2:local]
// ALL-NEXT: axis 0: [2@2 2@1]
// ALL-NEXT: axis 1: [2@6 2@3]
// ALL: application block(array<i64: 4>)
// ALL-NEXT: class 0 roles
// ALL-NEXT: axis 0: [2@6 2@3]
// ALL-NEXT: axis 1: [2@2 2@1]
// ALL-NEXT: class 1 roles
// ALL-NEXT: axis 0: [3@1]
// ALL-NEXT: axis 1: [3@4]
func.func @dft_12(%a: tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [12] : (tensor<12xcomplex<f32>>) -> tensor<12xcomplex<f32>>
  return %0 : tensor<12xcomplex<f32>>
}

// -----

// A 2-D dft has more applications than the exact covering handles, so the
// farthest-first selection runs. It still takes exactly three distinct
// applications; which ones is left to the selection.
// CHECK: structure of dft roles {{.*}}: {{[0-9]+}} applications
// CHECK-COUNT-3: selected block
// CHECK-NOT: selected
func.func @dft_512x512(%a: tensor<512x512xcomplex<f32>>) -> tensor<512x512xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [512, 512] : (tensor<512x512xcomplex<f32>>) -> tensor<512x512xcomplex<f32>>
  return %0 : tensor<512x512xcomplex<f32>>
}

// -----

// An op whose kind has no rules has no applications and prints nothing.
// CHECK-NOT: structure of
func.func @negative_no_rules(%a: tensor<4x8xf32>, %b: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = stablehlo.add %a, %b : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}
