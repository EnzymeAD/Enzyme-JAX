// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --implicit-check-not=math.exp
// RUN: sed 's/addf %%z, %%one/addf %%one, %%z/;s/f32/f64/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --implicit-check-not=math.exp
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: sed 's/divf %%one/divf %%x/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: sed 's/addf %%z, %%one/addf %%z, %%x/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: sed 's/exp %%neg/exp %%x/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: sed 's/tt.return %%y/%%sum = arith.addf %%y, %%z : tensor<32xf32>\n  tt.return %%sum/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid

// CHECK-LABEL: tt.func @sigmoid(
// CHECK: %[[Y:.*]] = enzymexla_tt_ext.stable_sigmoid %arg0
// CHECK: tt.return %[[Y]]
// KEEP-LABEL: tt.func @sigmoid(
// KEEP: math.exp
// KEEP: arith.divf
tt.func @sigmoid(%x: tensor<32xf32>) -> tensor<32xf32> {
  %one = arith.constant dense<1.0> : tensor<32xf32>
  %neg = arith.negf %x : tensor<32xf32>
  %z = math.exp %neg : tensor<32xf32>
  %den = arith.addf %z, %one : tensor<32xf32>
  %y = arith.divf %one, %den : tensor<32xf32>
  tt.return %y : tensor<32xf32>
}
