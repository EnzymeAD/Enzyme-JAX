// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s
// RUN: sed 's/f64/f32/g' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: sed 's/divf %%z, %%den/divf %%z, %%x/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: sed 's/select %%p, %%high/select %%other, %%high/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: sed 's/divf %%z, %%den/divf %%z, %%den fastmath<fast>/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid
// RUN: sed 's/tt.return %%y, %%x/tt.return %%y, %%low/' %s | enzymexlamlir-opt --enzyme-triton-opt="detach-softmax-shift=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=stable_sigmoid

// MirrorOPD selects two quotients before canonicalization moves the division.
// CHECK-LABEL: tt.func @selected(
// CHECK-NOT: arith.divf
// CHECK: enzymexla_tt_ext.stable_sigmoid %arg0
// CHECK: tt.return
// KEEP-LABEL: tt.func @selected(
// KEEP: arith.divf
// KEEP: arith.select
tt.func @selected(%x: tensor<16xf64>, %other: tensor<16xi1>) -> (tensor<16xf64>, tensor<16xf64>) {
  %zero = arith.constant dense<0.0> : tensor<16xf64>
  %one = arith.constant dense<1.0> : tensor<16xf64>
  %p = arith.cmpf oge, %x, %zero : tensor<16xf64>
  %neg = arith.negf %x : tensor<16xf64>
  %s = arith.select %p, %neg, %x : tensor<16xi1>, tensor<16xf64>
  %z = math.exp %s : tensor<16xf64>
  %den = arith.addf %z, %one : tensor<16xf64>
  %high = arith.divf %one, %den : tensor<16xf64>
  %low = arith.divf %z, %den : tensor<16xf64>
  %y = arith.select %p, %high, %low : tensor<16xi1>, tensor<16xf64>
  tt.return %y, %x : tensor<16xf64>, tensor<16xf64>
}
