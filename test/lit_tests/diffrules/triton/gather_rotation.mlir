// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=rotate outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --implicit-check-not=scf.for --implicit-check-not=tt.reduce
// RUN: sed 's/arith.remsi/arith.remui/' %s | enzymexlamlir-opt --enzyme-wrap="infn=rotate outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s
// RUN: sed 's/arith.remsi %%offset, %%n/arith.andi %%offset, %%mask/' %s | enzymexlamlir-opt --enzyme-wrap="infn=rotate outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s
// RUN: sed 's/arith.remsi %%offset, %%n/arith.remsi %%offset, %%mask/' %s | enzymexlamlir-opt --enzyme-wrap="infn=rotate outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=GENERAL
// RUN: sed 's/arith.subi %%plus/arith.subi %%i/' %s | enzymexlamlir-opt --enzyme-wrap="infn=rotate outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=GENERAL
// RUN: sed 's/arith.addi %%i, %%n/arith.addi %%i, %%i/' %s | enzymexlamlir-opt --enzyme-wrap="infn=rotate outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=GENERAL
// RUN: sed 's/arith.subi %%plus, %%k/arith.subi %%i, %%k/;s/arith.remsi %%offset, %%n/arith.andi %%offset, %%mask/' %s | enzymexlamlir-opt --enzyme-wrap="infn=rotate outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s
// RUN: sed 's/dense<3>/dense<-2147483634>/' %s | enzymexlamlir-opt --enzyme-wrap="infn=rotate outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=GENERAL
// RUN: sed 's/%%x: tensor<8x/%%x: tensor<16x/;s/(tensor<8xf32>,/(tensor<16xf32>,/' %s | enzymexlamlir-opt --enzyme-wrap="infn=rotate outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=GENERAL

// A predecessor read at (i + 8 - 3) % 8 sends each cotangent to just
// one source lane. A different modulus, negative signed dividend or
// repeated index must keep the scatter-add.
tt.func @rotate(%x: tensor<8xf32>) -> tensor<8xf32> {
  %i = tt.make_range {end = 8 : i32, start = 0 : i32} : tensor<8xi32>
  %n = arith.constant dense<8> : tensor<8xi32>
  %mask = arith.constant dense<7> : tensor<8xi32>
  %k = arith.constant dense<3> : tensor<8xi32>
  %plus = arith.addi %i, %n : tensor<8xi32>
  %offset = arith.subi %plus, %k : tensor<8xi32>
  %idx = arith.remsi %offset, %n : tensor<8xi32>
  %y = tt.gather %x[%idx] {axis = 0 : i32} : (tensor<8xf32>, tensor<8xi32>) -> tensor<8xf32>
  tt.return %y : tensor<8xf32>
}
// CHECK-LABEL: tt.func private @rev(
// CHECK-DAG: %[[SHIFT:.*]] = arith.constant dense<3>
// CHECK-DAG: %[[MASK:.*]] = arith.constant dense<7>
// CHECK-DAG: %[[I:.*]] = tt.make_range {end = 8 : i32, start = 0 : i32}
// CHECK: %[[ADD:.*]] = arith.addi %[[I]], %[[SHIFT]]
// CHECK: %[[INDEX:.*]] = arith.andi %[[ADD]], %[[MASK]]
// CHECK: tt.gather %arg1[%[[INDEX]]]
// CHECK: tt.return
// GENERAL-LABEL: tt.func private @rev(
// GENERAL: scf.for
// GENERAL: "tt.reduce"
// GENERAL: tt.return
