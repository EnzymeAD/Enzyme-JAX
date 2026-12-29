// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=previous outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --implicit-check-not=scf.for
// RUN: sed 's/arith.maxsi %%offset, %%zero/arith.maxsi %%zero, %%offset/' %s | enzymexlamlir-opt --enzyme-wrap="infn=previous outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --implicit-check-not=scf.for
// RUN: sed 's/dense<0>/dense<1>/' %s | enzymexlamlir-opt --enzyme-wrap="infn=previous outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=GENERAL
// RUN: sed 's/arith.subi %%i, %%k/arith.subi %%i, %%i/' %s | enzymexlamlir-opt --enzyme-wrap="infn=previous outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=GENERAL

// For [0, 0, 0, 1] the transpose maps [a, b, c, d] to [a+b+c, d, 0, 0].
tt.func @previous(%x: tensor<4xf32>) -> tensor<4xf32> {
  %i = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
  %k = arith.constant dense<2> : tensor<4xi32>
  %zero = arith.constant dense<0> : tensor<4xi32>
  %offset = arith.subi %i, %k : tensor<4xi32>
  %idx = arith.maxsi %offset, %zero : tensor<4xi32>
  %y = tt.gather %x[%idx] {axis = 0 : i32} : (tensor<4xf32>, tensor<4xi32>) -> tensor<4xf32>
  tt.return %y : tensor<4xf32>
}
// CHECK-LABEL: tt.func private @rev(
// CHECK-DAG: %[[K:.*]] = arith.constant dense<2>
// CHECK-DAG: %[[MASK:.*]] = arith.constant dense<3>
// CHECK-DAG: %[[SIZE:.*]] = arith.constant dense<4>
// CHECK-DAG: %[[ZERO:.*]] = arith.constant dense<0.000000e+00>
// CHECK-DAG: %[[I:.*]] = tt.make_range
// CHECK: %[[ADD:.*]] = arith.addi %[[I]], %[[K]]
// CHECK: %[[INDEX:.*]] = arith.andi %[[ADD]], %[[MASK]]
// CHECK: %[[G:.*]] = tt.gather %arg1[%[[INDEX]]]
// CHECK: %[[PREFIX:.*]] = arith.cmpi ule, %[[I]], %[[K]]
// CHECK: %[[TERMS:.*]] = arith.select %[[PREFIX]], %arg1, %[[ZERO]]
// CHECK: %[[SUM:.*]] = "tt.reduce"(%[[TERMS]])
// CHECK: arith.addf
// CHECK: %[[TOTAL:.*]] = tt.splat %[[SUM]]
// CHECK: %[[VALID:.*]] = arith.cmpi ult, %[[ADD]], %[[SIZE]]
// CHECK: %[[REST:.*]] = arith.select %[[VALID]], %[[G]], %[[ZERO]]
// CHECK: %[[FIRST:.*]] = arith.cmpi eq, %[[I]],
// CHECK: arith.select %[[FIRST]], %[[TOTAL]], %[[REST]]
// CHECK-NOT: "tt.reduce"
// CHECK: tt.return
// GENERAL-LABEL: tt.func private @rev(
// GENERAL: scf.for
// GENERAL: "tt.reduce"
// GENERAL: tt.return
