// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=powers" | FileCheck %s
// RUN: sed 's/f64/f32/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=powers" | FileCheck %s
// RUN: sed '/^  %%other =/d; s/%%partial, %%other/%%partial, %%first/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=powers" | FileCheck %s
// RUN: sed 's/f64/f16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=powers" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%square =/s/%%x, %%x/%%a, %%x/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=powers" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%dx2 =/s/%%db3, %%square/%%c, %%square/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=powers" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%dsquare =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=powers" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%dx2 =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=powers" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%db2 =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=powers" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%acc2 =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=powers" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  tt.return/s/%%cube/%%db2/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=powers" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  tt.return/s/%%cube/%%acc2/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=powers" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%dx3 =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=powers" | FileCheck %s --check-prefix=PART
// RUN: sed '/^  tt.return/s/%%cube/%%db3/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=powers" | FileCheck %s --check-prefix=PART

// CHECK-LABEL: tt.func @powers(
// CHECK-DAG: %[[TWO:.*]] = arith.constant dense<2.000000e+00>
// CHECK-DAG: %[[THREE:.*]] = arith.constant dense<3.000000e+00>
// CHECK-DAG: %[[FOUR:.*]] = arith.constant dense<4.000000e+00>
// CHECK: %[[S:.*]] = arith.mulf %arg4, %arg4 :
// CHECK: %[[P:.*]] = arith.mulf %[[S]], %arg4 :
// CHECK: %[[A:.*]] = arith.mulf %arg1, %arg4 fastmath<fast>
// CHECK: %[[B:.*]] = arith.mulf %[[A]], %[[TWO]] fastmath<fast>
// CHECK: %[[C:.*]] = arith.addf %arg0, %[[B]] fastmath<fast>
// CHECK: %[[D:.*]] = arith.mulf %arg2, %[[S]] fastmath<fast>
// CHECK: %[[E:.*]] = arith.mulf %[[D]], %[[THREE]] fastmath<fast>
// CHECK: %[[F:.*]] = arith.addf %[[C]], %[[E]] fastmath<fast>
// CHECK: %[[G:.*]] = arith.mulf %arg3, %[[P]] fastmath<fast>
// CHECK: %[[H:.*]] = arith.mulf %[[G]], %[[FOUR]] fastmath<fast>
// CHECK: %[[I:.*]] = arith.addf %[[F]], %[[H]] fastmath<fast>
// CHECK: tt.return %[[I]], %[[P]]
// KEEP-LABEL: tt.func @powers(
// KEEP-NOT: arith.constant
// KEEP-COUNT-6: arith.addf
// KEEP: tt.return
// PART-LABEL: tt.func @powers(
// PART-NOT: dense<4.000000e+00>
// PART: dense<3.000000e+00>
// PART-NOT: dense<4.000000e+00>
// PART: tt.return
tt.func @powers(%a: tensor<32xf64>, %b: tensor<32xf64>, %c: tensor<32xf64>, %d: tensor<32xf64>, %x: tensor<32xf64>) -> (tensor<32xf64>, tensor<32xf64>) {
  %square = arith.mulf %x, %x : tensor<32xf64>
  %cube = arith.mulf %square, %x : tensor<32xf64>
  %dcube = arith.mulf %d, %x fastmath<fast> : tensor<32xf64>
  %db3 = arith.addf %c, %dcube fastmath<fast> : tensor<32xf64>
  %dx3 = arith.mulf %d, %cube fastmath<fast> : tensor<32xf64>
  %acc3 = arith.addf %a, %dx3 fastmath<fast> : tensor<32xf64>
  %dsquare = arith.mulf %db3, %x fastmath<fast> : tensor<32xf64>
  %db2 = arith.addf %b, %dsquare fastmath<fast> : tensor<32xf64>
  %dx2 = arith.mulf %db3, %square fastmath<fast> : tensor<32xf64>
  %acc2 = arith.addf %acc3, %dx2 fastmath<fast> : tensor<32xf64>
  %first = arith.mulf %x, %db2 fastmath<fast> : tensor<32xf64>
  %partial = arith.addf %acc2, %first fastmath<fast> : tensor<32xf64>
  %other = arith.mulf %db2, %x fastmath<fast> : tensor<32xf64>
  %result = arith.addf %partial, %other fastmath<fast> : tensor<32xf64>
  tt.return %result, %cube : tensor<32xf64>, tensor<32xf64>
}
