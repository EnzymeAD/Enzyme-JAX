// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=terms gradient-args=6 gradient-grid=1,1,1" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=terms" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%r =/s/%%x, %%c/%%gap, %%c/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terms gradient-args=6 gradient-grid=1,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/f64/f32/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terms gradient-args=6 gradient-grid=1,1,1" | FileCheck %s
// RUN: sed 's/f64/f16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terms gradient-args=6 gradient-grid=1,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%p =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terms gradient-args=6 gradient-grid=1,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%q =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terms gradient-args=6 gradient-grid=1,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%r =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terms gradient-args=6 gradient-grid=1,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%sum =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terms gradient-args=6 gradient-grid=1,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%result =/s/ fastmath<fast>//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terms gradient-args=6 gradient-grid=1,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  tt.return/s/%%x/%%p/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terms gradient-args=6 gradient-grid=1,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  tt.return/s/%%x/%%sum/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terms gradient-args=6 gradient-grid=1,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  tt.return/s/%%x/%%r/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terms gradient-args=6 gradient-grid=1,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^  %%r =/s/%%x, %%c/%%b, %%c/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=terms gradient-args=6 gradient-grid=1,1,1" | FileCheck %s --check-prefix=OTHER

// CHECK-LABEL: tt.func @terms(
// CHECK-DAG: %[[U:.*]] = arith.mulf %arg1, %arg2 fastmath<fast>
// CHECK-DAG: %[[S:.*]] = arith.addf %[[U]], %arg3 fastmath<fast>
// CHECK-DAG: %[[P:.*]] = arith.mulf %arg4, %[[S]] fastmath<fast>
// CHECK-DAG: %[[A:.*]] = arith.addf %arg0, %arg5 fastmath<fast>
// CHECK: %[[G:.*]] = arith.addf %[[A]], %[[P]] fastmath<fast>
// CHECK: tt.return %[[G]], %arg4
// OTHER-LABEL: tt.func @terms(
// OTHER-COUNT-2: arith.mulf
// OTHER-NOT: arith.mulf
// OTHER: tt.return
// KEEP-LABEL: tt.func @terms(
// KEEP-COUNT-3: arith.mulf
// KEEP: tt.return
tt.func @terms(%acc: tensor<32xf64>, %a: tensor<32xf64>, %b: tensor<32xf64>, %c: tensor<32xf64>, %x: tensor<32xf64>, %gap: tensor<32xf64>, %out: !tt.ptr<f64>) -> (tensor<32xf64>, tensor<32xf64>) {
  %p = arith.mulf %a, %x fastmath<fast> : tensor<32xf64>
  %q = arith.mulf %p, %b fastmath<fast> : tensor<32xf64>
  %base = arith.addf %acc, %q fastmath<fast> : tensor<32xf64>
  %sum = arith.addf %base, %gap fastmath<fast> : tensor<32xf64>
  %r = arith.mulf %x, %c fastmath<fast> : tensor<32xf64>
  %result = arith.addf %sum, %r fastmath<fast> : tensor<32xf64>
  tt.return %result, %x : tensor<32xf64>, tensor<32xf64>
}
