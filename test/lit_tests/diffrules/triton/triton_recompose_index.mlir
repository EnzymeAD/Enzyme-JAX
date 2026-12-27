// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=linear gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,64" | FileCheck %s --implicit-check-not=arith.div --implicit-check-not=arith.rem --implicit-check-not=arith.muli
// RUN: sed 's/divsi/divui/g;s/remsi/remui/g;s/muli %%q, %%s/muli %%s, %%q/;s/addi %%row, %%r/addi %%r, %%row/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=linear gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,64" | FileCheck %s
// RUN: sed '/^  %%step =/d;s/tt.splat %%step/tt.splat %%stride/;s/i64/i32/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=linear gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,64" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=linear gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,65" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=linear gradient-args=0 gradient-grid=2,1,1" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/divsi/divui/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=linear gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,64" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/remsi %%v,/remsi %%other,/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=linear gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,64" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/remsi %%v, %%width/remsi %%v, %%other/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=linear gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,64" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/dense<64>/dense<-1>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=linear gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,-1" | FileCheck %s --check-prefix=KEEP

// A packed row has stride equal to width. A padded row, an unknown
// stride, or a mismatched quotient and remainder still need the address
// arithmetic. Both signed and unsigned indexing are used in TTIR.
// CHECK-LABEL: tt.func @linear(
// CHECK-NEXT: tt.return %arg2
// KEEP-LABEL: tt.func @linear(
// KEEP: arith.muli
// KEEP: %[[INDEX:.*]] = arith.addi
// KEEP: tt.return %[[INDEX]]
tt.func @linear(%out: !tt.ptr<f32>, %stride: i32, %v: tensor<512xi64>, %other: tensor<512xi64>) -> tensor<512xi64> {
  %width = arith.constant dense<64> : tensor<512xi64>
  %step = arith.extsi %stride : i32 to i64
  %s = tt.splat %step : i64 -> tensor<512xi64>
  %q = arith.divsi %v, %width : tensor<512xi64>
  %r = arith.remsi %v, %width : tensor<512xi64>
  %row = arith.muli %q, %s : tensor<512xi64>
  %i = arith.addi %row, %r : tensor<512xi64>
  tt.return %i : tensor<512xi64>
}
