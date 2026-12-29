// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=normalize outfn=diff argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const,enzyme_const mode=ForwardMode" --canonicalize --enzyme-triton-opt="simplify-rms-jvp=true" --cse | FileCheck %s
// RUN: sed 's/^  tt.return/  tt.store %%rout, %%r : !tt.ptr<f64>\n  tt.return/' %s | enzymexlamlir-opt --enzyme-wrap="infn=normalize outfn=diff argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const,enzyme_const mode=ForwardMode" --canonicalize --enzyme-triton-opt="simplify-rms-jvp=true" --cse | FileCheck %s --check-prefix=KEEP

// Reuse y = x*r in dx*r + y*(-mean(x*dx)*r*r).
// CHECK-LABEL: tt.func private @diff(
// CHECK: %[[R:.*]] = math.rsqrt
// CHECK: %[[T:.*]] = arith.mulf {{.*}}, %[[R]] : f64
// CHECK: %[[U:.*]] = arith.mulf %[[T]], %[[R]] : f64
// CHECK: %[[NEG:.*]] = arith.negf %[[U]] : f64
// CHECK: %[[D:.*]] = tt.splat %[[NEG]]
// CHECK: %[[S:.*]] = tt.splat %[[R]]
// CHECK: %[[Y:.*]] = arith.mulf {{.*}}, %[[S]] : tensor<64xf64>
// CHECK: %[[TERM:.*]] = arith.mulf %[[D]], %[[Y]]
// CHECK: arith.addf {{.*}}, %[[TERM]]
// CHECK: tt.store {{.*}}, %[[Y]]

// If the inverse RMS is an output, its derivative needs all three factors.
// KEEP-LABEL: tt.func private @diff(
// KEEP: %[[R:.*]] = math.rsqrt
// KEEP: %[[T:.*]] = arith.mulf {{.*}}, %[[R]] : f64
// KEEP: %[[U:.*]] = arith.mulf %[[T]], %[[R]] : f64
// KEEP: %[[N:.*]] = arith.negf %[[R]]
// KEEP: %[[DR:.*]] = arith.mulf %[[U]], %[[N]]
// KEEP: tt.splat %[[DR]]
// KEEP: tt.store {{.*}}, %[[DR]] : !tt.ptr<f64>
tt.func public @normalize(%a: tensor<64xf32>, %out: tensor<64x!tt.ptr<f64>>,
                          %rout: !tt.ptr<f64>, %width: i32, %eps: f64) {
  %n = arith.sitofp %width : i32 to f64
  %x = arith.extf %a : tensor<64xf32> to tensor<64xf64>
  %xx = arith.mulf %x, %x : tensor<64xf64>
  %sx = "tt.reduce"(%xx) <{axis = 0 : i32}> ({
  ^bb0(%l: f64, %h: f64):
    %s = arith.addf %l, %h : f64
    tt.reduce.return %s : f64
  }) : (tensor<64xf64>) -> f64
  %mean = arith.divf %sx, %n : f64
  %z = arith.addf %mean, %eps : f64
  %r = math.rsqrt %z : f64
  %scale = tt.splat %r : f64 -> tensor<64xf64>
  %y = arith.mulf %x, %scale : tensor<64xf64>
  tt.store %out, %y : tensor<64x!tt.ptr<f64>>
  tt.return
}
