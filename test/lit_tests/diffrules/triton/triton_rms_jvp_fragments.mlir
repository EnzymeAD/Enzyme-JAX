// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=parts outfn=diff argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const,enzyme_const mode=ForwardMode" --canonicalize --enzyme-triton-opt="simplify-rms-jvp=true" --cse | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=parts outfn=diff argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const,enzyme_dup mode=ForwardMode" --canonicalize --enzyme-triton-opt="simplify-rms-jvp=true" --cse | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%b: tensor<64x/%%b: tensor<32x/; /^  %%y =/,/^  %%sum =/s/64x/32x/g' %s | enzymexlamlir-opt --enzyme-wrap="infn=parts outfn=diff argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const,enzyme_const mode=ForwardMode" --canonicalize --enzyme-triton-opt="simplify-rms-jvp=true" --cse | FileCheck %s --check-prefix=KEEP

// Add the two tiles lane by lane before reducing. Keep the original
// sums for an active epsilon or fragments with different shapes.
// CHECK-LABEL: tt.func private @diff(
// CHECK-NOT: "tt.reduce"
// CHECK: %[[XX:.*]] = arith.addf {{.*}} : tensor<64xf64>
// CHECK-NEXT: %[[XD:.*]] = arith.addf {{.*}} : tensor<64xf64>
// CHECK-NEXT: %[[S:.*]]:2 = "tt.reduce"(%[[XX]], %[[XD]])
// CHECK: tt.reduce.return {{.*}} : f64, f64
// CHECK-NOT: "tt.reduce"
// CHECK: %[[INV:.*]] = arith.divf
// CHECK: arith.mulf %[[S]]#1, %[[INV]]
// CHECK: arith.mulf %[[S]]#0, %[[INV]]
// CHECK: math.rsqrt
// CHECK-NOT: arith.divf
// CHECK-COUNT-2: tt.store
// KEEP-LABEL: tt.func private @diff(
// KEEP-COUNT-4: "tt.reduce"
// KEEP-COUNT-3: arith.divf
// KEEP-COUNT-2: tt.store
tt.func public @parts(%a: tensor<64xf32>, %b: tensor<64xf32>, %out: !tt.ptr<f64>,
                      %width: i32, %eps: f64) {
  %n = arith.sitofp %width : i32 to f64
  %x = arith.extf %a : tensor<64xf32> to tensor<64xf64>
  %xx = arith.mulf %x, %x : tensor<64xf64>
  %sx = "tt.reduce"(%xx) <{axis = 0 : i32}> ({
  ^bb0(%l: f64, %h: f64):
    %s = arith.addf %l, %h : f64
    tt.reduce.return %s : f64
  }) : (tensor<64xf64>) -> f64
  %y = arith.extf %b : tensor<64xf32> to tensor<64xf64>
  %yy = arith.mulf %y, %y : tensor<64xf64>
  %sy = "tt.reduce"(%yy) <{axis = 0 : i32}> ({
  ^bb0(%l: f64, %h: f64):
    %s = arith.addf %l, %h : f64
    tt.reduce.return %s : f64
  }) : (tensor<64xf64>) -> f64
  %sum = arith.addf %sx, %sy : f64
  %mean = arith.divf %sum, %n : f64
  %z = arith.addf %mean, %eps : f64
  %r = math.rsqrt %z : f64
  tt.store %out, %r : !tt.ptr<f64>
  tt.return
}
