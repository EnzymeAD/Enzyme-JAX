// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s
// RUN: sed 's/bf16/f16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s
// RUN: sed 's/) {$/) -> tensor<16xbf16> {/; s/^  tt.return$/  tt.return %%out_x : tensor<16xbf16>/' %s | enzymexlamlir-opt --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/xf32>/xbf16>/g; /arith.extf/d; /arith.truncf/d; s/%%xin =/%%x =/; s/%%yin =/%%y =/; s/%%out_x :/%%left :/; s/%%out_y :/%%right :/' %s | enzymexlamlir-opt --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="polynomial-output-args=2" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.load %%px :/tt.load %%px {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%xx =/%%in =/; /^  %%in = arith.mulf/a\  %%lo = arith.truncf %%in : tensor<16xf32> to tensor<16xbf16>\n  %%xx = arith.extf %%lo : tensor<16xbf16> to tensor<16xf32>' %s | enzymexlamlir-opt --enzyme-triton-opt="polynomial-output-args=2,3" | FileCheck %s --check-prefix=KEEP

// Share only inside the wide projection. Keep the input and output
// conversions, including in a kernel that stores both outputs at the end.
// CHECK-LABEL: tt.func @project(
// CHECK: arith.extf
// CHECK: arith.extf
// CHECK: %[[DIFF:.*]] = arith.subf
// CHECK: %[[S:.*]] = arith.mulf %[[DIFF]],
// CHECK: %[[T:.*]] = arith.mulf %[[DIFF]],
// CHECK: %[[X:.*]] = arith.truncf %[[S]]
// CHECK: %[[Y:.*]] = arith.truncf %[[T]]
// CHECK: tt.store {{.*}}, %[[X]]
// CHECK: tt.store {{.*}}, %[[Y]]
// KEEP-LABEL: tt.func @project(
// KEEP: arith.subf
// KEEP: arith.addf
// KEEP: tt.store
tt.func @project(%xp: !tt.ptr<bf16>, %yp: !tt.ptr<bf16>, %s: !tt.ptr<bf16>, %t: !tt.ptr<bf16>) {
  %two = arith.constant dense<2.0> : tensor<16xf32>
  %three = arith.constant dense<3.0> : tensor<16xf32>
  %minus = arith.constant dense<-3.0> : tensor<16xf32>
  %px = tt.splat %xp : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
  %py = tt.splat %yp : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
  %ps = tt.splat %s : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
  %pt = tt.splat %t : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
  %xin = tt.load %px : tensor<16x!tt.ptr<bf16>>
  %yin = tt.load %py : tensor<16x!tt.ptr<bf16>>
  %x = arith.extf %xin : tensor<16xbf16> to tensor<16xf32>
  %y = arith.extf %yin : tensor<16xbf16> to tensor<16xf32>
  %xx = arith.mulf %x, %x : tensor<16xf32>
  %yy = arith.mulf %y, %y : tensor<16xf32>
  %a = arith.mulf %xx, %two : tensor<16xf32>
  %b = arith.mulf %yy, %two : tensor<16xf32>
  %c = arith.mulf %xx, %three : tensor<16xf32>
  %d = arith.mulf %yy, %minus : tensor<16xf32>
  %x2 = arith.mulf %a, %xx : tensor<16xf32>
  %y2 = arith.mulf %b, %yy : tensor<16xf32>
  %x3 = arith.mulf %c, %xx : tensor<16xf32>
  %y3 = arith.mulf %d, %yy : tensor<16xf32>
  %left = arith.subf %x2, %y2 : tensor<16xf32>
  %right = arith.addf %y3, %x3 : tensor<16xf32>
  %out_x = arith.truncf %left : tensor<16xf32> to tensor<16xbf16>
  %out_y = arith.truncf %right : tensor<16xf32> to tensor<16xbf16>
  tt.store %ps, %out_x : tensor<16x!tt.ptr<bf16>>
  tt.store %pt, %out_y : tensor<16x!tt.ptr<bf16>>
  tt.return
}
