// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=flat gradient-args=1 gradient-grid=4,1,1 cuda-atomic-add=true" | FileCheck %s
// RUN: sed 's/f16/bf16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=flat gradient-args=1 gradient-grid=4,1,1 cuda-atomic-add=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=flat gradient-args=1 gradient-grid=4,1,1" | FileCheck %s --check-prefix=MASKED
// RUN: sed 's/arith.cmpi slt/arith.cmpi sle/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=flat gradient-args=1 gradient-grid=4,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=MASKED
// RUN: sed 's/%%n: i32)/%%n: i32 {tt.divisibility = 16 : i32})/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=flat gradient-args=1 gradient-grid=4,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=MASKED
// RUN: sed 's/tt.divisibility = 16/tt.divisibility = 2/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=flat gradient-args=1 gradient-grid=4,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=MASKED
// RUN: sed 's/constant 1024 : i64/constant 512 : i64/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=flat gradient-args=1 gradient-grid=4,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=MASKED
// RUN: sed 's/%%dst, %%index/%%dst, %%lane/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=flat gradient-args=1 gradient-grid=4,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=MASKED
// RUN: sed -e 's/%%n: i32) {/%%n: i32) -> tensor<1024xf16> {/' -e 's/^  tt.return$/  tt.return %%yval : tensor<1024xf16>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=flat gradient-args=1 gradient-grid=4,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=MASKED

// Keep the memory operations and the arithmetic under one uniform guard.
// The boundary path must preserve the original nonzero load fallback.
// CHECK-LABEL: tt.func public @flat(
// CHECK: %[[TAIL:.*]] = arith.cmpi slt
// CHECK: %[[ALL:.*]] = arith.cmpi sle
// CHECK: scf.if %[[ALL]] {
// CHECK-NOT: scf.if
// CHECK: %[[X:.*]] = tt.load %{{[a-zA-Z0-9_]+}} : tensor
// CHECK: %[[Y:.*]] = arith.negf %[[X]]
// CHECK: tt.store %{{[a-zA-Z0-9_]+}}, %[[Y]] : tensor
// CHECK-NEXT: } else {
// CHECK-NOT: scf.if
// CHECK: %[[TX:.*]] = tt.load %{{[a-zA-Z0-9_]+}}, %[[TAIL]], %{{.*}} : tensor
// CHECK: %[[TY:.*]] = arith.negf %[[TX]]
// CHECK: tt.store %{{[a-zA-Z0-9_]+}}, %[[TY]], %[[TAIL]] : tensor
// CHECK-NEXT: }
// CHECK-NEXT: tt.return
// MASKED-LABEL: tt.func public @flat(
// MASKED-NOT: scf.if
// MASKED: tt.load %{{.*}}, %{{.*}}, %{{.*}} : tensor
// MASKED-NOT: scf.if
// MASKED: tt.store %{{.*}}, %{{.*}}, %{{.*}} : tensor
tt.func public @flat(%x: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %y: !tt.ptr<f16> {tt.divisibility = 16 : i32}, %n: i32) {
  %one = arith.constant dense<1.0> : tensor<1024xf16>
  %width = arith.constant 1024 : i64
  %id = tt.get_program_id x : i32
  %pid = arith.extsi %id : i32 to i64
  %start = arith.muli %pid, %width : i64
  %range = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
  %lane = arith.extsi %range : tensor<1024xi32> to tensor<1024xi64>
  %base = tt.splat %start : i64 -> tensor<1024xi64>
  %index = arith.addi %base, %lane : tensor<1024xi64>
  %end = arith.extsi %n : i32 to i64
  %limit = tt.splat %end : i64 -> tensor<1024xi64>
  %valid = arith.cmpi slt, %index, %limit : tensor<1024xi64>
  %src = tt.splat %x : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
  %dst = tt.splat %y : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
  %xp = tt.addptr %src, %index : tensor<1024x!tt.ptr<f16>>, tensor<1024xi64>
  %yp = tt.addptr %dst, %index : tensor<1024x!tt.ptr<f16>>, tensor<1024xi64>
  %xval = tt.load %xp, %valid, %one : tensor<1024x!tt.ptr<f16>>
  %yval = arith.negf %xval : tensor<1024xf16>
  tt.store %yp, %yval, %valid : tensor<1024x!tt.ptr<f16>>
  tt.return
}
