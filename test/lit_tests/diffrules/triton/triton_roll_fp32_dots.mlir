// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=project roll-fp32-dots=true" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=project tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%c0 : tensor/%%c0, inputPrecision = tf32 : tensor/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=project roll-fp32-dots=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%bp, %%mask, %%zero :/%%bp, %%mask, %%zero {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=project roll-fp32-dots=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/^  \/\/ WRITE/  tt.store %%xp, %%zero : tensor<64x64x!tt.ptr<f32>>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=project roll-fp32-dots=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/^  \/\/ EXTRA/  tt.store %%xp, %%a : tensor<64x64x!tt.ptr<f32>>/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=project roll-fp32-dots=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%bp, %%mask, %%zero :/%%bp, %%mask :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=project roll-fp32-dots=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%bt, %%c0 :/%%bt, %%a :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=project roll-fp32-dots=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/64/32/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=project roll-fp32-dots=true" | FileCheck %s --check-prefix=KEEP

// RUN: not enzymexlamlir-opt %s --enzyme-triton-opt="roll-fp32-dots=true" 2>&1 | FileCheck %s --check-prefix=NONAME
// NONAME: roll-fp32-dots requires a function name

// The projected tiles share one weight. All three loads must use the
// original tail predicate at the offset of the current K slice. Preserve
// each initial accumulator, including the second one.
// CHECK-LABEL: tt.func @project(
// CHECK: %[[STEP:.+]] = arith.constant 16 : i32
// CHECK: %[[R:[^: ]+]]:2 = scf.for %[[K:[^ ]+]] = {{.*}} step %[[STEP]] iter_args(%[[C0:[^ ]+]] = %arg3, %[[C1:[^ ]+]] = %arg4)
// CHECK-DAG: %[[LANE:.*]] = tt.make_range {end = 16 : i32, start = 0 : i32}
// CHECK-DAG: %[[BASE:.*]] = tt.splat %[[K]]
// CHECK: %[[INDEX:.*]] = arith.addi %[[BASE]], %[[LANE]]
// CHECK: arith.cmpi slt, %[[INDEX]],
// CHECK-COUNT-3: tt.load {{.*}} : tensor<64x16x!tt.ptr<f32>>
// CHECK-NOT: tt.load
// CHECK: %[[FIRST:.*]] = tt.dot {{.*}}, %[[W:.*]], %[[C0]] : tensor<64x16xf32> * tensor<16x64xf32> -> tensor<64x64xf32>
// CHECK: %[[SECOND:.*]] = tt.dot {{.*}}, %[[W]], %[[C1]] : tensor<64x16xf32> * tensor<16x64xf32> -> tensor<64x64xf32>
// CHECK: scf.yield %[[FIRST]], %[[SECOND]]
// CHECK: tt.return %[[R]]#0, %[[R]]#1
// KEEP-LABEL: tt.func @project(
// KEEP-NOT: scf.for
// KEEP: tt.dot
// KEEP: tt.dot
// KEEP: tt.return
tt.func @project(%x: tensor<64x1x!tt.ptr<f32>>, %y: tensor<64x1x!tt.ptr<f32>>,
                 %w: tensor<64x1x!tt.ptr<f32>>, %c0: tensor<64x64xf32>,
                 %c1: tensor<64x64xf32>) -> (tensor<64x64xf32>, tensor<64x64xf32>) {
  %zero = arith.constant dense<0.0> : tensor<64x64xf32>
  %width = arith.constant dense<41> : tensor<64xi32>
  %range = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32>
  %active = arith.cmpi slt, %range, %width : tensor<64xi32>
  %expanded = tt.expand_dims %active {axis = 0 : i32} : tensor<64xi1> -> tensor<1x64xi1>
  %mask = tt.broadcast %expanded : tensor<1x64xi1> -> tensor<64x64xi1>
  %k = tt.expand_dims %range {axis = 0 : i32} : tensor<64xi32> -> tensor<1x64xi32>
  %offset = tt.broadcast %k : tensor<1x64xi32> -> tensor<64x64xi32>
  %xb = tt.broadcast %x : tensor<64x1x!tt.ptr<f32>> -> tensor<64x64x!tt.ptr<f32>>
  %yb = tt.broadcast %y : tensor<64x1x!tt.ptr<f32>> -> tensor<64x64x!tt.ptr<f32>>
  %wb = tt.broadcast %w : tensor<64x1x!tt.ptr<f32>> -> tensor<64x64x!tt.ptr<f32>>
  %xp = tt.addptr %xb, %offset : tensor<64x64x!tt.ptr<f32>>, tensor<64x64xi32>
  %yp = tt.addptr %yb, %offset : tensor<64x64x!tt.ptr<f32>>, tensor<64x64xi32>
  %bp = tt.addptr %wb, %offset : tensor<64x64x!tt.ptr<f32>>, tensor<64x64xi32>
  %a = tt.load %xp, %mask, %zero : tensor<64x64x!tt.ptr<f32>>
  // WRITE
  %b = tt.load %bp, %mask, %zero : tensor<64x64x!tt.ptr<f32>>
  %bt = tt.trans %b {order = array<i32: 1, 0>} : tensor<64x64xf32> -> tensor<64x64xf32>
  %left = tt.dot %a, %bt, %c0 : tensor<64x64xf32> * tensor<64x64xf32> -> tensor<64x64xf32>
  %a1 = tt.load %yp, %mask, %zero : tensor<64x64x!tt.ptr<f32>>
  %right = tt.dot %a1, %bt, %c1 : tensor<64x64xf32> * tensor<64x64xf32> -> tensor<64x64xf32>
  // EXTRA
  tt.return %left, %right : tensor<64x64xf32>, tensor<64x64xf32>
}
