// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="expand-padded-dots=true" | FileCheck %s --implicit-check-not=tt.dot
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/dense<2>/dense<8>/g' %s | enzymexlamlir-opt --enzyme-triton-opt="expand-padded-dots=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%bm, %%zero/%%bm, %%one/' %s | enzymexlamlir-opt --enzyme-triton-opt="expand-padded-dots=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%bm, %%zero :/%%bm, %%zero {isVolatile = true} :/' %s | enzymexlamlir-opt --enzyme-triton-opt="expand-padded-dots=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%a, %%b, %%acc :/%%a, %%b, %%acc, inputPrecision = tf32 :/' %s | enzymexlamlir-opt --enzyme-triton-opt="expand-padded-dots=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%mb = tt.expand_dims %%active/%%mb = tt.expand_dims %%other/' %s | enzymexlamlir-opt --enzyme-triton-opt="expand-padded-dots=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%ab, %%ak/%%ab, %%bk/' %s | enzymexlamlir-opt --enzyme-triton-opt="expand-padded-dots=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.store %%p, %%v/tt.store %%p, %%a/' %s | enzymexlamlir-opt --enzyme-triton-opt="expand-padded-dots=true" | FileCheck %s --check-prefix=KEEP

// Retain both tail predicates and the nonzero accumulator. The two bases
// can alias the intervening store, so only the LHS may be read before it.
// CHECK-LABEL: tt.func @padded(
// CHECK: %[[A0:.*]] = tt.load %arg0, %arg2, {{.*}}evict_first{{.*}} : tensor<16x1x!tt.ptr<f32>>
// CHECK: %[[A1P:.*]] = tt.addptr %arg0,
// CHECK: %[[A1:.*]] = tt.load %[[A1P]], %arg2, {{.*}}evict_first
// CHECK: tt.store
// CHECK: %[[B0:.*]] = tt.load %arg1, %arg3, {{.*}} : tensor<1x16x!tt.ptr<f32>>
// CHECK: %[[B1P:.*]] = tt.addptr %arg1,
// CHECK: %[[B1:.*]] = tt.load %[[B1P]], %arg3,
// CHECK: %[[X:.*]] = tt.broadcast %[[A0]]
// CHECK: %[[Y:.*]] = tt.broadcast %[[B0]]
// CHECK: %[[P:.*]] = arith.mulf %[[X]], %[[Y]]
// CHECK: %[[S:.*]] = arith.addf %arg4, %[[P]]
// CHECK: %[[U:.*]] = tt.broadcast %[[A1]]
// CHECK: %[[V:.*]] = tt.broadcast %[[B1]]
// CHECK: %[[Q:.*]] = arith.mulf %[[U]], %[[V]]
// CHECK: %[[R:.*]] = arith.addf %[[S]], %[[Q]]
// CHECK: tt.return %[[R]]
// KEEP-LABEL: tt.func @padded(
// KEEP: tt.dot
tt.func @padded(%x: tensor<16x1x!tt.ptr<f32>>, %y: tensor<1x16x!tt.ptr<f32>>,
                %rows: tensor<16x1xi1>, %cols: tensor<1x16xi1>,
                %acc: tensor<16x16xf32>, %p: tensor<16x16x!tt.ptr<f32>>,
                %v: tensor<16x16xf32>) -> tensor<16x16xf32> {
  %zero = arith.constant dense<0.0> : tensor<16x16xf32>
  %one = arith.constant dense<1.0> : tensor<16x16xf32>
  %two = arith.constant dense<2> : tensor<16xi32>
  %three = arith.constant dense<3> : tensor<16xi32>
  %k = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %active = arith.cmpi slt, %k, %two : tensor<16xi32>
  %other = arith.cmpi slt, %k, %three : tensor<16xi32>
  %ka = tt.expand_dims %k {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
  %kb = tt.expand_dims %k {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
  %bound = arith.constant dense<2> : tensor<1x16xi32>
  %ma = arith.cmpi slt, %ka, %bound : tensor<1x16xi32>
  %mb = tt.expand_dims %active {axis = 1 : i32} : tensor<16xi1> -> tensor<16x1xi1>
  %ar = tt.broadcast %rows : tensor<16x1xi1> -> tensor<16x16xi1>
  %ac = tt.broadcast %ma : tensor<1x16xi1> -> tensor<16x16xi1>
  %am = arith.andi %ar, %ac : tensor<16x16xi1>
  %br = tt.broadcast %mb : tensor<16x1xi1> -> tensor<16x16xi1>
  %bc = tt.broadcast %cols : tensor<1x16xi1> -> tensor<16x16xi1>
  %bm = arith.andi %br, %bc : tensor<16x16xi1>
  %ab = tt.broadcast %x : tensor<16x1x!tt.ptr<f32>> -> tensor<16x16x!tt.ptr<f32>>
  %bb = tt.broadcast %y : tensor<1x16x!tt.ptr<f32>> -> tensor<16x16x!tt.ptr<f32>>
  %ak = tt.broadcast %ka : tensor<1x16xi32> -> tensor<16x16xi32>
  %bk = tt.broadcast %kb : tensor<16x1xi32> -> tensor<16x16xi32>
  %ap = tt.addptr %ab, %ak : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
  %bp = tt.addptr %bb, %bk : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
  %a = tt.load %ap, %am, %zero {cachePolicy = #tt.cache_policy<cache_modifier = none, eviction_policy = evict_first>} : tensor<16x16x!tt.ptr<f32>>
  tt.store %p, %v : tensor<16x16x!tt.ptr<f32>>
  %b = tt.load %bp, %bm, %zero : tensor<16x16x!tt.ptr<f32>>
  %d = tt.dot %a, %b, %acc : tensor<16x16xf32> * tensor<16x16xf32> -> tensor<16x16xf32>
  tt.return %d : tensor<16x16xf32>
}
