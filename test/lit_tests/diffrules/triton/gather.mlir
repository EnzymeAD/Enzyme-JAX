// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=repeated outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=REPEAT
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=rows outfn=rev argTys=enzyme_active,enzyme_const retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=ROWS
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=cols outfn=rev argTys=enzyme_active,enzyme_const retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=COLS
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=one outfn=rev argTys=enzyme_active,enzyme_const retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=ONE
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=batched outfn=rev argTys=enzyme_active,enzyme_const retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=BATCHED
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=inactive outfn=rev argTys=enzyme_const,enzyme_const,enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=CONST
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=pointers outfn=rev argTys=enzyme_dup,enzyme_const retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=PTR

// A seed [a, b, c, d] must contribute [b, 0, a+c, d]. Sum the masked
// cotangents for a source coordinate, then select the corresponding lane.
tt.func @repeated(%x: tensor<4xf32>) -> tensor<4xf32> {
  %idx = arith.constant dense<[2, 0, 2, 3]> : tensor<4xi32>
  %y = tt.gather %x[%idx] {axis = 0 : i32} : (tensor<4xf32>, tensor<4xi32>) -> tensor<4xf32>
  tt.return %y : tensor<4xf32>
}
// REPEAT-LABEL: tt.func private @rev(
// REPEAT-DAG: %[[IDX:.*]] = arith.constant dense<[2, 0, 2, 3]>
// REPEAT-DAG: %[[RANGE:.*]] = tt.make_range {end = 4 : i32, start = 0 : i32}
// REPEAT: scf.for %[[I:arg[0-9]+]] =
// REPEAT: %[[IV:.*]] = tt.splat %[[I]] : i32 -> tensor<4xi32>
// REPEAT: %[[MASK:.*]] = arith.cmpi eq, %[[IV]], %[[IDX]]
// REPEAT: %[[TERMS:.*]] = arith.select %[[MASK]], %arg1,
// REPEAT: %[[SUM:.*]] = "tt.reduce"(%[[TERMS]]) <{axis = 0 : i32}>
// REPEAT: arith.addf
// REPEAT: %[[UPDATE:.*]] = tt.splat %[[SUM]]
// REPEAT: %[[DST:.*]] = arith.cmpi eq, %[[RANGE]],
// REPEAT: arith.select %[[DST]], %[[UPDATE]],
// REPEAT: scf.yield
// REPEAT: tt.return {{.*}} : tensor<4xf32>

tt.func @rows(%x: tensor<4x2xf32>, %idx: tensor<8x2xi16>) -> tensor<8x2xf32> {
  %y = tt.gather %x[%idx] {axis = 0 : i32} : (tensor<4x2xf32>, tensor<8x2xi16>) -> tensor<8x2xf32>
  tt.return %y : tensor<8x2xf32>
}
// ROWS-LABEL: tt.func private @rev(
// ROWS: arith.extui %arg1 : tensor<8x2xi16> to tensor<8x2xi32>
// ROWS: tt.make_range {end = 4 : i32,
// ROWS: tt.expand_dims {{.*}} {axis = 1 : i32}
// ROWS: tt.broadcast {{.*}} -> tensor<4x2xi32>
// ROWS: scf.for
// ROWS: "tt.reduce"({{.*}}) <{axis = 0 : i32}>
// ROWS: tt.expand_dims {{.*}} {axis = 0 : i32}
// ROWS: tt.broadcast {{.*}} -> tensor<4x2xf32>
// ROWS: tt.return {{.*}} : tensor<4x2xf32>

tt.func @cols(%x: tensor<2x8xf32>, %idx: tensor<2x4xi64>) -> tensor<2x4xf32> {
  %y = tt.gather %x[%idx] {axis = 1 : i32} : (tensor<2x8xf32>, tensor<2x4xi64>) -> tensor<2x4xf32>
  tt.return %y : tensor<2x4xf32>
}
// COLS-LABEL: tt.func private @rev(
// COLS: arith.trunci %arg1 : tensor<2x4xi64> to tensor<2x4xi32>
// COLS: tt.make_range {end = 8 : i32,
// COLS: tt.expand_dims {{.*}} {axis = 0 : i32}
// COLS: tt.broadcast {{.*}} -> tensor<2x8xi32>
// COLS: scf.for
// COLS: "tt.reduce"({{.*}}) <{axis = 1 : i32}>
// COLS: tt.expand_dims {{.*}} {axis = 1 : i32}
// COLS: tt.broadcast {{.*}} -> tensor<2x8xf32>
// COLS: tt.return {{.*}} : tensor<2x8xf32>

// One target per row needs neither a loop over vocabulary nor a reduction.
tt.func @one(%x: tensor<16384xf32>, %idx: tensor<1xi32>) -> tensor<1xf32> {
  %y = tt.gather %x[%idx] {axis = 0 : i32} : (tensor<16384xf32>, tensor<1xi32>) -> tensor<1xf32>
  tt.return %y : tensor<1xf32>
}
// ONE-LABEL: tt.func private @rev(
// ONE-NOT: scf.for
// ONE: %[[COL:.*]] = tt.make_range {end = 16384 : i32,
// ONE: %[[IDX:.*]] = tt.broadcast %arg1 : tensor<1xi32> -> tensor<16384xi32>
// ONE: %[[DY:.*]] = tt.broadcast %arg2 : tensor<1xf32> -> tensor<16384xf32>
// ONE: %[[EQ:.*]] = arith.cmpi eq, %[[COL]], %[[IDX]]
// ONE: arith.select %[[EQ]], %[[DY]],
// ONE-NOT: tt.reduce
// ONE-NOT: scf.for
// ONE: tt.return {{.*}} : tensor<16384xf32>

tt.func @batched(%x: tensor<4x8xf32>, %idx: tensor<4x1xi64>) -> tensor<4x1xf32> {
  %y = tt.gather %x[%idx] {axis = 1 : i32} : (tensor<4x8xf32>, tensor<4x1xi64>) -> tensor<4x1xf32>
  tt.return %y : tensor<4x1xf32>
}
// BATCHED-LABEL: tt.func private @rev(
// BATCHED: %[[I:.*]] = arith.trunci %arg1 : tensor<4x1xi64> to tensor<4x1xi32>
// BATCHED: tt.make_range {end = 8 : i32,
// BATCHED: tt.expand_dims {{.*}} {axis = 0 : i32}
// BATCHED: tt.broadcast %[[I]] : tensor<4x1xi32> -> tensor<4x8xi32>
// BATCHED: tt.broadcast %arg2 : tensor<4x1xf32> -> tensor<4x8xf32>
// BATCHED: arith.cmpi eq
// BATCHED: arith.select
// BATCHED-NOT: scf.for
// BATCHED: tt.return {{.*}} : tensor<4x8xf32>

// A constant gather feeding an active product needs no scatter-add.
tt.func @inactive(%x: tensor<4xf32>, %idx: tensor<8xi32>, %scale: tensor<8xf32>) -> tensor<8xf32> {
  %y = tt.gather %x[%idx] {axis = 0 : i32} : (tensor<4xf32>, tensor<8xi32>) -> tensor<8xf32>
  %z = arith.mulf %y, %scale : tensor<8xf32>
  tt.return %z : tensor<8xf32>
}
// CONST-LABEL: tt.func private @rev(
// CONST: tt.gather %arg0[%arg1]
// CONST-NOT: scf.for
// CONST-NOT: "tt.reduce"
// CONST: tt.return

// Pointer gathers redirect atomic gradient contributions to the matching
// shadow addresses without building a floating-point gather pullback.
tt.func @pointers(%x: !tt.ptr<f32>, %idx: tensor<4xi32>) -> tensor<4xf32> {
  %base = tt.splat %x : !tt.ptr<f32> -> tensor<8x!tt.ptr<f32>>
  %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %p = tt.addptr %base, %r : tensor<8x!tt.ptr<f32>>, tensor<8xi32>
  %q = tt.gather %p[%idx] {axis = 0 : i32} : (tensor<8x!tt.ptr<f32>>, tensor<4xi32>) -> tensor<4x!tt.ptr<f32>>
  %y = tt.load %q : tensor<4x!tt.ptr<f32>>
  tt.return %y : tensor<4xf32>
}
// PTR-LABEL: tt.func private @rev(
// PTR: %[[BASE:.*]] = tt.splat %arg1
// PTR: %[[P:.*]] = tt.addptr %[[BASE]],
// PTR: %[[Q:.*]] = tt.gather %[[P]][%arg2]
// PTR-NOT: scf.for
// PTR: tt.atomic_rmw fadd, relaxed, gpu, %[[Q]],
// PTR: tt.return
