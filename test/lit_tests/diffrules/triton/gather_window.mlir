// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=window outfn=rev argTys=enzyme_active,enzyme_const retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --implicit-check-not=scf.for --implicit-check-not=tt.reduce
// RUN: sed 's/arith.addi %%s, %%i/arith.addi %%s, %%s/' %s | enzymexlamlir-opt --enzyme-wrap="infn=window outfn=rev argTys=enzyme_active,enzyme_const retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=REPEATED

// A runtime window can start anywhere within a row. Form the inverse
// coordinate, keep the gather itself in bounds and zero all other lanes.
tt.func @window(%x: tensor<4x16xf32>, %offset: i32) -> tensor<4x8xf32> {
  %i = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %s = tt.splat %offset : i32 -> tensor<8xi32>
  %r = arith.addi %s, %i : tensor<8xi32>
  %col = tt.expand_dims %r {axis = 0 : i32} : tensor<8xi32> -> tensor<1x8xi32>
  %idx = tt.broadcast %col : tensor<1x8xi32> -> tensor<4x8xi32>
  %y = tt.gather %x[%idx] {axis = 1 : i32} : (tensor<4x16xf32>, tensor<4x8xi32>) -> tensor<4x8xf32>
  tt.return %y : tensor<4x8xf32>
}
// CHECK-LABEL: tt.func private @rev(
// CHECK-DAG: %[[LIMIT:.*]] = arith.constant dense<8>
// CHECK-DAG: %[[MASK:.*]] = arith.constant dense<7>
// CHECK-DAG: %[[P:.*]] = tt.splat %arg1 : i32 -> tensor<4x16xi32>
// CHECK-DAG: tt.make_range {end = 16 : i32, start = 0 : i32}
// CHECK: %[[J:.*]] = arith.subi {{.*}}, %[[P]]
// CHECK-DAG: %[[USE:.*]] = arith.cmpi ult, %[[J]], %[[LIMIT]]
// CHECK-DAG: %[[SAFE:.*]] = arith.andi %[[J]], %[[MASK]]
// CHECK: %[[TILE:.*]] = tt.gather %arg2[%[[SAFE]]] {axis = 1 : i32}
// CHECK: arith.select %[[USE]], %[[TILE]],
// CHECK: tt.return
// REPEATED-LABEL: tt.func private @rev(
// REPEATED: scf.for
// REPEATED: "tt.reduce"
// REPEATED: tt.return
