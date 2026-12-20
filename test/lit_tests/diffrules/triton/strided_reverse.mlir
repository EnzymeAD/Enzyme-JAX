// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=partial outfn=rev argTys=enzyme_active retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=STATIC
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=dynamic outfn=rev argTys=enzyme_active,enzyme_const retTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize | FileCheck %s --check-prefix=DYNAMIC

// Forward IVs 2, 5, 8 require three slots. The IV in the pullback is
// 2 + 3 * reverse_slot, even when the last step is partial.
tt.func @partial(%x: f32) -> f32 {
  %lb = arith.constant 2 : i32
  %ub = arith.constant 9 : i32
  %step = arith.constant 3 : i32
  %r = scf.for %i = %lb to %ub step %step iter_args(%y = %x) -> f32 : i32 {
    %a = math.sin %y : f32
    %b = arith.sitofp %i : i32 to f32
    %v = arith.mulf %a, %b : f32
    scf.yield %v : f32
  }
  tt.return %r : f32
}

tt.func @dynamic(%x: f32, %ub: i32) -> f32 {
  %lb = arith.constant 2 : i32
  %step = arith.constant 3 : i32
  %r = scf.for %i = %lb to %ub step %step iter_args(%y = %x) -> f32 : i32 {
    %a = math.sin %y : f32
    %b = arith.sitofp %i : i32 to f32
    %v = arith.mulf %a, %b : f32
    scf.yield %v : f32
  }
  tt.return %r : f32
}

// STATIC-LABEL: tt.func private @rev(
// STATIC: memref.alloc() : memref<3xf32>
// STATIC: memref.store
// STATIC: scf.for
// STATIC: %[[Q:.*]] = arith.divui {{.*}}, %c3_i32
// STATIC: %[[SLOT:.*]] = arith.subi %c2_i32, %[[Q]]
// STATIC: %[[INDEX:.*]] = arith.index_castui %[[SLOT]]
// STATIC: %[[OFFSET:.*]] = arith.muli %[[SLOT]], %c3_i32
// STATIC: %[[IV:.*]] = arith.addi %[[OFFSET]], %c2_i32
// STATIC: memref.load {{.*}}[%[[INDEX]]]
// STATIC: arith.sitofp %[[IV]]

// A runtime upper bound below the lower bound gives an empty tape.
// DYNAMIC-LABEL: tt.func private @rev(
// DYNAMIC: %[[END:.*]] = arith.maxsi %arg1, %c2_i32
// DYNAMIC: %[[SPAN:.*]] = arith.subi %[[END]], %c2_i32
// DYNAMIC: %[[COUNT:.*]] = arith.ceildivui %[[SPAN]], %c3_i32
// DYNAMIC: %[[SIZE:.*]] = arith.index_castui %[[COUNT]]
// DYNAMIC: memref.alloc(%[[SIZE]]) : memref<?xf32>
// DYNAMIC: enzyme.store
// DYNAMIC: scf.for
// DYNAMIC: %[[Q:.*]] = arith.divui {{.*}}, %c3_i32
// DYNAMIC: %[[REV:.*]] = arith.subi {{.*}}, %[[Q]]
// DYNAMIC: %[[OFFSET:.*]] = arith.muli %[[REV]], %c3_i32
// DYNAMIC: %[[IV:.*]] = arith.addi %[[OFFSET]], %c2_i32
// DYNAMIC: enzyme.load
// DYNAMIC: arith.sitofp %[[IV]]
