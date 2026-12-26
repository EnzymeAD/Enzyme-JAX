// RUN: enzymexlamlir-opt %s --simplify-affine-exprs --split-input-file | FileCheck %s
// RUN: enzymexlamlir-opt %s --affine-cfg --canonicalize --split-input-file | FileCheck %s --check-prefix=CFG

#map_mod54 = affine_map<(d0, d1) -> ((d0 + d1 * 16) mod 54)>
#map_mod22 = affine_map<(d0, d1, d2, d3) -> ((d0 + d2 * 16 + (d1 + d3 * 16) floordiv 54) mod 22)>
#map_div22 = affine_map<(d0, d1, d2, d3) -> ((d0 + d2 * 16 + (d1 + d3 * 16) floordiv 54) floordiv 22)>
#set_grid = affine_set<(d0, d1, d2, d3) : (-d0 - d1 * 16 + 21 >= 0, d3 + d2 * 16 >= 0, d2 * -16 - d3 + 53 >= 0)>

// Inside affine.if #set_grid, 0 <= d1 + d3 * 16 <= 53 and 0 <= d0 + d2 * 16 <= 21.
// Simplifying affine.apply against the enclosing domain removes mod 54, mod 22,
// and folds floordiv 22 to 0, letting affine-cfg collapse the tiled parallel
// loop and eliminate the affine.if.
func.func @simplify_apply_under_affine_if(%dst: memref<4x22x54xf64>, %src: memref<4x22x54xf64>, %kref: memref<1xi64>) {
  %c-1 = arith.constant -1 : index
  affine.parallel (%by, %ty, %bx, %tx) = (0, 0, 0, 0) to (2, 16, 4, 16) {
    affine.if #set_grid(%ty, %by, %bx, %tx) {
      %k64 = affine.load %kref[0] : memref<1xi64>
      %k = arith.index_cast %k64 : i64 to index
      %i = affine.apply #map_mod54(%tx, %bx)
      %j = affine.apply #map_mod22(%ty, %tx, %by, %bx)
      %z = affine.apply #map_div22(%ty, %tx, %by, %bx)
      %zk = arith.addi %z, %k : index
      %k0 = arith.addi %zk, %c-1 : index
      %v = memref.load %src[%k0, %j, %i] : memref<4x22x54xf64>
      memref.store %v, %dst[%k0, %j, %i] : memref<4x22x54xf64>
    }
  }
  return
}

// CHECK-DAG: #[[$MAP_LIN:.+]] = affine_map<(d0, d1) -> (d0 + d1 * 16)>
// CHECK-LABEL: func.func @simplify_apply_under_affine_if
// CHECK-SAME: (%[[DST:.*]]: memref<4x22x54xf64>, %[[SRC:.*]]: memref<4x22x54xf64>, %[[KREF:.*]]: memref<1xi64>)
// CHECK-DAG:     %[[CM1:.*]] = arith.constant -1 : index
// CHECK:         affine.parallel (%[[BY:.*]], %[[TY:.*]], %[[BX:.*]], %[[TX:.*]]) = (0, 0, 0, 0) to (2, 16, 4, 16)
// CHECK:           affine.if
// CHECK-NOT:         mod 54
// CHECK-NOT:         mod 22
// CHECK-NOT:         floordiv 22
// CHECK:             %[[K64:.+]] = affine.load %[[KREF]][0]
// CHECK:             %[[K:.+]] = arith.index_cast %[[K64]] : i64 to index
// CHECK:             %[[I:.+]] = affine.apply #[[$MAP_LIN]](%[[TX]], %[[BX]])
// CHECK:             %[[J:.+]] = affine.apply #[[$MAP_LIN]](%[[TY]], %[[BY]])
// CHECK:             %[[K0:.+]] = arith.addi %[[K]], %[[CM1]] : index
// CHECK:             %[[V:.+]] = memref.load %[[SRC]][%[[K0]], %[[J]], %[[I]]]
// CHECK:             memref.store %[[V]], %[[DST]][%[[K0]], %[[J]], %[[I]]]

// CFG-LABEL: func.func @simplify_apply_under_affine_if
// CFG-SAME: (%[[DST:.*]]: memref<4x22x54xf64>, %[[SRC:.*]]: memref<4x22x54xf64>, %[[KREF:.*]]: memref<1xi64>)
// CFG-DAG:     %[[CM1:.*]] = arith.constant -1 : index
// CFG-NOT:     affine.if
// CFG:         affine.parallel (%[[J:.+]], %[[I:.+]]) = (0, 0) to (22, 54)
// CFG:           %[[K64:.+]] = affine.load %[[KREF]][0]
// CFG:           %[[K:.+]] = arith.index_cast %[[K64]] : i64 to index
// CFG:           %[[K0:.+]] = arith.addi %[[K]], %[[CM1]] : index
// CFG:           %[[V:.+]] = memref.load %[[SRC]][%[[K0]], %[[J]], %[[I]]]
// CFG:           memref.store %[[V]], %[[DST]][%[[K0]], %[[J]], %[[I]]]

// -----

#map_mod54_unbounded = affine_map<(d0, d1) -> ((d0 + d1 * 16) mod 54)>

// Negative: without an enclosing bound proving d0 + d1 * 16 < 54, mod 54 must
// stay intact.
func.func @keep_unbounded_apply(%dst: memref<54xindex>) {
  affine.parallel (%bx, %tx) = (0, 0) to (4, 16) {
    %i = affine.apply #map_mod54_unbounded(%tx, %bx)
    memref.store %i, %dst[%i] : memref<54xindex>
  }
  return
}

// CHECK: #[[$MAP_MOD:.+]] = affine_map<(d0, d1) -> ((d0 + d1 * 16) mod 54)>
// CHECK-LABEL: func.func @keep_unbounded_apply
// CHECK:         affine.parallel (%[[BX:.*]], %[[TX:.*]]) = (0, 0) to (4, 16)
// CHECK:           affine.apply #[[$MAP_MOD]](%[[TX]], %[[BX]])

// -----

#map_order = affine_map<(d0, d1) -> (d0 * 2 + d1)>

// Negative: when the enclosing domain does not simplify the expression,
// SimplifyApplyAffineExprs must not reorder operands via sortSum churn.
func.func @no_sortsum_reorder_churn(%dst: memref<8xindex>) {
  affine.parallel (%a, %b) = (0, 0) to (4, 2) {
    %idx = affine.apply #map_order(%a, %b)
    memref.store %idx, %dst[%idx] : memref<8xindex>
  }
  return
}

// CHECK: #[[$MAP_ORD:.+]] = affine_map<(d0, d1) -> (d0 * 2 + d1)>
// CHECK-LABEL: func.func @no_sortsum_reorder_churn
// CHECK:         affine.parallel (%[[A:.*]], %[[B:.*]]) = (0, 0) to (4, 2)
// CHECK:           affine.apply #[[$MAP_ORD]](%[[A]], %[[B]])

// -----

// Identity fold to a dim operand, a symbol operand, and unused operand pruning.
func.func @identity_and_prune(%N: index, %dst: memref<16xindex>) {
  affine.for %i = 0 to 16 {
    %a = affine.apply affine_map<(d0) -> (d0 mod 16)>(%i)
    memref.store %a, %dst[%i] : memref<16xindex>
    affine.if affine_set<()[s0] : (s0 >= 0, 15 - s0 >= 0)>()[%N] {
      %s = affine.apply affine_map<()[s0] -> (s0 mod 16)>()[%N]
      memref.store %s, %dst[%i] : memref<16xindex>
    }
    affine.for %j = 0 to 4 {
      %q = affine.apply affine_map<(d0, d1) -> ((d0 + d1 * 16) floordiv 16)>(%i, %j)
      memref.store %q, %dst[%i] : memref<16xindex>
    }
  }
  return
}

// CHECK-LABEL: func.func @identity_and_prune
// CHECK-SAME: (%[[N:.*]]: index, %[[DST:.*]]: memref<16xindex>)
// CHECK-NOT:     affine.apply
// CHECK:         affine.for %[[I:.+]] = 0 to 16
// CHECK:           memref.store %[[I]], %[[DST]][%[[I]]]
// CHECK:           affine.if
// CHECK:             memref.store %[[N]], %[[DST]][%[[I]]]
// CHECK:           affine.for %[[J:.+]] = 0 to 4
// CHECK:             memref.store %[[J]], %[[DST]][%[[I]]]

// -----

// Negative: a valid-symbol affine.apply used in a symbol position of a
// downstream semi-affine map must NOT be rewritten into a loop IV (dim-only).
func.func @symbol_role_preserved(%N: index, %buf: memref<100xindex>) {
  affine.for %i = 0 to 10 {
    affine.if affine_set<(d0)[s0] : (s0 - d0 * 16 >= 0, d0 * 16 + 15 - s0 >= 0)>(%i)[%N] {
      %x = affine.apply affine_map<()[s0] -> (s0 floordiv 16)>()[%N]
      %y = affine.apply affine_map<(d0)[s0] -> (d0 * s0)>(%i)[%x]
      memref.store %y, %buf[%i] : memref<100xindex>
    }
  }
  return
}

// CHECK-LABEL: func.func @symbol_role_preserved
// CHECK-SAME: (%[[N:.*]]: index, %[[BUF:.*]]: memref<100xindex>)
// CHECK:         %[[X:.+]] = affine.apply {{.*}}()[%[[N]]]
// CHECK:         %[[Y:.+]] = affine.apply {{.*}}(%{{.+}})[%[[X]]]
// CHECK:         memref.store %[[Y]], %[[BUF]]

// -----

// Negative: a non-dim affine.apply used in a symbol position must NOT simplify
// to a dim-only loop IV and break downstream affine verification.
func.func @nondim_role_preserved(%m: memref<10xindex>, %buf: memref<10xindex>) {
  affine.for %i = 0 to 10 {
    %v = memref.load %m[%i] : memref<10xindex>
    %x = affine.apply affine_map<(d0)[s0] -> ((d0 + s0 * 10) mod 10)>(%i)[%v]
    %y = affine.apply affine_map<(d0)[s0] -> (d0 * s0)>(%i)[%x]
    memref.store %y, %buf[%i] : memref<10xindex>
  }
  return
}

// CHECK-LABEL: func.func @nondim_role_preserved
// CHECK-SAME: (%[[M:.*]]: memref<10xindex>, %[[BUF:.*]]: memref<10xindex>)
// CHECK:         %[[X:.+]] = affine.apply {{.*}}(%{{.+}})[%{{.+}}]
// CHECK:         %[[Y:.+]] = affine.apply {{.*}}(%{{.+}})[%[[X]]]
// CHECK:         memref.store %[[Y]], %[[BUF]]
