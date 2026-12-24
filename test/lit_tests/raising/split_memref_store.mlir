// RUN: enzymexlamlir-opt --affine-cfg --split-input-file %s | FileCheck %s

// The face a level writes, clamped to the grid as Breeze's FaceFluxColumn
// does: either branch of the clamp yields a linear function of the level, so
// under each the store is affine.

#map = affine_map<(d0, d1) -> (d0 * 54 + d1)>
#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @clamped_index(%m: memref<9x22x54xf64>, %v: f64) {
    %c22 = arith.constant 22 : index
    %c54 = arith.constant 54 : index
    %c11_i64 = arith.constant 11 : i64
    %c-1_i64 = arith.constant -1 : i64
    %c9_i64 = arith.constant 9 : i64
    %c1188_i64 = arith.constant 1188 : i64
    affine.parallel (%i, %j) = (0, 0) to (22, 54) {
      %ij = affine.apply #map(%i, %j)
      affine.for %k = 0 to 11 {
        %k64 = arith.index_cast %k : index to i64
        %up = arith.subi %c11_i64, %k64 : i64
        %face = affine.if #set(%k) -> i64 {
          affine.yield %up : i64
        } else {
          affine.yield %c9_i64 : i64
        }
        %face0 = arith.addi %face, %c-1_i64 : i64
        %off64 = arith.muli %face0, %c1188_i64 : i64
        %off = arith.index_cast %off64 : i64 to index
        %lin = arith.addi %ij, %off : index
        %x = arith.remui %lin, %c54 : index
        %xq = arith.divui %lin, %c54 : index
        %y = arith.remui %xq, %c22 : index
        %z = arith.divui %xq, %c22 : index
        memref.store %v, %m[%z, %y, %x] : memref<9x22x54xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @clamped_index(
// CHECK-NOT:     memref.store
// CHECK:         affine.if #set(%[[K:[^)]+]]) {
// CHECK-NEXT:      affine.store %arg1, %arg0[-%[[K]] + 10, %{{.+}}, %{{.+}}] : memref<9x22x54xf64>
// CHECK-NEXT:    } else {
// CHECK-NEXT:      affine.store %arg1, %arg0[8, %{{.+}}, %{{.+}}] : memref<9x22x54xf64>
// CHECK-NEXT:    }

// -----

// The split takes the place of the store: here it has to stay after the store
// of zero to the element one of its branches writes.

#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @stays_in_place(%m: memref<8xf64>, %v: f64) {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.000000e+00 : f64
    affine.for %i = 0 to 8 {
      %idx = affine.if #set(%i) -> index {
        affine.yield %i : index
      } else {
        affine.yield %c0 : index
      }
      affine.store %zero, %m[%i] : memref<8xf64>
      memref.store %v, %m[%idx] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @stays_in_place(
// CHECK:         affine.store %{{.+}}, %arg0[%[[I:.+]]] : memref<8xf64>
// CHECK-NEXT:    affine.if #set(%[[I]]) {
// CHECK-NEXT:      affine.store %arg1, %arg0[%[[I]]] : memref<8xf64>
// CHECK-NEXT:    } else {
// CHECK-NEXT:      affine.store %arg1, %arg0[0] : memref<8xf64>
// CHECK-NEXT:    }

// -----

// The conditional over a symbol yields symbols, so its result is one and
// affine as it is. The conditional to split on is the other, though the
// search comes to this one first.

#set = affine_set<(d0) : (d0 - 2 >= 0)>
#set1 = affine_set<()[s0] : (s0 - 5 >= 0)>
module {
  func.func @skips_affine_conditional(%m: memref<16xf64>, %v: f64, %n: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    affine.for %i = 0 to 8 {
      %shift = affine.if #set1()[%n] -> index {
        affine.yield %c1 : index
      } else {
        affine.yield %c2 : index
      }
      %clamped = affine.if #set(%i) -> index {
        affine.yield %i : index
      } else {
        affine.yield %c0 : index
      }
      %idx = arith.addi %clamped, %shift : index
      memref.store %v, %m[%idx] : memref<16xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @skips_affine_conditional(
// CHECK:         %[[SHIFT:.+]] = affine.if #set{{[0-9]*}}()[%arg2] -> index {
// CHECK:         affine.if #set{{[0-9]*}}(%[[I:[^)]+]]) {
// CHECK-NEXT:      affine.store %arg1, %arg0[%[[I]] + symbol(%[[SHIFT]])] : memref<16xf64>
// CHECK-NEXT:    } else {
// CHECK-NEXT:      affine.store %arg1, %arg0[symbol(%[[SHIFT]])] : memref<16xf64>
// CHECK-NEXT:    }

// -----

// A division by a symbol may not be speculated, but a copy of it under a
// branch is not speculated: the division ran before the store.

#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @divided_by_symbol(%m: memref<8x8xf64>, %v: f64, %n: index) {
    %c0 = arith.constant 0 : index
    affine.for %i = 0 to 8 {
      %clamped = affine.if #set(%i) -> index {
        affine.yield %i : index
      } else {
        affine.yield %c0 : index
      }
      %q = arith.divui %clamped, %n : index
      memref.store %v, %m[%q, %clamped] : memref<8x8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @divided_by_symbol(
// CHECK-NOT:     memref.store
// CHECK:         affine.if #set(%[[I:[^)]+]]) {
// CHECK-NEXT:      affine.store %arg1, %arg0[%[[I]] floordiv symbol(%arg2), %[[I]]] : memref<8x8xf64>
// CHECK-NEXT:    } else {
// CHECK-NEXT:      affine.store %arg1, %arg0[0, 0] : memref<8x8xf64>
// CHECK-NEXT:    }

// -----

// A value a branch computes for itself cannot stand for the result at the
// store, outside the conditional.

#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @yield_inside_branch(%m: memref<8xf64>, %v: f64) {
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7 : index
    affine.for %i = 0 to 8 {
      %idx = affine.if #set(%i) -> index {
        %up = arith.subi %c7, %i : index
        affine.yield %up : index
      } else {
        affine.yield %c1 : index
      }
      memref.store %v, %m[%idx] : memref<8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @yield_inside_branch(
// CHECK:         %[[IDX:.+]] = affine.if #set(%{{.+}}) -> index {
// CHECK:         memref.store %arg1, %arg0[%[[IDX]]] : memref<8xf64>

// -----

// Under a branch that yields the result of another conditional the index is
// no more affine than it was. Splitting on one conditional after the other
// would double the stores at each.

#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @yield_not_affine(%m: memref<8xf64>, %v: f64) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    affine.for %i = 0 to 8 {
      affine.for %j = 0 to 8 {
        %inner = affine.if #set(%i) -> index {
          affine.yield %i : index
        } else {
          affine.yield %c0 : index
        }
        %outer = affine.if #set(%j) -> index {
          affine.yield %inner : index
        } else {
          affine.yield %c1 : index
        }
        memref.store %v, %m[%outer] : memref<8xf64>
      }
    }
    return
  }
}

// CHECK-LABEL: func.func @yield_not_affine(
// CHECK:         %[[INNER:.+]] = affine.if
// CHECK:         %[[OUTER:.+]] = affine.if
// CHECK-NEXT:      affine.yield %[[INNER]] : index
// CHECK:         memref.store %arg1, %arg0[%[[OUTER]]] : memref<8xf64>

// -----

// With another index that is not affine neither copy would be an affine
// store, and there would be two stores to raise in place of one. An
// affine.apply is not an index unless what it is applied to is one.

#map = affine_map<(d0) -> (d0 + 1)>
#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @other_index_not_affine(%m: memref<8x8xf64>, %v: f64, %cols: memref<8xindex>) {
    %c0 = arith.constant 0 : index
    affine.for %i = 0 to 8 {
      %row = affine.if #set(%i) -> index {
        affine.yield %i : index
      } else {
        affine.yield %c0 : index
      }
      %loaded = affine.load %cols[%i] : memref<8xindex>
      %col = affine.apply #map(%loaded)
      memref.store %v, %m[%row, %col] : memref<8x8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @other_index_not_affine(
// CHECK:         %[[ROW:.+]] = affine.if
// CHECK:         %[[COL:.+]] = affine.apply
// CHECK-NEXT:    memref.store %arg1, %arg0[%[[ROW]], %[[COL]]] : memref<8x8xf64>

// -----

// An affine.apply is affine in its operands as they are, not in what would
// stand for one. These two compose to the induction variable times the result
// plus one, which the variable in place of the result would make a product of
// the variable with itself.

#map = affine_map<(d0) -> (d0 + 1)>
#map1 = affine_map<(d0)[s0] -> (d0 * s0)>
#set = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func @affine_apply_of_result(%m: memref<64x8xf64>, %v: f64) {
    %c0 = arith.constant 0 : index
    affine.for %i = 0 to 8 {
      %idx = affine.if #set(%i) -> index {
        affine.yield %i : index
      } else {
        affine.yield %c0 : index
      }
      %next = affine.apply #map(%idx)
      %scaled = affine.apply #map1(%i)[%next]
      memref.store %v, %m[%scaled, %idx] : memref<64x8xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @affine_apply_of_result(
// CHECK:         %[[IDX:.+]] = affine.if
// CHECK:         %[[SCALED:.+]] = affine.apply #map{{[0-9]*}}(%{{.+}}, %[[IDX]])
// CHECK-NEXT:    memref.store %arg1, %arg0[%[[SCALED]], %[[IDX]]] : memref<64x8xf64>

// -----

// The conditional is over a symbol, so its index result counts as one
// whatever the branches yield, and what is computed from it as affine. With a
// yield in place of that result it would not be: here the product would be of
// the induction variable with itself.

#set = affine_set<()[s0] : (s0 - 5 >= 0)>
module {
  func.func @partly_affine_conditional(%m: memref<64xf64>, %v: f64, %n: index) {
    %c0 = arith.constant 0 : index
    %c0_i64 = arith.constant 0 : i64
    affine.for %i = 0 to 8 {
      %i64 = arith.index_cast %i : index to i64
      %scale, %wide = affine.if #set()[%n] -> (index, i64) {
        affine.yield %i, %i64 : index, i64
      } else {
        affine.yield %c0, %c0_i64 : index, i64
      }
      %narrow = arith.index_cast %wide : i64 to index
      %idx = arith.muli %narrow, %scale : index
      memref.store %v, %m[%idx] : memref<64xf64>
    }
    return
  }
}

// CHECK-LABEL: func.func @partly_affine_conditional(
// CHECK:         %[[IF:.+]]:2 = affine.if
// CHECK:         %[[NARROW:.+]] = arith.index_cast %[[IF]]#1 : i64 to index
// CHECK-NEXT:    %[[IDX:.+]] = arith.muli %[[NARROW]], %[[IF]]#0 : index
// CHECK-NEXT:    memref.store %arg1, %arg0[%[[IDX]]] : memref<64xf64>
