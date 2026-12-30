// RUN: enzymexlamlir-opt --canonicalize-scf-for --split-input-file %s | FileCheck %s

// The else region has the operands of the mulf in the other order.
func.func @swapped_mulf(%cond: i1, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> f32 {
  %cst = arith.constant 1.0 : f32
  %0 = scf.if %cond -> (f32) {
    %a = memref.load %p1[] : memref<f32>
    %b = memref.load %p2[] : memref<f32>
    %abs = math.absf %a : f32
    %div = arith.divf %cst, %b : f32
    %mul = arith.mulf %abs, %div : f32
    scf.yield %mul : f32
  } else {
    %a = memref.load %p3[] : memref<f32>
    %b = memref.load %p4[] : memref<f32>
    %abs = math.absf %a : f32
    %div = arith.divf %cst, %b : f32
    %mul = arith.mulf %div, %abs : f32
    scf.yield %mul : f32
  }
  return %0 : f32
}

// CHECK-LABEL: func.func @swapped_mulf(
// CHECK-SAME:      %[[COND:.*]]: i1, %[[P1:.*]]: memref<f32>, %[[P2:.*]]: memref<f32>, %[[P3:.*]]: memref<f32>, %[[P4:.*]]: memref<f32>)
// CHECK-NEXT:    %[[CST:.*]] = arith.constant 1.000000e+00 : f32
// CHECK-NEXT:    %[[IF:.*]]:2 = scf.if %[[COND]] -> (f32, f32) {
// CHECK-NEXT:      %[[A:.*]] = memref.load %[[P1]][] : memref<f32>
// CHECK-NEXT:      %[[B:.*]] = memref.load %[[P2]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[A]], %[[B]] : f32, f32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[C:.*]] = memref.load %[[P3]][] : memref<f32>
// CHECK-NEXT:      %[[D:.*]] = memref.load %[[P4]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[C]], %[[D]] : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[ABS:.*]] = math.absf %[[IF]]#0 : f32
// CHECK-NEXT:    %[[DIV:.*]] = arith.divf %[[CST]], %[[IF]]#1 : f32
// CHECK-NEXT:    %[[MUL:.*]] = arith.mulf %[[ABS]], %[[DIV]] : f32
// CHECK-NEXT:    return %[[MUL]] : f32

// -----

// The subf has moved the absf, and the negf below them, after the if in pairs,
// which the mulf has to follow.
func.func @swapped_moved_operands(%cond: i1, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> (f32, f32) {
  %0, %1 = scf.if %cond -> (f32, f32) {
    %a = memref.load %p1[] : memref<f32>
    %b = memref.load %p2[] : memref<f32>
    %na = arith.negf %a : f32
    %nb = arith.negf %b : f32
    %x = math.absf %na : f32
    %y = math.absf %nb : f32
    %sub = arith.subf %x, %y : f32
    %mul = arith.mulf %x, %y : f32
    scf.yield %sub, %mul : f32, f32
  } else {
    %a = memref.load %p3[] : memref<f32>
    %b = memref.load %p4[] : memref<f32>
    %na = arith.negf %a : f32
    %nb = arith.negf %b : f32
    %x = math.absf %na : f32
    %y = math.absf %nb : f32
    %sub = arith.subf %x, %y : f32
    %mul = arith.mulf %y, %x : f32
    scf.yield %sub, %mul : f32, f32
  }
  return %0, %1 : f32, f32
}

// CHECK-LABEL: func.func @swapped_moved_operands(
// CHECK-SAME:      %[[COND:.*]]: i1, %[[P1:.*]]: memref<f32>, %[[P2:.*]]: memref<f32>, %[[P3:.*]]: memref<f32>, %[[P4:.*]]: memref<f32>)
// CHECK-NEXT:    %[[IF:.*]]:2 = scf.if %[[COND]] -> (f32, f32) {
// CHECK-NEXT:      %[[A:.*]] = memref.load %[[P1]][] : memref<f32>
// CHECK-NEXT:      %[[B:.*]] = memref.load %[[P2]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[A]], %[[B]] : f32, f32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[C:.*]] = memref.load %[[P3]][] : memref<f32>
// CHECK-NEXT:      %[[D:.*]] = memref.load %[[P4]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[C]], %[[D]] : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[NA:.*]] = arith.negf %[[IF]]#0 : f32
// CHECK-NEXT:    %[[NB:.*]] = arith.negf %[[IF]]#1 : f32
// CHECK-NEXT:    %[[X:.*]] = math.absf %[[NA]] : f32
// CHECK-NEXT:    %[[Y:.*]] = math.absf %[[NB]] : f32
// CHECK-NEXT:    %[[SUB:.*]] = arith.subf %[[X]], %[[Y]] : f32
// CHECK-NEXT:    %[[MUL:.*]] = arith.mulf %[[X]], %[[Y]] : f32
// CHECK-NEXT:    return %[[SUB]], %[[MUL]] : f32, f32

// -----

// The subf yields the loads in pairs, which the addf reuses.
func.func @swapped_yielded_operands(%cond: i1, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> (f32, f32) {
  %0, %1 = scf.if %cond -> (f32, f32) {
    %a = memref.load %p1[] : memref<f32>
    %b = memref.load %p2[] : memref<f32>
    %sub = arith.subf %a, %b : f32
    %add = arith.addf %a, %b : f32
    scf.yield %sub, %add : f32, f32
  } else {
    %a = memref.load %p3[] : memref<f32>
    %b = memref.load %p4[] : memref<f32>
    %sub = arith.subf %a, %b : f32
    %add = arith.addf %b, %a : f32
    scf.yield %sub, %add : f32, f32
  }
  return %0, %1 : f32, f32
}

// CHECK-LABEL: func.func @swapped_yielded_operands(
// CHECK-SAME:      %[[COND:.*]]: i1, %[[P1:.*]]: memref<f32>, %[[P2:.*]]: memref<f32>, %[[P3:.*]]: memref<f32>, %[[P4:.*]]: memref<f32>)
// CHECK-NEXT:    %[[IF:.*]]:2 = scf.if %[[COND]] -> (f32, f32) {
// CHECK-NEXT:      %[[A:.*]] = memref.load %[[P1]][] : memref<f32>
// CHECK-NEXT:      %[[B:.*]] = memref.load %[[P2]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[A]], %[[B]] : f32, f32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[C:.*]] = memref.load %[[P3]][] : memref<f32>
// CHECK-NEXT:      %[[D:.*]] = memref.load %[[P4]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[C]], %[[D]] : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[SUB:.*]] = arith.subf %[[IF]]#0, %[[IF]]#1 : f32
// CHECK-NEXT:    %[[ADD:.*]] = arith.addf %[[IF]]#0, %[[IF]]#1 : f32
// CHECK-NEXT:    return %[[SUB]], %[[ADD]] : f32, f32

// -----

// Both operands of the addf are mulf, and their constant operands tell which
// mulf of the else region goes with which.
func.func @swapped_operands_of_operands(%cond: i1, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> f32 {
  %c1 = arith.constant 3.0 : f32
  %c2 = arith.constant 7.0 : f32
  %0 = scf.if %cond -> (f32) {
    %a = memref.load %p1[] : memref<f32>
    %b = memref.load %p2[] : memref<f32>
    %m1 = arith.mulf %a, %c1 : f32
    %m2 = arith.mulf %b, %c2 : f32
    %s = arith.addf %m1, %m2 : f32
    scf.yield %s : f32
  } else {
    %a = memref.load %p3[] : memref<f32>
    %b = memref.load %p4[] : memref<f32>
    %m1 = arith.mulf %b, %c2 : f32
    %m2 = arith.mulf %a, %c1 : f32
    %s = arith.addf %m1, %m2 : f32
    scf.yield %s : f32
  }
  return %0 : f32
}

// CHECK-LABEL: func.func @swapped_operands_of_operands(
// CHECK-SAME:      %[[COND:.*]]: i1, %[[P1:.*]]: memref<f32>, %[[P2:.*]]: memref<f32>, %[[P3:.*]]: memref<f32>, %[[P4:.*]]: memref<f32>)
// CHECK-DAG:     %[[C1:.*]] = arith.constant 3.000000e+00 : f32
// CHECK-DAG:     %[[C2:.*]] = arith.constant 7.000000e+00 : f32
// CHECK:         %[[IF:.*]]:2 = scf.if %[[COND]] -> (f32, f32) {
// CHECK-NEXT:      %[[A:.*]] = memref.load %[[P1]][] : memref<f32>
// CHECK-NEXT:      %[[B:.*]] = memref.load %[[P2]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[A]], %[[B]] : f32, f32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[C:.*]] = memref.load %[[P3]][] : memref<f32>
// CHECK-NEXT:      %[[D:.*]] = memref.load %[[P4]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[C]], %[[D]] : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[M1:.*]] = arith.mulf %[[IF]]#0, %[[C1]] : f32
// CHECK-NEXT:    %[[M2:.*]] = arith.mulf %[[IF]]#1, %[[C2]] : f32
// CHECK-NEXT:    %[[S:.*]] = arith.addf %[[M1]], %[[M2]] : f32
// CHECK-NEXT:    return %[[S]] : f32

// -----

// The commutative operations of stablehlo have a trait of their own.
func.func @swapped_stablehlo_add(%cond: i1, %k: tensor<4xf32>, %a: tensor<4xf32>, %b: tensor<4xf32>) -> tensor<4xf32> {
  %0 = scf.if %cond -> (tensor<4xf32>) {
    %r = stablehlo.add %k, %a : tensor<4xf32>
    scf.yield %r : tensor<4xf32>
  } else {
    %r = stablehlo.add %b, %k : tensor<4xf32>
    scf.yield %r : tensor<4xf32>
  }
  return %0 : tensor<4xf32>
}

// CHECK-LABEL: func.func @swapped_stablehlo_add(
// CHECK-SAME:      %[[COND:.*]]: i1, %[[K:.*]]: tensor<4xf32>, %[[A:.*]]: tensor<4xf32>, %[[B:.*]]: tensor<4xf32>)
// CHECK-NEXT:    %[[IF:.*]] = scf.if %[[COND]] -> (tensor<4xf32>) {
// CHECK-NEXT:      scf.yield %[[A]] : tensor<4xf32>
// CHECK-NEXT:    } else {
// CHECK-NEXT:      scf.yield %[[B]] : tensor<4xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[ADD:.*]] = stablehlo.add %[[K]], %[[IF]] : tensor<4xf32>
// CHECK-NEXT:    return %[[ADD]] : tensor<4xf32>

// -----

// subf is not commutative: its operands stay paired in order.
func.func @swapped_subf(%cond: i1, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> f32 {
  %0 = scf.if %cond -> (f32) {
    %a = memref.load %p1[] : memref<f32>
    %b = memref.load %p2[] : memref<f32>
    %abs = math.absf %a : f32
    %neg = arith.negf %b : f32
    %r = arith.subf %abs, %neg : f32
    scf.yield %r : f32
  } else {
    %a = memref.load %p3[] : memref<f32>
    %b = memref.load %p4[] : memref<f32>
    %abs = math.absf %a : f32
    %neg = arith.negf %b : f32
    %r = arith.subf %neg, %abs : f32
    scf.yield %r : f32
  }
  return %0 : f32
}

// CHECK-LABEL: func.func @swapped_subf(
// CHECK-SAME:      %[[COND:.*]]: i1,
// CHECK-NEXT:    %[[IF:.*]]:2 = scf.if %[[COND]] -> (f32, f32) {
// CHECK:           %[[ABS1:.*]] = math.absf
// CHECK-NEXT:      %[[NEG1:.*]] = arith.negf
// CHECK-NEXT:      scf.yield %[[ABS1]], %[[NEG1]] : f32, f32
// CHECK-NEXT:    } else {
// CHECK:           %[[ABS2:.*]] = math.absf
// CHECK-NEXT:      %[[NEG2:.*]] = arith.negf
// CHECK-NEXT:      scf.yield %[[NEG2]], %[[ABS2]] : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[SUB:.*]] = arith.subf %[[IF]]#0, %[[IF]]#1 : f32
// CHECK-NEXT:    return %[[SUB]] : f32

// -----

// The loads match neither way when the addf comes up, so it waits for the subf
// to yield them in pairs and then reuses those.
func.func @swapped_addf_before_subf(%cond: i1, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> (f32, f32) {
  %0, %1 = scf.if %cond -> (f32, f32) {
    %a = memref.load %p1[] : memref<f32>
    %b = memref.load %p2[] : memref<f32>
    %add = arith.addf %a, %b : f32
    %sub = arith.subf %a, %b : f32
    scf.yield %add, %sub : f32, f32
  } else {
    %a = memref.load %p3[] : memref<f32>
    %b = memref.load %p4[] : memref<f32>
    %add = arith.addf %b, %a : f32
    %sub = arith.subf %a, %b : f32
    scf.yield %add, %sub : f32, f32
  }
  return %0, %1 : f32, f32
}

// CHECK-LABEL: func.func @swapped_addf_before_subf(
// CHECK-SAME:      %[[COND:.*]]: i1, %[[P1:.*]]: memref<f32>, %[[P2:.*]]: memref<f32>, %[[P3:.*]]: memref<f32>, %[[P4:.*]]: memref<f32>)
// CHECK-NEXT:    %[[IF:.*]]:2 = scf.if %[[COND]] -> (f32, f32) {
// CHECK-NEXT:      %[[A:.*]] = memref.load %[[P1]][] : memref<f32>
// CHECK-NEXT:      %[[B:.*]] = memref.load %[[P2]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[A]], %[[B]] : f32, f32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[C:.*]] = memref.load %[[P3]][] : memref<f32>
// CHECK-NEXT:      %[[D:.*]] = memref.load %[[P4]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[C]], %[[D]] : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[ADD:.*]] = arith.addf %[[IF]]#0, %[[IF]]#1 : f32
// CHECK-NEXT:    %[[SUB:.*]] = arith.subf %[[IF]]#0, %[[IF]]#1 : f32
// CHECK-NEXT:    return %[[ADD]], %[[SUB]] : f32, f32

// -----

// A mulf with the same operand twice, in either region, has one way to pair its
// operands and does not wait: the loads are yielded in pairs before the addf is
// decided.
func.func @swapped_addf_before_repeated_operands(%cond: i1, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> (f32, f32) {
  %0, %1 = scf.if %cond -> (f32, f32) {
    %a = memref.load %p1[] : memref<f32>
    %b = memref.load %p2[] : memref<f32>
    %add = arith.addf %a, %b : f32
    %m1 = arith.mulf %a, %a : f32
    %m2 = arith.mulf %a, %b : f32
    %sub = arith.subf %m1, %m2 : f32
    scf.yield %add, %sub : f32, f32
  } else {
    %c = memref.load %p3[] : memref<f32>
    %d = memref.load %p4[] : memref<f32>
    %add = arith.addf %d, %c : f32
    %m1 = arith.mulf %c, %d : f32
    %m2 = arith.mulf %d, %d : f32
    %sub = arith.subf %m1, %m2 : f32
    scf.yield %add, %sub : f32, f32
  }
  return %0, %1 : f32, f32
}

// CHECK-LABEL: func.func @swapped_addf_before_repeated_operands(
// CHECK-SAME:      %[[COND:.*]]: i1, %[[P1:.*]]: memref<f32>, %[[P2:.*]]: memref<f32>, %[[P3:.*]]: memref<f32>, %[[P4:.*]]: memref<f32>)
// CHECK-NEXT:    %[[IF:.*]]:3 = scf.if %[[COND]] -> (f32, f32, f32) {
// CHECK-NEXT:      %[[A:.*]] = memref.load %[[P1]][] : memref<f32>
// CHECK-NEXT:      %[[B:.*]] = memref.load %[[P2]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[A]], %[[A]], %[[B]] : f32, f32, f32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[C:.*]] = memref.load %[[P3]][] : memref<f32>
// CHECK-NEXT:      %[[D:.*]] = memref.load %[[P4]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[C]], %[[D]], %[[D]] : f32, f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[ADD:.*]] = arith.addf %[[IF]]#0, %[[IF]]#2 : f32
// CHECK-NEXT:    %[[M1:.*]] = arith.mulf %[[IF]]#0, %[[IF]]#1 : f32
// CHECK-NEXT:    %[[M2:.*]] = arith.mulf %[[IF]]#1, %[[IF]]#2 : f32
// CHECK-NEXT:    %[[SUB:.*]] = arith.subf %[[M1]], %[[M2]] : f32
// CHECK-NEXT:    return %[[ADD]], %[[SUB]] : f32, f32

// -----

// The two factors of an fmuladd can be exchanged.
func.func @swapped_fmuladd(%cond: i1, %k: f32, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> f32 {
  %0 = scf.if %cond -> (f32) {
    %x = memref.load %p1[] : memref<f32>
    %c = memref.load %p2[] : memref<f32>
    %r = enzymexla.math.fmuladd %k, %x, %c : f32
    scf.yield %r : f32
  } else {
    %x = memref.load %p3[] : memref<f32>
    %c = memref.load %p4[] : memref<f32>
    %r = enzymexla.math.fmuladd %x, %k, %c : f32
    scf.yield %r : f32
  }
  return %0 : f32
}

// CHECK-LABEL: func.func @swapped_fmuladd(
// CHECK-SAME:      %[[COND:.*]]: i1, %[[K:.*]]: f32, %[[P1:.*]]: memref<f32>, %[[P2:.*]]: memref<f32>, %[[P3:.*]]: memref<f32>, %[[P4:.*]]: memref<f32>)
// CHECK-NEXT:    %[[IF:.*]]:2 = scf.if %[[COND]] -> (f32, f32) {
// CHECK-NEXT:      %[[X1:.*]] = memref.load %[[P1]][] : memref<f32>
// CHECK-NEXT:      %[[C1:.*]] = memref.load %[[P2]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[X1]], %[[C1]] : f32, f32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[X2:.*]] = memref.load %[[P3]][] : memref<f32>
// CHECK-NEXT:      %[[C2:.*]] = memref.load %[[P4]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[X2]], %[[C2]] : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[R:.*]] = enzymexla.math.fmuladd %[[K]], %[[IF]]#0, %[[IF]]#1 : f32
// CHECK-NEXT:    return %[[R]] : f32

// -----

// So can those of an fma.
func.func @swapped_fma(%cond: i1, %k: f32, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> f32 {
  %0 = scf.if %cond -> (f32) {
    %x = memref.load %p1[] : memref<f32>
    %c = memref.load %p2[] : memref<f32>
    %r = math.fma %k, %x, %c : f32
    scf.yield %r : f32
  } else {
    %x = memref.load %p3[] : memref<f32>
    %c = memref.load %p4[] : memref<f32>
    %r = math.fma %x, %k, %c : f32
    scf.yield %r : f32
  }
  return %0 : f32
}

// CHECK-LABEL: func.func @swapped_fma(
// CHECK-SAME:      %[[COND:.*]]: i1, %[[K:.*]]: f32, %[[P1:.*]]: memref<f32>, %[[P2:.*]]: memref<f32>, %[[P3:.*]]: memref<f32>, %[[P4:.*]]: memref<f32>)
// CHECK-NEXT:    %[[IF:.*]]:2 = scf.if %[[COND]] -> (f32, f32) {
// CHECK-NEXT:      %[[X1:.*]] = memref.load %[[P1]][] : memref<f32>
// CHECK-NEXT:      %[[C1:.*]] = memref.load %[[P2]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[X1]], %[[C1]] : f32, f32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[X2:.*]] = memref.load %[[P3]][] : memref<f32>
// CHECK-NEXT:      %[[C2:.*]] = memref.load %[[P4]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[X2]], %[[C2]] : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[R:.*]] = math.fma %[[K]], %[[IF]]#0, %[[IF]]#1 : f32
// CHECK-NEXT:    return %[[R]] : f32

// -----

// The addend of an fmuladd stays in place.
func.func @swapped_fmuladd_addend(%cond: i1, %k: f32, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> f32 {
  %0 = scf.if %cond -> (f32) {
    %x = memref.load %p1[] : memref<f32>
    %y = memref.load %p2[] : memref<f32>
    %r = enzymexla.math.fmuladd %k, %x, %y : f32
    scf.yield %r : f32
  } else {
    %x = memref.load %p3[] : memref<f32>
    %y = memref.load %p4[] : memref<f32>
    %r = enzymexla.math.fmuladd %x, %y, %k : f32
    scf.yield %r : f32
  }
  return %0 : f32
}

// CHECK-LABEL: func.func @swapped_fmuladd_addend(
// CHECK-SAME:      %[[COND:.*]]: i1, %[[K:.*]]: f32,
// CHECK-NEXT:    %[[IF:.*]]:3 = scf.if %[[COND]] -> (f32, f32, f32) {
// CHECK:           scf.yield %[[K]], %{{.*}}, %{{.*}} : f32, f32, f32
// CHECK-NEXT:    } else {
// CHECK:           scf.yield %{{.*}}, %{{.*}}, %[[K]] : f32, f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[R:.*]] = enzymexla.math.fmuladd %[[IF]]#0, %[[IF]]#1, %[[IF]]#2 : f32
// CHECK-NEXT:    return %[[R]] : f32
