// RUN: enzymexlamlir-opt --canonicalize-scf-for --split-input-file %s | FileCheck %s

// Swapped commutative operands (e.g. mulf(absf, divf) vs mulf(divf, absf))
// should match by operand structure and sink the entire computation out of scf.if.
func.func @swapped_mulf_weno(%cond: i1, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> f32 {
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

// CHECK-LABEL: func.func @swapped_mulf_weno
// CHECK-SAME: (%[[COND:.*]]: i1, %[[P1:.*]]: memref<f32>, %[[P2:.*]]: memref<f32>, %[[P3:.*]]: memref<f32>, %[[P4:.*]]: memref<f32>) -> f32
// CHECK:         %[[CST:.*]] = arith.constant 1.000000e+00 : f32
// CHECK:         %[[IF:.*]]:2 = scf.if %[[COND]] -> (f32, f32) {
// CHECK-NEXT:      %[[L1:.*]] = memref.load %[[P1]][] : memref<f32>
// CHECK-NEXT:      %[[L2:.*]] = memref.load %[[P2]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[L1]], %[[L2]] : f32, f32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[L3:.*]] = memref.load %[[P3]][] : memref<f32>
// CHECK-NEXT:      %[[L4:.*]] = memref.load %[[P4]][] : memref<f32>
// CHECK-NEXT:      scf.yield %[[L3]], %[[L4]] : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[ABS:.*]] = math.absf %[[IF]]#0 : f32
// CHECK-NEXT:    %[[DIV:.*]] = arith.divf %[[CST]], %[[IF]]#1 : f32
// CHECK-NEXT:    %[[MUL:.*]] = arith.mulf %[[ABS]], %[[DIV]] : f32
// CHECK-NEXT:    return %[[MUL]] : f32

// -----

// A multi-use op (absf) used in both an aligned mulf and a swapped mulf must
// be sunk once rather than duplicated inside both branches and after the if.
func.func @swapped_shared_operand_reuse(%cond: i1, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> f32 {
  %cst = arith.constant 1.0 : f32
  %0 = scf.if %cond -> (f32) {
    %a = memref.load %p1[] : memref<f32>
    %b = memref.load %p2[] : memref<f32>
    %abs = math.absf %a : f32
    %d1 = arith.divf %cst, %b : f32
    %d2 = arith.divf %cst, %a : f32
    %m1 = arith.mulf %abs, %d1 : f32
    %m2 = arith.mulf %d2, %abs : f32
    %sum = arith.addf %m1, %m2 : f32
    scf.yield %sum : f32
  } else {
    %a = memref.load %p3[] : memref<f32>
    %b = memref.load %p4[] : memref<f32>
    %abs = math.absf %a : f32
    %d1 = arith.divf %cst, %b : f32
    %d2 = arith.divf %cst, %a : f32
    %m1 = arith.mulf %d1, %abs : f32
    %m2 = arith.mulf %d2, %abs : f32
    %sum = arith.addf %m1, %m2 : f32
    scf.yield %sum : f32
  }
  return %0 : f32
}

// CHECK-LABEL: func.func @swapped_shared_operand_reuse
// CHECK:         %[[IF:.*]]:2 = scf.if %arg0 -> (f32, f32) {
// CHECK-NOT:       math.absf
// CHECK-NOT:       arith.divf
// CHECK:           scf.yield %{{.*}}, %{{.*}} : f32, f32
// CHECK-NEXT:    } else {
// CHECK-NOT:       math.absf
// CHECK-NOT:       arith.divf
// CHECK:           scf.yield %{{.*}}, %{{.*}} : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[ABS:.*]] = math.absf %[[IF]]#0 : f32
// CHECK-NEXT:    %[[D1:.*]] = arith.divf %{{.*}}, %[[IF]]#1 : f32
// CHECK-NEXT:    %[[D2:.*]] = arith.divf %{{.*}}, %[[IF]]#0 : f32
// CHECK-NEXT:    %[[M1:.*]] = arith.mulf %[[ABS]], %[[D1]] : f32
// CHECK-NEXT:    %[[M2:.*]] = arith.mulf %[[D2]], %[[ABS]] : f32
// CHECK-NEXT:    %[[SUM:.*]] = arith.addf %[[M1]], %[[M2]] : f32
// CHECK-NEXT:    return %[[SUM]] : f32

// -----

// When both pairings match the same op kind (mulf vs mulf), tie-break on child
// operand matches so shared constants stay outside the scf.if instead of being yielded.
func.func @swapped_addf_mulf_shared_constants(%cond: i1, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> f32 {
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

// CHECK-LABEL: func.func @swapped_addf_mulf_shared_constants
// CHECK-DAG:     %[[C1:.*]] = arith.constant 3.000000e+00 : f32
// CHECK-DAG:     %[[C2:.*]] = arith.constant 7.000000e+00 : f32
// CHECK:         %[[IF:.*]]:2 = scf.if %arg0 -> (f32, f32) {
// CHECK-NEXT:      %[[L1:.*]] = memref.load %arg1[] : memref<f32>
// CHECK-NEXT:      %[[L2:.*]] = memref.load %arg2[] : memref<f32>
// CHECK-NEXT:      scf.yield %[[L1]], %[[L2]] : f32, f32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[L3:.*]] = memref.load %arg3[] : memref<f32>
// CHECK-NEXT:      %[[L4:.*]] = memref.load %arg4[] : memref<f32>
// CHECK-NEXT:      scf.yield %[[L3]], %[[L4]] : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[M1:.*]] = arith.mulf %[[IF]]#0, %[[C1]] : f32
// CHECK-NEXT:    %[[M2:.*]] = arith.mulf %[[IF]]#1, %[[C2]] : f32
// CHECK-NEXT:    %[[S:.*]] = arith.addf %[[M1]], %[[M2]] : f32
// CHECK-NEXT:    return %[[S]] : f32

// -----

// enzymexla.math.fmuladd is commutative in its first two (multiplicand) operands.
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

// CHECK-LABEL: func.func @swapped_fmuladd
// CHECK-SAME: (%[[COND:.*]]: i1, %[[K:.*]]: f32,
// CHECK:         %[[IF:.*]]:2 = scf.if %[[COND]] -> (f32, f32) {
// CHECK-NEXT:      %[[L1:.*]] = memref.load %arg2[] : memref<f32>
// CHECK-NEXT:      %[[L2:.*]] = memref.load %arg3[] : memref<f32>
// CHECK-NEXT:      scf.yield %[[L1]], %[[L2]] : f32, f32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[L3:.*]] = memref.load %arg4[] : memref<f32>
// CHECK-NEXT:      %[[L4:.*]] = memref.load %arg5[] : memref<f32>
// CHECK-NEXT:      scf.yield %[[L3]], %[[L4]] : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[FMA:.*]] = enzymexla.math.fmuladd %[[K]], %[[IF]]#0, %[[IF]]#1 : f32
// CHECK-NEXT:    return %[[FMA]] : f32

// -----

// math.fma is commutative in its first two (multiplicand) operands.
func.func @swapped_math_fma(%cond: i1, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>, %acc: f32) -> f32 {
  %cst = arith.constant 1.0 : f32
  %0 = scf.if %cond -> (f32) {
    %a = memref.load %p1[] : memref<f32>
    %b = memref.load %p2[] : memref<f32>
    %abs = math.absf %a : f32
    %div = arith.divf %cst, %b : f32
    %r = math.fma %abs, %div, %acc : f32
    scf.yield %r : f32
  } else {
    %a = memref.load %p3[] : memref<f32>
    %b = memref.load %p4[] : memref<f32>
    %abs = math.absf %a : f32
    %div = arith.divf %cst, %b : f32
    %r = math.fma %div, %abs, %acc : f32
    scf.yield %r : f32
  }
  return %0 : f32
}

// CHECK-LABEL: func.func @swapped_math_fma
// CHECK:         %[[IF:.*]]:2 = scf.if %arg0 -> (f32, f32) {
// CHECK-NEXT:      %[[L1:.*]] = memref.load %arg1[] : memref<f32>
// CHECK-NEXT:      %[[L2:.*]] = memref.load %arg2[] : memref<f32>
// CHECK-NEXT:      scf.yield %[[L1]], %[[L2]] : f32, f32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[L3:.*]] = memref.load %arg3[] : memref<f32>
// CHECK-NEXT:      %[[L4:.*]] = memref.load %arg4[] : memref<f32>
// CHECK-NEXT:      scf.yield %[[L3]], %[[L4]] : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[ABS:.*]] = math.absf %[[IF]]#0 : f32
// CHECK-NEXT:    %[[DIV:.*]] = arith.divf %{{.*}}, %[[IF]]#1 : f32
// CHECK-NEXT:    %[[FMA:.*]] = math.fma %[[ABS]], %[[DIV]], %arg5 : f32
// CHECK-NEXT:    return %[[FMA]] : f32

// -----

// Complex commutative ops (complex.mul) are handled via OpTrait::IsCommutative.
func.func @swapped_complex_mul(%cond: i1, %k: complex<f32>, %p1: memref<complex<f32>>, %p2: memref<complex<f32>>) -> complex<f32> {
  %0 = scf.if %cond -> (complex<f32>) {
    %x = memref.load %p1[] : memref<complex<f32>>
    %r = complex.mul %k, %x : complex<f32>
    scf.yield %r : complex<f32>
  } else {
    %x = memref.load %p2[] : memref<complex<f32>>
    %r = complex.mul %x, %k : complex<f32>
    scf.yield %r : complex<f32>
  }
  return %0 : complex<f32>
}

// CHECK-LABEL: func.func @swapped_complex_mul
// CHECK-SAME: (%[[COND:.*]]: i1, %[[K:.*]]: complex<f32>,
// CHECK:         %[[IF:.*]] = scf.if %[[COND]] -> (complex<f32>) {
// CHECK-NEXT:      %[[L1:.*]] = memref.load %arg2[] : memref<complex<f32>>
// CHECK-NEXT:      scf.yield %[[L1]] : complex<f32>
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %[[L2:.*]] = memref.load %arg3[] : memref<complex<f32>>
// CHECK-NEXT:      scf.yield %[[L2]] : complex<f32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[MUL:.*]] = complex.mul %[[K]], %[[IF]] : complex<f32>
// CHECK-NEXT:    return %[[MUL]] : complex<f32>

// -----

// StableHLO commutative ops carry hlo::OpTrait::IsCommutative.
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

// CHECK-LABEL: func.func @swapped_stablehlo_add
// CHECK-SAME: (%[[COND:.*]]: i1, %[[K:.*]]: tensor<4xf32>, %[[A:.*]]: tensor<4xf32>, %[[B:.*]]: tensor<4xf32>) -> tensor<4xf32>
// CHECK:         %[[IF:.*]] = scf.if %[[COND]] -> (tensor<4xf32>) {
// CHECK-NEXT:      scf.yield %[[A]] : tensor<4xf32>
// CHECK-NEXT:    } else {
// CHECK-NEXT:      scf.yield %[[B]] : tensor<4xf32>
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[ADD:.*]] = stablehlo.add %[[K]], %[[IF]] : tensor<4xf32>
// CHECK-NEXT:    return %[[ADD]] : tensor<4xf32>

// -----

// Negative test: non-commutative ops (arith.subf) must NOT swap operands.
func.func @non_commutative_subf_not_swapped(%cond: i1, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> f32 {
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

// CHECK-LABEL: func.func @non_commutative_subf_not_swapped
// CHECK:         %[[IF:.*]]:2 = scf.if %arg0 -> (f32, f32) {
// CHECK:           %[[TABS:.*]] = math.absf
// CHECK:           %[[TNEG:.*]] = arith.negf
// CHECK:           scf.yield %[[TABS]], %[[TNEG]] : f32, f32
// CHECK-NEXT:    } else {
// CHECK:           %[[EABS:.*]] = math.absf
// CHECK:           %[[ENEG:.*]] = arith.negf
// CHECK:           scf.yield %[[ENEG]], %[[EABS]] : f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[SUB:.*]] = arith.subf %[[IF]]#0, %[[IF]]#1 : f32
// CHECK-NEXT:    return %[[SUB]] : f32

// -----

// Negative test: fmuladd addend (operand 2) must NOT be commuted with operand 0.
func.func @fmuladd_addend_not_commuted(%cond: i1, %k: f32, %p1: memref<f32>, %p2: memref<f32>, %p3: memref<f32>, %p4: memref<f32>) -> f32 {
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

// CHECK-LABEL: func.func @fmuladd_addend_not_commuted
// CHECK-SAME: (%[[COND:.*]]: i1, %[[K:.*]]: f32,
// CHECK:         %[[IF:.*]]:3 = scf.if %[[COND]] -> (f32, f32, f32) {
// CHECK:           scf.yield %[[K]], %{{.*}}, %{{.*}} : f32, f32, f32
// CHECK-NEXT:    } else {
// CHECK:           scf.yield %{{.*}}, %{{.*}}, %[[K]] : f32, f32, f32
// CHECK-NEXT:    }
// CHECK-NEXT:    %[[FMA:.*]] = enzymexla.math.fmuladd %[[IF]]#0, %[[IF]]#1, %[[IF]]#2 : f32
// CHECK-NEXT:    return %[[FMA]] : f32
