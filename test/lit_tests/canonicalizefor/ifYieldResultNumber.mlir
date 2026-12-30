// RUN: enzymexlamlir-opt --canonicalize-scf-for %s | FileCheck %s

// The regions yield different results of their mulsi_extended, which one
// mulsi_extended after the if cannot stand for.
func.func @different_results(%c: i1, %a: i32, %b: i32, %x: i32, %y: i32) -> i32 {
  %r = scf.if %c -> (i32) {
    %lo, %hi = arith.mulsi_extended %a, %b : i32
    scf.yield %lo : i32
  } else {
    %lo, %hi = arith.mulsi_extended %x, %y : i32
    scf.yield %hi : i32
  }
  return %r : i32
}

// CHECK-LABEL: func.func @different_results(
// CHECK-SAME:      %[[C:.*]]: i1, %[[A:.*]]: i32, %[[B:.*]]: i32, %[[X:.*]]: i32, %[[Y:.*]]: i32)
// CHECK-NEXT:    %[[IF:.*]] = scf.if %[[C]] -> (i32) {
// CHECK-NEXT:      %[[LO:.*]], %{{.*}} = arith.mulsi_extended %[[A]], %[[B]] : i32
// CHECK-NEXT:      scf.yield %[[LO]] : i32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      %{{.*}}, %[[HI:.*]] = arith.mulsi_extended %[[X]], %[[Y]] : i32
// CHECK-NEXT:      scf.yield %[[HI]] : i32
// CHECK-NEXT:    }
// CHECK-NEXT:    return %[[IF]] : i32

// The same result of both still moves after the if.
func.func @same_result(%c: i1, %a: i32, %b: i32, %x: i32, %y: i32) -> i32 {
  %r = scf.if %c -> (i32) {
    %lo, %hi = arith.mulsi_extended %a, %b : i32
    scf.yield %hi : i32
  } else {
    %lo, %hi = arith.mulsi_extended %x, %y : i32
    scf.yield %hi : i32
  }
  return %r : i32
}

// CHECK-LABEL: func.func @same_result(
// CHECK-SAME:      %[[C:.*]]: i1, %[[A:.*]]: i32, %[[B:.*]]: i32, %[[X:.*]]: i32, %[[Y:.*]]: i32)
// CHECK-NEXT:    %[[IF:.*]]:2 = scf.if %[[C]] -> (i32, i32) {
// CHECK-NEXT:      scf.yield %[[A]], %[[B]] : i32, i32
// CHECK-NEXT:    } else {
// CHECK-NEXT:      scf.yield %[[X]], %[[Y]] : i32, i32
// CHECK-NEXT:    }
// CHECK-NEXT:    %{{.*}}, %[[HI:.*]] = arith.mulsi_extended %[[IF]]#0, %[[IF]]#1 : i32
// CHECK-NEXT:    return %[[HI]] : i32
