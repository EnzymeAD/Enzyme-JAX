// RUN: enzymexlamlir-opt %s --raise-affine-to-stablehlo | FileCheck %s
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(raise-affine-to-stablehlo,canonicalize,arith-raise{stablehlo=true})" | stablehlo-translate - --interpret

module {
  // The induction variable of a loop with a lower bound and a step takes the
  // values lb, lb + step, and so on: 3, 7 and 11 here.
  func.func @stepped_parallel(%y: memref<12xi64, 1>) {
    affine.parallel (%i) = (3) to (12) step (4) {
      %v = arith.index_cast %i : index to i64
      affine.store %v, %y[%i] : memref<12xi64, 1>
    }
    return
  }

  // The same for a sequential loop raised in lockstep: 1, 3, 5 and 7. The
  // enclosing loop starts at 0 with a unit step and is raised as before.
  func.func @stepped_for(%y: memref<2x8xi64, 1>) {
    affine.parallel (%i) = (0) to (2) {
      affine.for %k = 1 to 8 step 2 {
        %v = arith.index_cast %k : index to i64
        affine.store %v, %y[%i, %k] : memref<2x8xi64, 1>
      }
    }
    return
  }

  func.func @main() {
    %y1 = stablehlo.constant dense<0> : tensor<12xi64>
    %r1 = enzymexla.jit_call @stepped_parallel(%y1) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<12xi64>) -> tensor<12xi64>
    check.expect_eq_const %r1, dense<[0, 0, 0, 3, 0, 0, 0, 7, 0, 0, 0, 11]> : tensor<12xi64>
    %y2 = stablehlo.constant dense<0> : tensor<2x8xi64>
    %r2 = enzymexla.jit_call @stepped_for(%y2) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<2x8xi64>) -> tensor<2x8xi64>
    check.expect_eq_const %r2, dense<[[0, 1, 0, 3, 0, 5, 0, 7], [0, 1, 0, 3, 0, 5, 0, 7]]> : tensor<2x8xi64>
    return
  }
}

// CHECK-LABEL: func.func private @stepped_for_raised(
// CHECK:         %[[OUTER:.+]] = stablehlo.iota dim = 0 : tensor<2xi64>
// CHECK-NEXT:    %[[ZERO:.+]] = stablehlo.constant dense<0> : tensor<2xi64>
// CHECK-NEXT:    %[[SHIFTED:.+]] = stablehlo.add %[[OUTER]], %[[ZERO]] : tensor<2xi64>
// CHECK-NEXT:    %[[ONE:.+]] = stablehlo.constant dense<1> : tensor<2xi64>
// CHECK-NEXT:    stablehlo.multiply %[[SHIFTED]], %[[ONE]] : tensor<2xi64>
// CHECK-NEXT:    %[[INNER:.+]] = stablehlo.iota dim = 0 : tensor<4xi64>
// CHECK-NEXT:    %[[STEP:.+]] = stablehlo.constant dense<2> : tensor<4xi64>
// CHECK-NEXT:    %[[SCALED:.+]] = stablehlo.multiply %[[INNER]], %[[STEP]] : tensor<4xi64>
// CHECK-NEXT:    %[[LB:.+]] = stablehlo.constant dense<1> : tensor<4xi64>
// CHECK-NEXT:    stablehlo.add %[[SCALED]], %[[LB]] : tensor<4xi64>

// CHECK-LABEL: func.func private @stepped_parallel_raised(
// CHECK:         %[[IOTA:.+]] = stablehlo.iota dim = 0 : tensor<3xi64>
// CHECK-NEXT:    %[[STEP:.+]] = stablehlo.constant dense<4> : tensor<3xi64>
// CHECK-NEXT:    %[[SCALED:.+]] = stablehlo.multiply %[[IOTA]], %[[STEP]] : tensor<3xi64>
// CHECK-NEXT:    %[[LB:.+]] = stablehlo.constant dense<3> : tensor<3xi64>
// CHECK-NEXT:    stablehlo.add %[[SCALED]], %[[LB]] : tensor<3xi64>
