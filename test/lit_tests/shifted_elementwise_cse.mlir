// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-hlo-generate-td="patterns=shifted_elementwise_cse" --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-hlo-opt="enable_shifted_elementwise_cse=true" | FileCheck %s --check-prefix=OPT
// RUN: enzymexlamlir-opt %s --split-input-file --enzyme-hlo-opt | FileCheck %s --check-prefix=DEFAULT

// The flux at the two faces of each cell, read from one array. All but one row
// of the two fluxes agree, so a single computation on 9 faces replaces two on 8.
func.func @two_faces(%u: tensor<10x4xf32>, %c: tensor<10x4xf32>) -> tensor<8x4xf32> {
  %u_hi = stablehlo.slice %u [2:10, 0:4] : (tensor<10x4xf32>) -> tensor<8x4xf32>
  %c_hi = stablehlo.slice %c [2:10, 0:4] : (tensor<10x4xf32>) -> tensor<8x4xf32>
  %u_lo = stablehlo.slice %u [1:9, 0:4] : (tensor<10x4xf32>) -> tensor<8x4xf32>
  %c_lo = stablehlo.slice %c [1:9, 0:4] : (tensor<10x4xf32>) -> tensor<8x4xf32>
  %a0 = stablehlo.multiply %u_hi, %c_hi : tensor<8x4xf32>
  %a1 = stablehlo.exponential %a0 : tensor<8x4xf32>
  %a2 = stablehlo.sine %a1 : tensor<8x4xf32>
  %a3 = stablehlo.tanh %a2 : tensor<8x4xf32>
  %a4 = stablehlo.cosine %a3 : tensor<8x4xf32>
  %a5 = stablehlo.logistic %a4 : tensor<8x4xf32>
  %a6 = stablehlo.negate %a5 : tensor<8x4xf32>
  %a7 = stablehlo.sqrt %a6 : tensor<8x4xf32>
  %b0 = stablehlo.multiply %u_lo, %c_lo : tensor<8x4xf32>
  %b1 = stablehlo.exponential %b0 : tensor<8x4xf32>
  %b2 = stablehlo.sine %b1 : tensor<8x4xf32>
  %b3 = stablehlo.tanh %b2 : tensor<8x4xf32>
  %b4 = stablehlo.cosine %b3 : tensor<8x4xf32>
  %b5 = stablehlo.logistic %b4 : tensor<8x4xf32>
  %b6 = stablehlo.negate %b5 : tensor<8x4xf32>
  %b7 = stablehlo.sqrt %b6 : tensor<8x4xf32>
  %d = stablehlo.subtract %a7, %b7 : tensor<8x4xf32>
  return %d : tensor<8x4xf32>
}

// CHECK-LABEL: func.func @two_faces(
// CHECK-SAME:    %[[U:.+]]: tensor<10x4xf32>, %[[C:.+]]: tensor<10x4xf32>)
// CHECK-DAG:     %[[US:.+]] = stablehlo.slice %[[U]] [1:10, 0:4] : (tensor<10x4xf32>) -> tensor<9x4xf32>
// CHECK-DAG:     %[[CS:.+]] = stablehlo.slice %[[C]] [1:10, 0:4] : (tensor<10x4xf32>) -> tensor<9x4xf32>
// CHECK:         stablehlo.multiply %[[US]], %[[CS]] : tensor<9x4xf32>
// CHECK:         %[[F:.+]] = stablehlo.sqrt %{{.+}} : tensor<9x4xf32>
// CHECK-NOT:     stablehlo.sqrt
// CHECK-DAG:     %[[HI:.+]] = stablehlo.slice %[[F]] [1:9, 0:4] : (tensor<9x4xf32>) -> tensor<8x4xf32>
// CHECK-DAG:     %[[LO:.+]] = stablehlo.slice %[[F]] [0:8, 0:4] : (tensor<9x4xf32>) -> tensor<8x4xf32>
// CHECK:         stablehlo.subtract %[[HI]], %[[LO]] : tensor<8x4xf32>

// OPT-LABEL:     func.func @two_faces(
// OPT:           stablehlo.sqrt %{{.+}} : tensor<9x4xf32>
// OPT-NOT:       stablehlo.sqrt
// OPT:           return

// DEFAULT-LABEL: func.func @two_faces(
// DEFAULT-COUNT-2: stablehlo.sqrt %{{.+}} : tensor<8x4xf32>

// -----

// The rows next to the boundaries come from other values. Rows 1 to 6 of %hi are
// known to equal rows 2 to 7 of %lo, so the remaining two rows of %lo are
// computed as extra rows.
func.func @boundary_rows(%in: tensor<6xf32>, %a: tensor<1xf32>, %b: tensor<2xf32>) -> tensor<8xf32> {
  %hi = stablehlo.concatenate %a, %in, %a, dim = 0 : (tensor<1xf32>, tensor<6xf32>, tensor<1xf32>) -> tensor<8xf32>
  %lo = stablehlo.concatenate %b, %in, dim = 0 : (tensor<2xf32>, tensor<6xf32>) -> tensor<8xf32>
  %a0 = stablehlo.multiply %hi, %hi : tensor<8xf32>
  %a1 = stablehlo.exponential %a0 : tensor<8xf32>
  %a2 = stablehlo.sine %a1 : tensor<8xf32>
  %a3 = stablehlo.tanh %a2 : tensor<8xf32>
  %a4 = stablehlo.cosine %a3 : tensor<8xf32>
  %a5 = stablehlo.logistic %a4 : tensor<8xf32>
  %a6 = stablehlo.negate %a5 : tensor<8xf32>
  %a7 = stablehlo.sqrt %a6 : tensor<8xf32>
  %b0 = stablehlo.multiply %lo, %lo : tensor<8xf32>
  %b1 = stablehlo.exponential %b0 : tensor<8xf32>
  %b2 = stablehlo.sine %b1 : tensor<8xf32>
  %b3 = stablehlo.tanh %b2 : tensor<8xf32>
  %b4 = stablehlo.cosine %b3 : tensor<8xf32>
  %b5 = stablehlo.logistic %b4 : tensor<8xf32>
  %b6 = stablehlo.negate %b5 : tensor<8xf32>
  %b7 = stablehlo.sqrt %b6 : tensor<8xf32>
  %d = stablehlo.subtract %a7, %b7 : tensor<8xf32>
  return %d : tensor<8xf32>
}

// CHECK-LABEL: func.func @boundary_rows(
// CHECK-SAME:    %[[IN:.+]]: tensor<6xf32>, %[[A:.+]]: tensor<1xf32>, %[[B:.+]]: tensor<2xf32>)
// CHECK:         %[[ALL:.+]] = stablehlo.concatenate %[[B]], %[[A]], %[[IN]], %[[A]], dim = 0 : (tensor<2xf32>, tensor<1xf32>, tensor<6xf32>, tensor<1xf32>) -> tensor<10xf32>
// CHECK:         stablehlo.multiply %[[ALL]], %[[ALL]] : tensor<10xf32>
// CHECK:         %[[F:.+]] = stablehlo.sqrt %{{.+}} : tensor<10xf32>
// CHECK-NOT:     stablehlo.sqrt
// CHECK-DAG:     %[[HI:.+]] = stablehlo.slice %[[F]] [2:10]
// CHECK-DAG:     %[[L0:.+]] = stablehlo.slice %[[F]] [0:2]
// CHECK-DAG:     %[[L1:.+]] = stablehlo.slice %[[F]] [3:9]
// CHECK:         %[[LO:.+]] = stablehlo.concatenate %[[L0]], %[[L1]], dim = 0
// CHECK:         stablehlo.subtract %[[HI]], %[[LO]]

// -----

// The two inputs are shifted in opposite directions, so no rows agree.
func.func @different_shifts(%u: tensor<10xf32>, %c: tensor<10xf32>) -> tensor<8xf32> {
  %u_hi = stablehlo.slice %u [2:10] : (tensor<10xf32>) -> tensor<8xf32>
  %c_hi = stablehlo.slice %c [1:9] : (tensor<10xf32>) -> tensor<8xf32>
  %u_lo = stablehlo.slice %u [1:9] : (tensor<10xf32>) -> tensor<8xf32>
  %c_lo = stablehlo.slice %c [2:10] : (tensor<10xf32>) -> tensor<8xf32>
  %a0 = stablehlo.multiply %u_hi, %c_hi : tensor<8xf32>
  %a1 = stablehlo.exponential %a0 : tensor<8xf32>
  %a2 = stablehlo.sine %a1 : tensor<8xf32>
  %a3 = stablehlo.tanh %a2 : tensor<8xf32>
  %a4 = stablehlo.cosine %a3 : tensor<8xf32>
  %a5 = stablehlo.logistic %a4 : tensor<8xf32>
  %a6 = stablehlo.negate %a5 : tensor<8xf32>
  %a7 = stablehlo.sqrt %a6 : tensor<8xf32>
  %b0 = stablehlo.multiply %u_lo, %c_lo : tensor<8xf32>
  %b1 = stablehlo.exponential %b0 : tensor<8xf32>
  %b2 = stablehlo.sine %b1 : tensor<8xf32>
  %b3 = stablehlo.tanh %b2 : tensor<8xf32>
  %b4 = stablehlo.cosine %b3 : tensor<8xf32>
  %b5 = stablehlo.logistic %b4 : tensor<8xf32>
  %b6 = stablehlo.negate %b5 : tensor<8xf32>
  %b7 = stablehlo.sqrt %b6 : tensor<8xf32>
  %d = stablehlo.subtract %a7, %b7 : tensor<8xf32>
  return %d : tensor<8xf32>
}

// CHECK-LABEL: func.func @different_shifts(
// CHECK-COUNT-2: stablehlo.sqrt %{{.+}} : tensor<8xf32>

// -----

// The second computation reads a result of the first, so they cannot be
// evaluated together.
func.func @dependent(%c: tensor<10xf32>) -> tensor<8xf32> {
  %hi = stablehlo.slice %c [2:10] : (tensor<10xf32>) -> tensor<8xf32>
  %a0 = stablehlo.multiply %hi, %hi : tensor<8xf32>
  %a1 = stablehlo.exponential %a0 : tensor<8xf32>
  %a2 = stablehlo.sine %a1 : tensor<8xf32>
  %a3 = stablehlo.tanh %a2 : tensor<8xf32>
  %a4 = stablehlo.cosine %a3 : tensor<8xf32>
  %a5 = stablehlo.logistic %a4 : tensor<8xf32>
  %a6 = stablehlo.negate %a5 : tensor<8xf32>
  %a7 = stablehlo.sqrt %a6 : tensor<8xf32>
  %first = stablehlo.slice %a7 [0:1] : (tensor<8xf32>) -> tensor<1xf32>
  %in = stablehlo.slice %c [2:9] : (tensor<10xf32>) -> tensor<7xf32>
  %lo = stablehlo.concatenate %first, %in, dim = 0 : (tensor<1xf32>, tensor<7xf32>) -> tensor<8xf32>
  %b0 = stablehlo.multiply %lo, %lo : tensor<8xf32>
  %b1 = stablehlo.exponential %b0 : tensor<8xf32>
  %b2 = stablehlo.sine %b1 : tensor<8xf32>
  %b3 = stablehlo.tanh %b2 : tensor<8xf32>
  %b4 = stablehlo.cosine %b3 : tensor<8xf32>
  %b5 = stablehlo.logistic %b4 : tensor<8xf32>
  %b6 = stablehlo.negate %b5 : tensor<8xf32>
  %b7 = stablehlo.sqrt %b6 : tensor<8xf32>
  %d = stablehlo.subtract %a7, %b7 : tensor<8xf32>
  return %d : tensor<8xf32>
}

// CHECK-LABEL: func.func @dependent(
// CHECK-COUNT-2: stablehlo.sqrt %{{.+}} : tensor<8xf32>

// -----

// The average at each face, with the shared operand first on both sides. The
// shifts agree only if the operands of one addition are swapped.
func.func @commuted_average(%u: tensor<10xf32>) -> tensor<8xf32> {
  %u0 = stablehlo.slice %u [1:9] : (tensor<10xf32>) -> tensor<8xf32>
  %up = stablehlo.slice %u [2:10] : (tensor<10xf32>) -> tensor<8xf32>
  %um = stablehlo.slice %u [0:8] : (tensor<10xf32>) -> tensor<8xf32>
  %a0 = stablehlo.add %u0, %up : tensor<8xf32>
  %a1 = stablehlo.exponential %a0 : tensor<8xf32>
  %a2 = stablehlo.sine %a1 : tensor<8xf32>
  %a3 = stablehlo.tanh %a2 : tensor<8xf32>
  %a4 = stablehlo.cosine %a3 : tensor<8xf32>
  %a5 = stablehlo.logistic %a4 : tensor<8xf32>
  %a6 = stablehlo.negate %a5 : tensor<8xf32>
  %a7 = stablehlo.sqrt %a6 : tensor<8xf32>
  %b0 = stablehlo.add %u0, %um : tensor<8xf32>
  %b1 = stablehlo.exponential %b0 : tensor<8xf32>
  %b2 = stablehlo.sine %b1 : tensor<8xf32>
  %b3 = stablehlo.tanh %b2 : tensor<8xf32>
  %b4 = stablehlo.cosine %b3 : tensor<8xf32>
  %b5 = stablehlo.logistic %b4 : tensor<8xf32>
  %b6 = stablehlo.negate %b5 : tensor<8xf32>
  %b7 = stablehlo.sqrt %b6 : tensor<8xf32>
  %d = stablehlo.subtract %a7, %b7 : tensor<8xf32>
  return %d : tensor<8xf32>
}

// CHECK-LABEL: func.func @commuted_average(
// CHECK:         stablehlo.sqrt %{{.+}} : tensor<9xf32>
// CHECK-NOT:     stablehlo.sqrt
// CHECK:         return
