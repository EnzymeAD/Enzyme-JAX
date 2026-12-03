// RUN: enzymexlamlir-opt %s --enzyme-refine-arguments="refined-types=tensor<8xi8>,tensor<1xf64>,tensor<2xui8>,tensor<2x8xi8>,tensor<ui8>,tensor<4xf32>" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-refine-arguments="refined-types=tensor<8xi8>,tensor<1xf64>,tensor<2xui8>,tensor<2x8xi8>,tensor<ui8>,tensor<4xf32>" --stablehlo-refine-shapes | FileCheck %s --check-prefix=REFINED
// Non-divisible trailing dimension (4 bytes vs f64):
// RUN: not enzymexlamlir-opt %s --enzyme-refine-arguments="refined-types=tensor<4xi8>,tensor<1xf64>,tensor<2xui8>,tensor<2x8xi8>,tensor<ui8>,tensor<4xf32>" 2>&1 | FileCheck %s --check-prefix=ERR
// Dynamic leading dimension:
// RUN: not enzymexlamlir-opt %s --enzyme-refine-arguments="refined-types=tensor<8xi8>,tensor<1xf64>,tensor<2xui8>,tensor<?x8xi8>,tensor<ui8>,tensor<4xf32>" 2>&1 | FileCheck %s --check-prefix=ERR
// Sub-byte element type (i4):
// RUN: not enzymexlamlir-opt %s --enzyme-refine-arguments="refined-types=tensor<8xi8>,tensor<16xi4>,tensor<2xui8>,tensor<2x8xi8>,tensor<ui8>,tensor<4xf32>" 2>&1 | FileCheck %s --check-prefix=ERR
// Zero-bitwidth element type (i0):
// RUN: not enzymexlamlir-opt %s --enzyme-refine-arguments="refined-types=tensor<8xi8>,tensor<8xi0>,tensor<2xui8>,tensor<2x8xi8>,tensor<ui8>,tensor<4xf32>" 2>&1 | FileCheck %s --check-prefix=ERR
// Rank-0 scalar with differing element bitwidths:
// RUN: not enzymexlamlir-opt %s --enzyme-refine-arguments="refined-types=tensor<8xi8>,tensor<f64>,tensor<2xui8>,tensor<2x8xi8>,tensor<ui8>,tensor<4xf32>" 2>&1 | FileCheck %s --check-prefix=ERR

// ERR: must have static shape and divisible whole-byte element widths

module {
  func.func @main(%arg0: tensor<?xf64>, %arg1: tensor<?xi8>, %arg2: tensor<?xi8>, %arg3: tensor<?x?xf64>, %arg4: tensor<i8>, %arg5: tensor<4xf32>) -> (tensor<?xf64>, tensor<?xi8>, tensor<?xi8>, tensor<?x?xf64>, tensor<i8>, tensor<4xi32>) {
    %unrefined_ret = stablehlo.constant dense<7> : tensor<4xi32>
    return %arg0, %arg1, %arg2, %arg3, %arg4, %unrefined_ret : tensor<?xf64>, tensor<?xi8>, tensor<?xi8>, tensor<?x?xf64>, tensor<i8>, tensor<4xi32>
  }
}

// CHECK-LABEL: func.func @main(
// CHECK-SAME:    %[[ARG0:.+]]: tensor<8xi8>, %[[ARG1:.+]]: tensor<1xf64>, %[[ARG2:.+]]: tensor<2xui8>, %[[ARG3:.+]]: tensor<2x8xi8>, %[[ARG4:.+]]: tensor<ui8>, %[[ARG5:.+]]: tensor<4xf32>) -> (tensor<8xi8>, tensor<1xf64>, tensor<2xui8>, tensor<2x8xi8>, tensor<ui8>, tensor<4xi32>) {
// CHECK:         %[[R0:.+]] = stablehlo.reshape %[[ARG0]] : (tensor<8xi8>) -> tensor<1x8xi8>
// CHECK:         %[[BC0:.+]] = stablehlo.bitcast_convert %[[R0]] : (tensor<1x8xi8>) -> tensor<1xf64>
// CHECK:         %[[W0:.+]] = stablehlo.custom_call @stablehlo.shape_refinement_operand_wrapper(%[[BC0]], %{{.+}}) {indices_of_shape_operands = dense<1> : tensor<1xi64>} : (tensor<1xf64>, tensor<1xi64>) -> tensor<?xf64>
// CHECK:         %[[BC1:.+]] = stablehlo.bitcast_convert %[[ARG1]] : (tensor<1xf64>) -> tensor<1x8xi8>
// CHECK:         %[[R1:.+]] = stablehlo.reshape %[[BC1]] : (tensor<1x8xi8>) -> tensor<8xi8>
// CHECK:         %[[W1:.+]] = stablehlo.custom_call @stablehlo.shape_refinement_operand_wrapper(%[[R1]], %{{.+}}) {indices_of_shape_operands = dense<1> : tensor<1xi64>} : (tensor<8xi8>, tensor<1xi64>) -> tensor<?xi8>
// CHECK:         %[[BC2:.+]] = stablehlo.bitcast_convert %[[ARG2]] : (tensor<2xui8>) -> tensor<2xi8>
// CHECK:         %[[W2:.+]] = stablehlo.custom_call @stablehlo.shape_refinement_operand_wrapper(%[[BC2]], %{{.+}}) {indices_of_shape_operands = dense<1> : tensor<1xi64>} : (tensor<2xi8>, tensor<1xi64>) -> tensor<?xi8>
// CHECK:         %[[R3:.+]] = stablehlo.reshape %[[ARG3]] : (tensor<2x8xi8>) -> tensor<2x1x8xi8>
// CHECK:         %[[BC3:.+]] = stablehlo.bitcast_convert %[[R3]] : (tensor<2x1x8xi8>) -> tensor<2x1xf64>
// CHECK:         %[[W3:.+]] = stablehlo.custom_call @stablehlo.shape_refinement_operand_wrapper(%[[BC3]], %{{.+}}) {indices_of_shape_operands = dense<1> : tensor<1xi64>} : (tensor<2x1xf64>, tensor<2xi64>) -> tensor<?x?xf64>
// CHECK:         %[[BC4:.+]] = stablehlo.bitcast_convert %[[ARG4]] : (tensor<ui8>) -> tensor<i8>
// CHECK:         %[[C7:.+]] = stablehlo.constant dense<7> : tensor<4xi32>
// CHECK:         return %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[C7]] : tensor<8xi8>, tensor<1xf64>, tensor<2xui8>, tensor<2x8xi8>, tensor<ui8>, tensor<4xi32>

// REFINED-LABEL: func.func @main(
// REFINED-SAME:    %[[ARG0:.+]]: tensor<8xi8>, %[[ARG1:.+]]: tensor<1xf64>, %[[ARG2:.+]]: tensor<2xui8>, %[[ARG3:.+]]: tensor<2x8xi8>, %[[ARG4:.+]]: tensor<ui8>, %[[ARG5:.+]]: tensor<4xf32>) -> (tensor<8xi8>, tensor<1xf64>, tensor<2xui8>, tensor<2x8xi8>, tensor<ui8>, tensor<4xi32>) {
// REFINED-NOT:   stablehlo.shape_refinement_operand_wrapper
// REFINED:       %[[C7:.+]] = stablehlo.constant dense<7> : tensor<4xi32>
// REFINED:       return %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %[[C7]] : tensor<8xi8>, tensor<1xf64>, tensor<2xui8>, tensor<2x8xi8>, tensor<ui8>, tensor<4xi32>
