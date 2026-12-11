// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse --sdy-propagation-pipeline --xla-sdy-stablehlo-export-pipeline | FileCheck %s --check-prefix=EXPORT
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse --xla-sdy-round-trip-export-pipeline | FileCheck %s --check-prefix=ROUNDTRIP

sdy.mesh @mesh = <["d"=4]>

func.func @main(%arg0: tensor<8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"d"}]>}) -> tensor<f64> {
  %0 = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<8xf64>
  %1 = stablehlo.multiply %0, %0 : tensor<8xf64>
  %cst = stablehlo.constant dense<0.0> : tensor<f64>
  %2 = stablehlo.reduce(%1 init: %cst) applies stablehlo.add across dimensions = [0] : (tensor<8xf64>, tensor<f64>) -> tensor<f64>
  return %2 : tensor<f64>
}

// EXPORT-LABEL: func.func @main(%arg0: tensor<8xf64> {mhlo.sharding = "{devices=[4]<=[4]}"}, %arg1: tensor<f64>) -> (tensor<8xf64> {mhlo.sharding = "{replicated}"})
// EXPORT-NEXT:    %[[COPY:.+]] = mhlo.copy %arg0 {mhlo.sharding = "{replicated}"} : tensor<8xf64>
// EXPORT-NEXT:    %[[BCAST:.+]] = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f64>) -> tensor<8xf64>
// EXPORT-NEXT:    %[[MUL:.+]] = stablehlo.multiply %[[BCAST]], %[[COPY]] : tensor<8xf64>
// EXPORT-NEXT:    %[[ADD:.+]] = stablehlo.add %[[MUL]], %[[MUL]] {mhlo.sharding = "{replicated}"} : tensor<8xf64>
// EXPORT-NEXT:    return %[[ADD]] : tensor<8xf64>

// ROUNDTRIP-LABEL: func.func @main(%arg0: tensor<8xf64> {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@mesh, [{\22d\22}]>"}, mhlo.sharding = "{devices=[4]<=[4]}"}, %arg1: tensor<f64>) -> tensor<8xf64>
// ROUNDTRIP-NEXT:    %[[SC0:.+]] = stablehlo.custom_call @Sharding(%arg0) {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding_per_value<[<@mesh, [{}]>]>"}, mhlo.sharding = "{replicated}"} : (tensor<8xf64>) -> tensor<8xf64>
// ROUNDTRIP-NEXT:    %[[BCAST:.+]] = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f64>) -> tensor<8xf64>
// ROUNDTRIP-NEXT:    %[[MUL:.+]] = stablehlo.multiply %[[BCAST]], %[[SC0]] : tensor<8xf64>
// ROUNDTRIP-NEXT:    %[[ADD:.+]] = stablehlo.add %[[MUL]], %[[MUL]] : tensor<8xf64>
// ROUNDTRIP-NEXT:    %[[SC1:.+]] = stablehlo.custom_call @Sharding(%[[ADD]]) {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding_per_value<[<@mesh, [{}]>]>"}, mhlo.sharding = "{replicated}"} : (tensor<8xf64>) -> tensor<8xf64>
// ROUNDTRIP-NEXT:    return %[[SC1]] : tensor<8xf64>
