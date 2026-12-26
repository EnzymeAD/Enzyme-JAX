// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=next_after outfn= retTys=enzyme_dup argTys=enzyme_dup,enzyme_dup mode=ForwardMode" --arith-raise --canonicalize --cse --enzyme-hlo-opt | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=next_after outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_active mode=ReverseModeCombined" --arith-raise --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --cse --enzyme-hlo-opt | FileCheck %s --check-prefix=REVERSE

func.func @next_after(%x: tensor<2xf32>, %y: tensor<2xf32>) -> tensor<2xf32> {
  %n = chlo.next_after %x, %y : tensor<2xf32>, tensor<2xf32> -> tensor<2xf32>
  %r = stablehlo.multiply %n, %x : tensor<2xf32>
  return %r : tensor<2xf32>
}

// FORWARD:  func.func @next_after(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>, %arg3: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
// FORWARD-NEXT:    %[[N:.+]] = chlo.next_after %arg0, %arg2 : tensor<2xf32>, tensor<2xf32> -> tensor<2xf32>
// FORWARD-NEXT:    %[[DR:.+]] = stablehlo.multiply %arg1, %[[N]] : tensor<2xf32>
// FORWARD-NEXT:    %[[R:.+]] = stablehlo.multiply %[[N]], %arg0 : tensor<2xf32>
// FORWARD-NEXT:    return %[[R]], %[[DR]] : tensor<2xf32>, tensor<2xf32>

// REVERSE:  func.func @next_after(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
// REVERSE-NEXT:    %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// REVERSE-NEXT:    %[[N:.+]] = chlo.next_after %arg0, %arg1 : tensor<2xf32>, tensor<2xf32> -> tensor<2xf32>
// REVERSE-NEXT:    %[[DX:.+]] = stablehlo.multiply %arg2, %[[N]] : tensor<2xf32>
// REVERSE-NEXT:    return %[[DX]], %[[ZERO]] : tensor<2xf32>, tensor<2xf32>
