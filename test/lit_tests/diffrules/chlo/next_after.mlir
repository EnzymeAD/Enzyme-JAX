// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=next_after outfn= retTys=enzyme_dup argTys=enzyme_dup,enzyme_dup mode=ForwardMode" --arith-raise --canonicalize --cse --enzyme-hlo-opt | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=next_after outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_active mode=ReverseModeCombined" --arith-raise --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --cse --enzyme-hlo-opt | FileCheck %s --check-prefix=REVERSE
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=next_after outfn= retTys=enzyme_dup argTys=enzyme_const,enzyme_dup mode=ForwardMode" --arith-raise --canonicalize --cse --enzyme-hlo-opt | FileCheck %s --check-prefix=DIRECTION

// The derivative is 1 with respect to %x and 0 with respect to %y.
func.func @next_after(%x: tensor<2xf32>, %y: tensor<2xf32>) -> tensor<2xf32> {
  %n = chlo.next_after %x, %y : tensor<2xf32>, tensor<2xf32> -> tensor<2xf32>
  %r = stablehlo.multiply %n, %x : tensor<2xf32>
  return %r : tensor<2xf32>
}

// FORWARD:  func.func @next_after(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>, %arg3: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
// FORWARD-NEXT:    %[[N:.+]] = chlo.next_after %arg0, %arg2 : tensor<2xf32>, tensor<2xf32> -> tensor<2xf32>
// FORWARD-NEXT:    %[[D0:.+]] = stablehlo.multiply %arg1, %arg0 : tensor<2xf32>
// FORWARD-NEXT:    %[[D1:.+]] = stablehlo.multiply %arg1, %[[N]] : tensor<2xf32>
// FORWARD-NEXT:    %[[DR:.+]] = stablehlo.add %[[D0]], %[[D1]] : tensor<2xf32>
// FORWARD-NEXT:    %[[R:.+]] = stablehlo.multiply %[[N]], %arg0 : tensor<2xf32>
// FORWARD-NEXT:    return %[[R]], %[[DR]] : tensor<2xf32>, tensor<2xf32>

// REVERSE:  func.func @next_after(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
// REVERSE-NEXT:    %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// REVERSE-NEXT:    %[[N:.+]] = chlo.next_after %arg0, %arg1 : tensor<2xf32>, tensor<2xf32> -> tensor<2xf32>
// REVERSE-NEXT:    %[[D0:.+]] = stablehlo.multiply %arg2, %arg0 : tensor<2xf32>
// REVERSE-NEXT:    %[[D1:.+]] = stablehlo.multiply %arg2, %[[N]] : tensor<2xf32>
// REVERSE-NEXT:    %[[DX:.+]] = stablehlo.add %[[D1]], %[[D0]] : tensor<2xf32>
// REVERSE-NEXT:    return %[[DX]], %[[ZERO]] : tensor<2xf32>, tensor<2xf32>

// DIRECTION-LABEL:  func.func @next_after(
// DIRECTION-NEXT:    %[[ZERO:.+]] = stablehlo.constant {{.*}}dense<0.000000e+00> : tensor<2xf32>
// DIRECTION-NEXT:    %[[N:.+]] = chlo.next_after %arg0, %arg1 : tensor<2xf32>, tensor<2xf32> -> tensor<2xf32>
// DIRECTION-NEXT:    %[[DR:.+]] = stablehlo.multiply %[[ZERO]], %arg0
// DIRECTION-NEXT:    %[[R:.+]] = stablehlo.multiply %[[N]], %arg0 : tensor<2xf32>
// DIRECTION-NEXT:    return %[[R]], %[[DR]] : tensor<2xf32>, tensor<2xf32>
