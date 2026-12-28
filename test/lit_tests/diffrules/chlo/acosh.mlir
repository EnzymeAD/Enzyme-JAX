// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_dup argTys=enzyme_dup mode=ForwardMode" | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=main outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops | FileCheck %s --check-prefix=REVERSE

func.func @main(%x : tensor<2xf32>) -> tensor<2xf32> {
  %y = chlo.acosh %x : tensor<2xf32> -> tensor<2xf32>
  func.return %y : tensor<2xf32>
}

// FORWARD:  func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
// FORWARD-NEXT:    %0 = chlo.constant dense<1.000000e+00> : tensor<2xf32>
// FORWARD-NEXT:    %1 = stablehlo.subtract %arg0, %0 : tensor<2xf32>
// FORWARD-NEXT:    %2 = stablehlo.sqrt %1 : tensor<2xf32>
// FORWARD-NEXT:    %3 = chlo.constant dense<1.000000e+00> : tensor<2xf32>
// FORWARD-NEXT:    %4 = stablehlo.add %arg0, %3 : tensor<2xf32>
// FORWARD-NEXT:    %5 = stablehlo.sqrt %4 : tensor<2xf32>
// FORWARD-NEXT:    %6 = stablehlo.multiply %2, %5 : tensor<2xf32>
// FORWARD-NEXT:    %7 = stablehlo.divide %arg1, %6 : tensor<2xf32>
// FORWARD-NEXT:    %8 = chlo.acosh %arg0 : tensor<2xf32> -> tensor<2xf32>
// FORWARD-NEXT:    return %8, %7 : tensor<2xf32>, tensor<2xf32>
// FORWARD-NEXT:  }

// REVERSE:  func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> tensor<2xf32> {
// REVERSE-NEXT:    %0 = chlo.constant dense<1.000000e+00> : tensor<2xf32>
// REVERSE-NEXT:    %1 = stablehlo.subtract %arg0, %0 : tensor<2xf32>
// REVERSE-NEXT:    %2 = stablehlo.sqrt %1 : tensor<2xf32>
// REVERSE-NEXT:    %3 = stablehlo.add %arg0, %0 : tensor<2xf32>
// REVERSE-NEXT:    %4 = stablehlo.sqrt %3 : tensor<2xf32>
// REVERSE-NEXT:    %5 = stablehlo.multiply %2, %4 : tensor<2xf32>
// REVERSE-NEXT:    %6 = stablehlo.divide %arg1, %5 : tensor<2xf32>
// REVERSE-NEXT:    return %6 : tensor<2xf32>
// REVERSE-NEXT:  }
