// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=group outfn= retTys=enzyme_dup argTys=enzyme_dup mode=ForwardMode" --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=group outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=REVERSE

func.func @group(%x: tensor<8xf64>) -> tensor<8xf64> {
  sdy.sharding_group %x group_id=0 : tensor<8xf64>
  %y = stablehlo.add %x, %x : tensor<8xf64>
  return %y : tensor<8xf64>
}

// FORWARD-LABEL: func.func @group(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>) -> (tensor<8xf64>, tensor<8xf64>)
// FORWARD-DAG:     sdy.sharding_group %arg0 group_id=0 : tensor<8xf64>
// FORWARD-DAG:     %[[DY:.+]] = stablehlo.add %arg1, %arg1 : tensor<8xf64>
// FORWARD-DAG:     %[[Y:.+]] = stablehlo.add %arg0, %arg0 : tensor<8xf64>
// FORWARD-NEXT:    return %[[Y]], %[[DY]] : tensor<8xf64>, tensor<8xf64>

// REVERSE-LABEL: func.func @group(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>) -> tensor<8xf64>
// REVERSE:         %[[DX:.+]] = stablehlo.add %arg1, %arg1 : tensor<8xf64>
// REVERSE-NEXT:    return %[[DX]] : tensor<8xf64>
