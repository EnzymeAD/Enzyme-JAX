// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=barrier_fwd outfn= retTys=enzyme_dup argTys=enzyme_dup mode=ForwardMode" --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=FWD-FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=barrier_fwd outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=REV-FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=barrier_bwd outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=REV-BACKWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=barrier_none outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=REV-NONE

func.func @barrier_fwd(%x: tensor<8xf64>) -> tensor<8xf64> {
  %y = sdy.propagation_barrier %x allowed_direction=FORWARD : tensor<8xf64>
  return %y : tensor<8xf64>
}

// FWD-FORWARD-LABEL: func.func @barrier_fwd(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>) -> (tensor<8xf64>, tensor<8xf64>)
// FWD-FORWARD-DAG:     %[[DY:.+]] = sdy.propagation_barrier %arg1 allowed_direction=FORWARD : tensor<8xf64>
// FWD-FORWARD-DAG:     %[[Y:.+]] = sdy.propagation_barrier %arg0 allowed_direction=FORWARD : tensor<8xf64>
// FWD-FORWARD-NEXT:    return %[[Y]], %[[DY]] : tensor<8xf64>, tensor<8xf64>

// REV-FORWARD-LABEL: func.func @barrier_fwd(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>) -> tensor<8xf64>
// REV-FORWARD-NEXT:    %[[DX:.+]] = sdy.propagation_barrier %arg1 allowed_direction=BACKWARD : tensor<8xf64>
// REV-FORWARD-NEXT:    return %[[DX]] : tensor<8xf64>

func.func @barrier_bwd(%x: tensor<8xf64>) -> tensor<8xf64> {
  %y = sdy.propagation_barrier %x allowed_direction=BACKWARD : tensor<8xf64>
  return %y : tensor<8xf64>
}

// REV-BACKWARD-LABEL: func.func @barrier_bwd(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>) -> tensor<8xf64>
// REV-BACKWARD-NEXT:    %[[DX:.+]] = sdy.propagation_barrier %arg1 allowed_direction=FORWARD : tensor<8xf64>
// REV-BACKWARD-NEXT:    return %[[DX]] : tensor<8xf64>

func.func @barrier_none(%x: tensor<8xf64>) -> tensor<8xf64> {
  %y = sdy.propagation_barrier %x allowed_direction=NONE : tensor<8xf64>
  return %y : tensor<8xf64>
}

// REV-NONE-LABEL: func.func @barrier_none(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>) -> tensor<8xf64>
// REV-NONE-NEXT:    %[[DX:.+]] = sdy.propagation_barrier %arg1 allowed_direction=NONE : tensor<8xf64>
// REV-NONE-NEXT:    return %[[DX]] : tensor<8xf64>
