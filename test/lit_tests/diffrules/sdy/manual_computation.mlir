// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=permute outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=REVERSE
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=shared outfn= retTys=enzyme_active,enzyme_active,enzyme_const argTys=enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=SHARED
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=inactive outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=INACTIVE
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=inactive outfn= retTys=enzyme_dup argTys=enzyme_dup,enzyme_const mode=ForwardMode" --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=INACTIVE-FORWARD
// RUN: not enzymexlamlir-opt %s --enzyme-wrap="infn=unsplit outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" 2>&1 | FileCheck %s --check-prefix=UNSPLIT
// RUN: not enzymexlamlir-opt %s --enzyme 2>&1 | FileCheck %s --check-prefix=WIDTH

sdy.mesh @mesh = <["x"=2, "y"=2]>

// Device 3 sends nothing, and device 0 receives nothing.
func.func @permute(%a: tensor<2x2x5xf64>) -> tensor<2x2x5xf64> {
  %0 = sdy.manual_computation(%a) in_shardings=[<@mesh, [{"y"}, {"x"}, {}]>] out_shardings=[<@mesh, [{"x"}, {"y"}, {}]>] manual_axes={"x", "y"} (%arg: tensor<1x1x5xf64>) {
    %1 = "stablehlo.collective_permute"(%arg) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, source_target_pairs = dense<[[0, 1], [1, 3], [2, 2]]> : tensor<3x2xi64>}> : (tensor<1x1x5xf64>) -> tensor<1x1x5xf64>
    sdy.return %1 : tensor<1x1x5xf64>
  } : (tensor<2x2x5xf64>) -> tensor<2x2x5xf64>
  return %0 : tensor<2x2x5xf64>
}

// REVERSE-LABEL: func.func @permute(%arg0: tensor<2x2x5xf64>, %arg1: tensor<2x2x5xf64>) -> tensor<2x2x5xf64>
// REVERSE:         %[[DA:.+]] = sdy.manual_computation(%arg1) in_shardings=[<@mesh, [{"x"}, {"y"}, {}]>] out_shardings=[<@mesh, [{"y"}, {"x"}, {}]>] manual_axes={"x", "y"} (%[[ARG:.+]]: tensor<1x1x5xf64>) {
// REVERSE-NEXT:      %[[P:.+]] = "stablehlo.collective_permute"(%[[ARG]])
// REVERSE-SAME{LITERAL}: dense<[[1, 0], [3, 1], [2, 2]]>
// REVERSE-NEXT:      sdy.return %[[P]]
// REVERSE-NEXT:    } : (tensor<2x2x5xf64>) -> tensor<2x2x5xf64>
// REVERSE-NEXT:    return %[[DA]]

// Two results use the argument %a, and the third is constant.
func.func @shared(%a: tensor<4xf64>, %b: tensor<4xf64>) -> (tensor<4xf64>, tensor<4xf64>, tensor<4xf64>) {
  %0:3 = sdy.manual_computation(%a, %b) in_shardings=[<@mesh, [{"x", "y"}]>, <@mesh, [{"x", "y"}]>] out_shardings=[<@mesh, [{"x", "y"}]>, <@mesh, [{"x", "y"}]>, <@mesh, [{"x", "y"}]>] manual_axes={"x", "y"} (%arg0: tensor<1xf64>, %arg1: tensor<1xf64>) {
    %1 = "stablehlo.collective_permute"(%arg0) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, source_target_pairs = dense<[[0, 1]]> : tensor<1x2xi64>}> : (tensor<1xf64>) -> tensor<1xf64>
    %2 = "stablehlo.collective_permute"(%arg0) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, source_target_pairs = dense<[[0, 2]]> : tensor<1x2xi64>}> : (tensor<1xf64>) -> tensor<1xf64>
    %3 = "stablehlo.collective_permute"(%arg1) <{channel_handle = #stablehlo.channel_handle<handle = 3, type = 1>, source_target_pairs = dense<[[0, 3]]> : tensor<1x2xi64>}> : (tensor<1xf64>) -> tensor<1xf64>
    sdy.return %1, %2, %3 : tensor<1xf64>, tensor<1xf64>, tensor<1xf64>
  } : (tensor<4xf64>, tensor<4xf64>) -> (tensor<4xf64>, tensor<4xf64>, tensor<4xf64>)
  return %0#0, %0#1, %0#2 : tensor<4xf64>, tensor<4xf64>, tensor<4xf64>
}

// SHARED-LABEL: func.func @shared
// SHARED:         %[[DA:.+]]:2 = sdy.manual_computation(%arg2, %arg3)
// SHARED-NEXT:      "stablehlo.collective_permute"
// SHARED-SAME{LITERAL}: dense<[[1, 0]]>
// SHARED-NEXT:      "stablehlo.collective_permute"
// SHARED-SAME{LITERAL}: dense<[[2, 0]]>
// SHARED-NEXT:      sdy.return
// SHARED:         %[[SUM:.+]] = stablehlo.add %[[DA]]#0, %[[DA]]#1
// SHARED:         return {{.*}}%[[SUM]]

// The body is not a permutation, but nothing active passes through it.
func.func @inactive(%a: tensor<2xf64>, %b: tensor<2xf64>) -> tensor<2xf64> {
  %0 = sdy.manual_computation(%b) in_shardings=[<@mesh, [{"x"}]>] out_shardings=[<@mesh, [{"x"}]>] manual_axes={"x"} (%arg: tensor<1xf64>) {
    %1 = "stablehlo.collective_permute"(%arg) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, source_target_pairs = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>}> : (tensor<1xf64>) -> tensor<1xf64>
    %2 = stablehlo.exponential %1 : tensor<1xf64>
    sdy.return %2 : tensor<1xf64>
  } : (tensor<2xf64>) -> tensor<2xf64>
  %1 = stablehlo.multiply %a, %0 : tensor<2xf64>
  return %1 : tensor<2xf64>
}

// INACTIVE-LABEL: func.func @inactive
// INACTIVE:         %[[B:.+]] = sdy.manual_computation(%arg1)
// INACTIVE:         %[[DA:.+]] = stablehlo.multiply %arg2, %[[B]]
// INACTIVE-NEXT:    return %[[DA]]

// INACTIVE-FORWARD-LABEL: func.func @inactive
// INACTIVE-FORWARD:         %[[B:.+]] = sdy.manual_computation(%arg2)
// INACTIVE-FORWARD-NOT:     sdy.manual_computation
// INACTIVE-FORWARD-DAG:     %[[DR:.+]] = stablehlo.multiply %arg1, %[[B]]
// INACTIVE-FORWARD-DAG:     %[[R:.+]] = stablehlo.multiply %arg0, %[[B]]
// INACTIVE-FORWARD-NEXT:    return %[[R]], %[[DR]]

// The shards of %a are copies along "y".
func.func @unsplit(%a: tensor<2x5xf64>) -> tensor<2x5xf64> {
  %0 = sdy.manual_computation(%a) in_shardings=[<@mesh, [{"x"}, {}]>] out_shardings=[<@mesh, [{"x"}, {}]>] manual_axes={"x", "y"} (%arg: tensor<1x5xf64>) {
    %1 = "stablehlo.collective_permute"(%arg) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, source_target_pairs = dense<[[0, 1], [1, 3], [2, 2]]> : tensor<3x2xi64>}> : (tensor<1x5xf64>) -> tensor<1x5xf64>
    sdy.return %1 : tensor<1x5xf64>
  } : (tensor<2x5xf64>) -> tensor<2x5xf64>
  return %0 : tensor<2x5xf64>
}

// UNSPLIT: reverse mode supports only manual computations that are collective permutes of shards

func.func @width(%a: tensor<2x2x5xf64>, %da: tensor<2x2x2x5xf64>) -> tensor<2x2x2x5xf64> {
  %0 = enzyme.autodiff @permute(%a, %da) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_activenoneed>],
    width=2
  }> : (tensor<2x2x5xf64>, tensor<2x2x2x5xf64>) -> tensor<2x2x2x5xf64>
  return %0 : tensor<2x2x2x5xf64>
}

// WIDTH: reverse mode of manual computations supports only width 1
