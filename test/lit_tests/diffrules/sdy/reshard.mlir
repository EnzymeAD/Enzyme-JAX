// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=reshard_sharded outfn= retTys=enzyme_dup argTys=enzyme_dup mode=ForwardMode" --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=reshard_sharded outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=REVERSE-SHARDED
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=reshard_unsharded outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=REVERSE-UNSHARDED
// RUN: enzymexlamlir-opt %s --enzyme --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=WIDTH

sdy.mesh @mesh = <["d"=4]>

func.func @reshard_sharded(%x: tensor<8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"d"}]>}) -> tensor<8xf64> {
  %y = sdy.reshard %x <@mesh, [{}]> : tensor<8xf64>
  return %y : tensor<8xf64>
}

// FORWARD-LABEL: func.func @reshard_sharded(%arg0: tensor<8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"d"}]>}, %arg1: tensor<8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"d"}]>}) -> (tensor<8xf64>, tensor<8xf64>)
// FORWARD-DAG:     %[[DY:.+]] = sdy.reshard %arg1 <@mesh, [{}]> : tensor<8xf64>
// FORWARD-DAG:     %[[Y:.+]] = sdy.reshard %arg0 <@mesh, [{}]> : tensor<8xf64>
// FORWARD-NEXT:    return %[[Y]], %[[DY]] : tensor<8xf64>, tensor<8xf64>

// REVERSE-SHARDED-LABEL: func.func @reshard_sharded(%arg0: tensor<8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"d"}]>}, %arg1: tensor<8xf64>) -> tensor<8xf64>
// REVERSE-SHARDED-NEXT:    %[[DX:.+]] = sdy.reshard %arg1 <@mesh, [{"d"}]> : tensor<8xf64>
// REVERSE-SHARDED-NEXT:    return %[[DX]] : tensor<8xf64>

func.func @reshard_unsharded(%x: tensor<8xf64>) -> tensor<8xf64> {
  %y = sdy.reshard %x <@mesh, [{}]> : tensor<8xf64>
  return %y : tensor<8xf64>
}

// REVERSE-UNSHARDED-LABEL: func.func @reshard_unsharded(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>) -> tensor<8xf64>
// REVERSE-UNSHARDED-NEXT:    return %arg1 : tensor<8xf64>

func.func @test_width(%x: tensor<8xf64>, %dx: tensor<2x8xf64>) -> (tensor<2x8xf64>, tensor<2x8xf64>) {
  %fwd:2 = enzyme.fwddiff @reshard_unsharded(%x, %dx) <{
    activity=[#enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>],
    width=2
  }> : (tensor<8xf64>, tensor<2x8xf64>) -> (tensor<8xf64>, tensor<2x8xf64>)

  %rev = enzyme.autodiff @reshard_sharded(%x, %dx) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_activenoneed>],
    width=2
  }> : (tensor<8xf64>, tensor<2x8xf64>) -> tensor<2x8xf64>

  return %fwd#1, %rev : tensor<2x8xf64>, tensor<2x8xf64>
}

// WIDTH-LABEL: func.func private @fwddiffe2reshard_unsharded(%arg0: tensor<8xf64>, %arg1: tensor<2x8xf64>) -> (tensor<8xf64>, tensor<2x8xf64>)
// WIDTH-DAG:     %[[FDY:.+]] = sdy.reshard %arg1 <@mesh, [{?}, {}]> : tensor<2x8xf64>
// WIDTH-DAG:     %[[FY:.+]] = sdy.reshard %arg0 <@mesh, [{}]> : tensor<8xf64>
// WIDTH-NEXT:    return %[[FY]], %[[FDY]] : tensor<8xf64>, tensor<2x8xf64>

// WIDTH-LABEL: func.func private @diffe2reshard_sharded(%arg0: tensor<8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"d"}]>}, %arg1: tensor<2x8xf64>) -> tensor<2x8xf64>
// WIDTH-NEXT:    %[[RDX:.+]] = sdy.reshard %arg1 <@mesh, [{?}, {"d"}]> : tensor<2x8xf64>
// WIDTH-NEXT:    return %[[RDX]] : tensor<2x8xf64>
