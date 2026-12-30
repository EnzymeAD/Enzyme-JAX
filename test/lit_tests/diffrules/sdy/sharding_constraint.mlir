// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=constraint outfn= retTys=enzyme_dup argTys=enzyme_dup mode=ForwardMode" --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=FORWARD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=constraint outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=REVERSE
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=sum_abs2 outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=REPRO
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=sum_abs2_sharded outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=SHARDED
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=dangling outfn= retTys=enzyme_dup argTys=enzyme_dup mode=ForwardMode" --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=DANGLING-FWD
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=dangling outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=DANGLING-REV
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=const_input outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=CONST-REV
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=multi_use outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=MULTI-REV
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=before_while outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=WHILE-REV
// RUN: enzymexlamlir-opt %s --enzyme="postpasses=arith-raise{stablehlo=true},canonicalize,remove-unnecessary-enzyme-ops,enzyme-simplify-math,canonicalize,cse" --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --enzyme-hlo-opt --cse | FileCheck %s --check-prefix=WIDTH

sdy.mesh @mesh = <["d"=4]>
sdy.mesh @single = <[], device_ids=[0]>

func.func @constraint(%x: tensor<8xf64>) -> tensor<8xf64> {
  %y = sdy.sharding_constraint %x <@mesh, [{}]> : tensor<8xf64>
  return %y : tensor<8xf64>
}

// FORWARD-LABEL: func.func @constraint(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>) -> (tensor<8xf64>, tensor<8xf64>)
// FORWARD-DAG:     %[[DY:.+]] = sdy.sharding_constraint %arg1 <@mesh, [{}]> : tensor<8xf64>
// FORWARD-DAG:     %[[Y:.+]] = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<8xf64>
// FORWARD-NEXT:    return %[[Y]], %[[DY]] : tensor<8xf64>, tensor<8xf64>

// REVERSE-LABEL: func.func @constraint(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>) -> tensor<8xf64>
// REVERSE:         %[[DX:.+]] = sdy.sharding_constraint %arg1 <@mesh, [{}]> : tensor<8xf64>
// REVERSE-NEXT:    return %[[DX]] : tensor<8xf64>

func.func @sum_abs2(%x: tensor<8xf64>) -> tensor<f64> {
  %0 = sdy.sharding_constraint %x <@mesh, [{}]> : tensor<8xf64>
  %1 = stablehlo.multiply %0, %0 : tensor<8xf64>
  %cst = stablehlo.constant dense<0.0> : tensor<f64>
  %2 = stablehlo.reduce(%1 init: %cst) applies stablehlo.add across dimensions = [0] : (tensor<8xf64>, tensor<f64>) -> tensor<f64>
  return %2 : tensor<f64>
}

// REPRO-LABEL: func.func @sum_abs2(%arg0: tensor<8xf64>, %arg1: tensor<f64>) -> tensor<8xf64>
// REPRO-NEXT:    %[[SC:.+]] = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<8xf64>
// REPRO-NEXT:    %[[BCAST:.+]] = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f64>) -> tensor<8xf64>
// REPRO-NEXT:    %[[MUL:.+]] = stablehlo.multiply %[[BCAST]], %[[SC]] : tensor<8xf64>
// REPRO-NEXT:    %[[ADD:.+]] = stablehlo.add %[[MUL]], %[[MUL]] : tensor<8xf64>
// REPRO-NEXT:    %[[DX:.+]] = sdy.sharding_constraint %[[ADD]] <@mesh, [{}]> : tensor<8xf64>
// REPRO-NEXT:    return %[[DX]] : tensor<8xf64>

func.func @sum_abs2_sharded(%x: tensor<8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"d"}]>}) -> tensor<f64> {
  %0 = sdy.sharding_constraint %x <@mesh, [{}]> : tensor<8xf64>
  %1 = stablehlo.multiply %0, %0 : tensor<8xf64>
  %cst = stablehlo.constant dense<0.0> : tensor<f64>
  %2 = stablehlo.reduce(%1 init: %cst) applies stablehlo.add across dimensions = [0] : (tensor<8xf64>, tensor<f64>) -> tensor<f64>
  return %2 : tensor<f64>
}

// SHARDED-LABEL: func.func @sum_abs2_sharded(%arg0: tensor<8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"d"}]>}, %arg1: tensor<f64>) -> tensor<8xf64>
// SHARDED-NEXT:    %[[SC:.+]] = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<8xf64>
// SHARDED-NEXT:    %[[BCAST:.+]] = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f64>) -> tensor<8xf64>
// SHARDED-NEXT:    %[[MUL:.+]] = stablehlo.multiply %[[BCAST]], %[[SC]] : tensor<8xf64>
// SHARDED-NEXT:    %[[ADD:.+]] = stablehlo.add %[[MUL]], %[[MUL]] : tensor<8xf64>
// SHARDED-NEXT:    %[[DX:.+]] = sdy.sharding_constraint %[[ADD]] <@mesh, [{}]> : tensor<8xf64>
// SHARDED-NEXT:    return %[[DX]] : tensor<8xf64>

func.func @dangling(%x: tensor<8xf64>) -> tensor<8xf64> {
  %0 = sdy.sharding_constraint %x <@mesh, [{}]> : tensor<8xf64>
  %1 = stablehlo.add %x, %x : tensor<8xf64>
  return %1 : tensor<8xf64>
}

// DANGLING-FWD-LABEL: func.func @dangling(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>) -> (tensor<8xf64>, tensor<8xf64>)
// DANGLING-FWD-DAG:     sdy.sharding_constraint %arg1 <@mesh, [{}]> : tensor<8xf64>
// DANGLING-FWD-DAG:     sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<8xf64>
// DANGLING-FWD-DAG:     %[[DY:.+]] = stablehlo.add %arg1, %arg1 : tensor<8xf64>
// DANGLING-FWD-DAG:     %[[Y:.+]] = stablehlo.add %arg0, %arg0 : tensor<8xf64>
// DANGLING-FWD-NEXT:    return %[[Y]], %[[DY]] : tensor<8xf64>, tensor<8xf64>

// DANGLING-REV-LABEL: func.func @dangling(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>) -> tensor<8xf64>
// DANGLING-REV:         %[[DX:.+]] = stablehlo.add %arg1, %arg1 : tensor<8xf64>
// DANGLING-REV-NEXT:    return %[[DX]] : tensor<8xf64>

func.func @const_input(%x: tensor<8xf64>, %c: tensor<8xf64>) -> tensor<8xf64> {
  %0 = sdy.sharding_constraint %c <@mesh, [{}]> : tensor<8xf64>
  %1 = stablehlo.add %x, %0 : tensor<8xf64>
  return %1 : tensor<8xf64>
}

// CONST-REV-LABEL: func.func @const_input(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>, %arg2: tensor<8xf64>) -> tensor<8xf64>
// CONST-REV-NOT:     sdy.sharding_constraint %arg2
// CONST-REV:         return %arg2 : tensor<8xf64>

func.func @multi_use(%x: tensor<8xf64>) -> tensor<8xf64> {
  %0 = sdy.sharding_constraint %x <@mesh, [{}]> : tensor<8xf64>
  %1 = sdy.sharding_constraint %x <@mesh, [{"d"}]> : tensor<8xf64>
  %2 = stablehlo.multiply %0, %1 : tensor<8xf64>
  return %2 : tensor<8xf64>
}

// MULTI-REV-LABEL: func.func @multi_use(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>) -> tensor<8xf64>
// MULTI-REV-DAG:     %[[S0:.+]] = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<8xf64>
// MULTI-REV-DAG:     %[[S1:.+]] = sdy.sharding_constraint %arg0 <@mesh, [{"d"}]> : tensor<8xf64>
// MULTI-REV-DAG:     %[[D0:.+]] = stablehlo.multiply %arg1, %[[S1]] : tensor<8xf64>
// MULTI-REV-DAG:     %[[D1:.+]] = stablehlo.multiply %arg1, %[[S0]] : tensor<8xf64>
// MULTI-REV-DAG:     %[[C0:.+]] = sdy.sharding_constraint %[[D0]] <@mesh, [{}]> : tensor<8xf64>
// MULTI-REV-DAG:     %[[C1:.+]] = sdy.sharding_constraint %[[D1]] <@mesh, [{"d"}]> : tensor<8xf64>
// MULTI-REV:         %[[SUM:.+]] = stablehlo.add %[[C1]], %[[C0]] : tensor<8xf64>
// MULTI-REV-NEXT:    return %[[SUM]] : tensor<8xf64>

func.func @before_while(%x: tensor<8xf64>) -> tensor<8xf64> {
  %0 = sdy.sharding_constraint %x <@mesh, [{}]> : tensor<8xf64>
  %c0 = stablehlo.constant dense<0> : tensor<i64>
  %c1 = stablehlo.constant dense<1> : tensor<i64>
  %c4 = stablehlo.constant dense<4> : tensor<i64>
  %res:2 = stablehlo.while(%iterArg = %c0, %acc = %0) : tensor<i64>, tensor<8xf64>
    cond {
      %cond = stablehlo.compare LT, %iterArg, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %cond : tensor<i1>
    } do {
      %next_i = stablehlo.add %iterArg, %c1 : tensor<i64>
      %next_acc = stablehlo.add %acc, %0 : tensor<8xf64>
      stablehlo.return %next_i, %next_acc : tensor<i64>, tensor<8xf64>
    }
  return %res#1 : tensor<8xf64>
}

// WHILE-REV-LABEL: func.func @before_while(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>) -> tensor<8xf64>
// WHILE-REV:         %[[W:.+]]:2 = stablehlo.while
// WHILE-REV:         %[[ADD:.+]] = stablehlo.add %[[W]]#1, %arg1 : tensor<8xf64>
// WHILE-REV-NEXT:    %[[SC:.+]] = sdy.sharding_constraint %[[ADD]] <@mesh, [{}]> : tensor<8xf64>
// WHILE-REV-NEXT:    return %[[SC]] : tensor<8xf64>

func.func @constraint_single(%x: tensor<8xf64>) -> tensor<8xf64> {
  %y = sdy.sharding_constraint %x <@single, []> : tensor<8xf64>
  return %y : tensor<8xf64>
}

func.func @constraint_scalar(%x: tensor<f64>) -> tensor<f64> {
  %y = sdy.sharding_constraint %x <@mesh, []> : tensor<f64>
  return %y : tensor<f64>
}

func.func @test_width(%x: tensor<8xf64>, %dx: tensor<2x8xf64>, %s: tensor<f64>, %ds: tensor<2xf64>) -> (tensor<2x8xf64>, tensor<2x8xf64>, tensor<2x8xf64>, tensor<2xf64>) {
  %fwd:2 = enzyme.fwddiff @constraint(%x, %dx) <{
    activity=[#enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>],
    width=2
  }> : (tensor<8xf64>, tensor<2x8xf64>) -> (tensor<8xf64>, tensor<2x8xf64>)

  %rev = enzyme.autodiff @constraint(%x, %dx) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_activenoneed>],
    width=2
  }> : (tensor<8xf64>, tensor<2x8xf64>) -> tensor<2x8xf64>

  %rev_single = enzyme.autodiff @constraint_single(%x, %dx) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_activenoneed>],
    width=2
  }> : (tensor<8xf64>, tensor<2x8xf64>) -> tensor<2x8xf64>

  %rev_scalar = enzyme.autodiff @constraint_scalar(%s, %ds) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_activenoneed>],
    width=2
  }> : (tensor<f64>, tensor<2xf64>) -> tensor<2xf64>

  return %fwd#1, %rev, %rev_single, %rev_scalar : tensor<2x8xf64>, tensor<2x8xf64>, tensor<2x8xf64>, tensor<2xf64>
}

func.func @grad_sum_abs2(%x: tensor<8xf64>) -> tensor<8xf64> {
  %seed = stablehlo.constant dense<1.0> : tensor<f64>
  %g = enzyme.autodiff @sum_abs2(%x, %seed) <{
    activity=[#enzyme.activity<enzyme_active>],
    ret_activity=[#enzyme.activity<enzyme_activenoneed>]
  }> : (tensor<8xf64>, tensor<f64>) -> tensor<8xf64>
  return %g : tensor<8xf64>
}

func.func @hvp_sum_abs2(%x: tensor<8xf64>, %v: tensor<8xf64>) -> (tensor<8xf64>, tensor<8xf64>) {
  %res:2 = enzyme.fwddiff @grad_sum_abs2(%x, %v) <{
    activity=[#enzyme.activity<enzyme_dup>],
    ret_activity=[#enzyme.activity<enzyme_dup>]
  }> : (tensor<8xf64>, tensor<8xf64>) -> (tensor<8xf64>, tensor<8xf64>)
  return %res#0, %res#1 : tensor<8xf64>, tensor<8xf64>
}

// WIDTH-LABEL: func.func private @fwddiffe2constraint(%arg0: tensor<8xf64>, %arg1: tensor<2x8xf64>) -> (tensor<8xf64>, tensor<2x8xf64>)
// WIDTH-DAG:     %[[FDY:.+]] = sdy.sharding_constraint %arg1 <@mesh, [{?}, {}]> : tensor<2x8xf64>
// WIDTH-DAG:     %[[FY:.+]] = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<8xf64>
// WIDTH-NEXT:    return %[[FY]], %[[FDY]] : tensor<8xf64>, tensor<2x8xf64>

// WIDTH-LABEL: func.func private @diffe2constraint(%arg0: tensor<8xf64>, %arg1: tensor<2x8xf64>) -> tensor<2x8xf64>
// WIDTH:         %[[RDX:.+]] = sdy.sharding_constraint %arg1 <@mesh, [{?}, {}]> : tensor<2x8xf64>
// WIDTH-NEXT:    return %[[RDX]] : tensor<2x8xf64>

// WIDTH-LABEL: func.func private @diffe2constraint_single(%arg0: tensor<8xf64>, %arg1: tensor<2x8xf64>) -> tensor<2x8xf64>
// WIDTH:         %[[SDX:.+]] = sdy.sharding_constraint %arg1 <@single, []> : tensor<2x8xf64>
// WIDTH-NEXT:    return %[[SDX]] : tensor<2x8xf64>

// WIDTH-LABEL: func.func private @diffe2constraint_scalar(%arg0: tensor<f64>, %arg1: tensor<2xf64>) -> tensor<2xf64>
// WIDTH:         %[[ZDX:.+]] = sdy.sharding_constraint %arg1 <@mesh, [{?}]> : tensor<2xf64>
// WIDTH-NEXT:    return %[[ZDX]] : tensor<2xf64>

// WIDTH-LABEL: func.func private @fwddiffediffesum_abs2(%arg0: tensor<8xf64>, %arg1: tensor<8xf64>, %arg2: tensor<f64>) -> (tensor<8xf64>, tensor<8xf64>)
// WIDTH-DAG:     %[[FSC0:.+]] = sdy.sharding_constraint %arg1 <@mesh, [{}]> : tensor<8xf64>
// WIDTH-DAG:     %[[PSC0:.+]] = sdy.sharding_constraint %arg0 <@mesh, [{}]> : tensor<8xf64>
// WIDTH-DAG:     %[[BCAST:.+]] = stablehlo.broadcast_in_dim %arg2, dims = [] : (tensor<f64>) -> tensor<8xf64>
// WIDTH-DAG:     %[[FMUL:.+]] = stablehlo.multiply %[[FSC0]], %[[BCAST]] : tensor<8xf64>
// WIDTH-DAG:     %[[PMUL:.+]] = stablehlo.multiply %[[BCAST]], %[[PSC0]] : tensor<8xf64>
// WIDTH-DAG:     %[[FADD:.+]] = stablehlo.add %[[FMUL]], %[[FMUL]] : tensor<8xf64>
// WIDTH-DAG:     %[[PADD:.+]] = stablehlo.add %[[PMUL]], %[[PMUL]] : tensor<8xf64>
// WIDTH-DAG:     %[[FHVP:.+]] = sdy.sharding_constraint %[[FADD]] <@mesh, [{}]> : tensor<8xf64>
// WIDTH-DAG:     %[[PGRAD:.+]] = sdy.sharding_constraint %[[PADD]] <@mesh, [{}]> : tensor<8xf64>
// WIDTH-NEXT:    return %[[PGRAD]], %[[FHVP]] : tensor<8xf64>, tensor<8xf64>
