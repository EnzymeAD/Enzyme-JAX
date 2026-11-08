// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function --split-input-file --verify-diagnostics %s | FileCheck %s

// A mesh with no users is rejected.
module @negative_unused_mesh {
  // expected-error @+1 {{Shardy IR other than sdy.sharding_rule reaches convert-main-to-distributed-function}}
  sdy.mesh @mesh = <["a"=2]>
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    return %x : tensor<8xf32>
  }
}

// -----

// A sharding on a function argument. The mesh follows the function so that
// the walk meets the sharding first; the cases below do the same.
module @negative_argument_sharding {
  // expected-error @+1 {{Shardy IR other than sdy.sharding_rule}}
  func.func @main(%x: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) -> tensor<8xf32> {
    return %x : tensor<8xf32>
  }
  sdy.mesh @mesh = <["a"=2]>
}

// -----

// A sharding on a function result.
module @negative_result_sharding {
  // expected-error @+1 {{Shardy IR other than sdy.sharding_rule}}
  func.func @main(%x: tensor<8xf32>) -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}) {
    return %x : tensor<8xf32>
  }
  sdy.mesh @mesh = <["a"=2]>
}

// -----

// A sharding on an op in the body.
module @negative_op_sharding {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    // expected-error @+1 {{Shardy IR other than sdy.sharding_rule}}
    %y = stablehlo.add %x, %x {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"a"}]>]>} : tensor<8xf32>
    return %y : tensor<8xf32>
  }
  sdy.mesh @mesh = <["a"=2]>
}

// -----

// A Shardy op in the body.
module @negative_shardy_op {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    // expected-error @+1 {{Shardy IR other than sdy.sharding_rule}}
    %y = sdy.sharding_constraint %x <@mesh, [{"a"}]> : tensor<8xf32>
    return %y : tensor<8xf32>
  }
  sdy.mesh @mesh = <["a"=2]>
}

// -----

// A Shardy op nested in a region of a callee.
module @negative_nested_in_callee {
  func.func private @callee(%pred: tensor<i1>, %x: tensor<8xf32>) -> tensor<8xf32> {
    %y = "stablehlo.if"(%pred) ({
      // expected-error @+1 {{Shardy IR other than sdy.sharding_rule}}
      %c = sdy.sharding_constraint %x <@mesh, [{"a"}]> : tensor<8xf32>
      stablehlo.return %c : tensor<8xf32>
    }, {
      stablehlo.return %x : tensor<8xf32>
    }) : (tensor<i1>) -> tensor<8xf32>
    return %y : tensor<8xf32>
  }
  func.func @main(%pred: tensor<i1>, %x: tensor<8xf32>) -> tensor<8xf32> {
    %y = func.call @callee(%pred, %x) : (tensor<i1>, tensor<8xf32>) -> tensor<8xf32>
    return %y : tensor<8xf32>
  }
  sdy.mesh @mesh = <["a"=2]>
}

// -----

// A sharding on a call's argument, which would otherwise reach the
// distributed call.
module @negative_call_argument_sharding {
  func.func private @callee(%h: tensor<8xf32>) -> tensor<8xf32> {
    return %h : tensor<8xf32>
  }
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    // expected-error @+1 {{Shardy IR other than sdy.sharding_rule}}
    %y = "func.call"(%x) <{callee = @callee, arg_attrs = [{sdy.sharding = #sdy.sharding<@mesh, [{"a"}]>}]}> : (tensor<8xf32>) -> tensor<8xf32>
    return %y : tensor<8xf32>
  }
  sdy.mesh @mesh = <["a"=2]>
}

// -----

// An operator sharding rule is the one Shardy attribute the pass accepts.
// CHECK-LABEL: "distributed.DistributedFunction"
// CHECK-SAME: sym_name = "main"
module @sharding_rule_accepted {
  func.func @main(%x: tensor<8xf32>) -> tensor<8xf32> {
    %y = stablehlo.add %x, %x {sdy.sharding_rule = #sdy.op_sharding_rule<([i], [i])->([i]) {i=8}>} : tensor<8xf32>
    return %y : tensor<8xf32>
  }
}
