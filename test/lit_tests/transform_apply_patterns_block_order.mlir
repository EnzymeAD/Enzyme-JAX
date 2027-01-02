// RUN: enzymexlamlir-opt %s --split-input-file --transform-interpreter --verify-diagnostics | FileCheck %s

// Exercises `transform.enzyme_hlo.apply_patterns` with both Enzyme-HLO pattern
// descriptors (auto-generated and parameterized) and upstream pattern
// descriptors, including `max_iterations` and `apply_cse`.
module attributes {transform.with_named_sequence} {
  func.func @cse_and_common_compare(%x: tensor<2x3x4xf32>, %y: tensor<2x3x4xf32>)
      -> (tensor<2x3x4xf32>, tensor<2x3x4xf32>, tensor<2x3x4xi1>, tensor<2x3x4xi1>) {
    %tx0 = stablehlo.transpose %x, dims = [1, 0, 2] : (tensor<2x3x4xf32>) -> tensor<3x2x4xf32>
    %ty0 = stablehlo.transpose %y, dims = [1, 0, 2] : (tensor<2x3x4xf32>) -> tensor<3x2x4xf32>
    %a0 = stablehlo.add %tx0, %ty0 : tensor<3x2x4xf32>
    %b0 = stablehlo.transpose %a0, dims = [1, 0, 2] : (tensor<3x2x4xf32>) -> tensor<2x3x4xf32>
    %tx1 = stablehlo.transpose %x, dims = [0, 2, 1] : (tensor<2x3x4xf32>) -> tensor<2x4x3xf32>
    %ty1 = stablehlo.transpose %y, dims = [0, 2, 1] : (tensor<2x3x4xf32>) -> tensor<2x4x3xf32>
    %a1 = stablehlo.add %tx1, %ty1 : tensor<2x4x3xf32>
    %b1 = stablehlo.transpose %a1, dims = [0, 2, 1] : (tensor<2x4x3xf32>) -> tensor<2x3x4xf32>
    %c0 = stablehlo.compare LT, %x, %y, TOTALORDER : (tensor<2x3x4xf32>, tensor<2x3x4xf32>) -> tensor<2x3x4xi1>
    %c1 = stablehlo.compare GE, %x, %y, TOTALORDER : (tensor<2x3x4xf32>, tensor<2x3x4xf32>) -> tensor<2x3x4xi1>
    return %b0, %b1, %c0, %c1 : tensor<2x3x4xf32>, tensor<2x3x4xf32>, tensor<2x3x4xi1>, tensor<2x3x4xi1>
  }

  transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
    %funcs = transform.structured.match ops{["func.func"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.enzyme_hlo.apply_patterns to %funcs {
      transform.apply_patterns.canonicalization
      transform.apply_patterns.enzyme_hlo.transpose_elementwise <parameter = true>
      transform.apply_patterns.enzyme_hlo.transpose_transpose <benefit = 16>
      transform.apply_patterns.enzyme_hlo.cse_add <benefit = 16>
      transform.apply_patterns.enzyme_hlo.common_compare_expression_rewrite <parameter = false>
    } apply_cse max_iterations = 8 : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func.func @cse_and_common_compare
// CHECK-SAME:    (%[[X:.+]]: tensor<2x3x4xf32>, %[[Y:.+]]: tensor<2x3x4xf32>)
// CHECK:         %[[TX:.+]] = stablehlo.transpose %[[X]], dims = [0, 1, 2]
// CHECK:         %[[TY:.+]] = stablehlo.transpose %[[Y]], dims = [0, 1, 2]
// CHECK:         %[[ADD:.+]] = stablehlo.add %[[TX]], %[[TY]] : tensor<2x3x4xf32>
// CHECK-NOT:     stablehlo.add
// CHECK:         %[[CMP:.+]] = stablehlo.compare LT, %[[X]], %[[Y]], TOTALORDER
// CHECK:         %[[NOT:.+]] = stablehlo.not %[[CMP]]
// CHECK:         return %[[ADD]], %[[ADD]], %[[CMP]], %[[NOT]]

// -----

// Exercise the non-isolated target path with `apply_cse`: CSE deduplicates the
// two `stablehlo.multiply` ops on iteration 0 (`cseChanged == true`), clearing
// `BlockOpOrder`, which then lets `common_compare_expression_rewrite` fire on
// iteration 1.
module attributes {transform.with_named_sequence} {
  func.func @non_isolated_target(%cond: tensor<i1>, %x: tensor<4xf32>, %y: tensor<4xf32>)
      -> (tensor<4xi1>, tensor<4xi1>) {
    %res:2 = "stablehlo.if"(%cond) ({
      %m0 = stablehlo.multiply %x, %y : tensor<4xf32>
      %m1 = stablehlo.multiply %x, %y : tensor<4xf32>
      %c0 = stablehlo.compare LT, %m0, %x, TOTALORDER : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
      %c1 = stablehlo.compare GE, %m1, %x, TOTALORDER : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
      stablehlo.return %c0, %c1 : tensor<4xi1>, tensor<4xi1>
    }, {
      %c0 = stablehlo.compare LT, %x, %y, TOTALORDER : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
      stablehlo.return %c0, %c0 : tensor<4xi1>, tensor<4xi1>
    }) : (tensor<i1>) -> (tensor<4xi1>, tensor<4xi1>)
    return %res#0, %res#1 : tensor<4xi1>, tensor<4xi1>
  }

  transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
    %ifs = transform.structured.match ops{["stablehlo.if"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.enzyme_hlo.apply_patterns to %ifs {
      transform.apply_patterns.enzyme_hlo.common_compare_expression_rewrite <parameter = false>
    } apply_cse : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func.func @non_isolated_target
// CHECK-SAME:    (%[[COND:.+]]: tensor<i1>, %[[X:.+]]: tensor<4xf32>, %[[Y:.+]]: tensor<4xf32>)
// CHECK:         "stablehlo.if"(%[[COND]])
// CHECK:           %[[MUL:.+]] = stablehlo.multiply %[[X]], %[[Y]] : tensor<4xf32>
// CHECK-NOT:       stablehlo.multiply
// CHECK:           %[[CMP:.+]] = stablehlo.compare LT, %[[MUL]], %[[X]], TOTALORDER
// CHECK:           %[[NOT:.+]] = stablehlo.not %[[CMP]]
// CHECK:           stablehlo.return %[[CMP]], %[[NOT]]

// -----

// Exercise `use_multirotate_neutral_result` (dominance via BlockOpOrder) and
// an empty pattern region.
module attributes {transform.with_named_sequence} {
  func.func @multirotate_neutral_result(%x: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
    %before = stablehlo.negate %x : tensor<4xf32>
    %mr:3 = "enzymexla.multi_rotate"(%x) <{dimension = 0 : i32, left_amount = 1 : i32, right_amount = 1 : i32}> : (tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>)
    %after = stablehlo.abs %x : tensor<4xf32>
    %sum = stablehlo.add %before, %after : tensor<4xf32>
    return %sum, %mr#0 : tensor<4xf32>, tensor<4xf32>
  }

  transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
    %mr_fn = transform.structured.match ops{["func.func"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.enzyme_hlo.apply_patterns to %mr_fn {} : !transform.any_op
    transform.enzyme_hlo.apply_patterns to %mr_fn {
      transform.apply_patterns.enzyme_hlo.use_multirotate_neutral_result
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func.func @multirotate_neutral_result
// CHECK-SAME:    (%[[X:.+]]: tensor<4xf32>)
// CHECK:         %[[BEFORE:.+]] = stablehlo.negate %[[X]]
// CHECK:         %[[MR:.+]]:3 = "enzymexla.multi_rotate"(%[[X]])
// CHECK:         %[[AFTER:.+]] = stablehlo.abs %[[MR]]#1
// CHECK:         %[[SUM:.+]] = stablehlo.add %[[BEFORE]], %[[AFTER]]
// CHECK:         return %[[SUM]], %[[MR]]#0

// -----

// Exercise `max_num_rewrites`: two rewrites converge in `max_iterations = 2`
// when unrestricted, but fail to converge when capped at 1 rewrite/iteration.
module attributes {transform.with_named_sequence} {
  // expected-error @below {{greedy pattern application failed}}
  func.func @max_num_rewrites_limit(%x: tensor<4xf32>, %y: tensor<4xf32>)
      -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
    %a0 = stablehlo.add %x, %y : tensor<4xf32>
    %a1 = stablehlo.add %x, %y : tensor<4xf32>
    %b0 = stablehlo.add %y, %y : tensor<4xf32>
    %b1 = stablehlo.add %y, %y : tensor<4xf32>
    return %a0, %a1, %b0, %b1 : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
  }

  transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
    %fn = transform.structured.match ops{["func.func"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.enzyme_hlo.apply_patterns to %fn {
      transform.apply_patterns.enzyme_hlo.cse_add <benefit = 16>
    } max_iterations = 2 max_num_rewrites = 1 : !transform.any_op
    transform.yield
  }
}

// -----

// Exercise repeated `apply_patterns` calls with both matching and differing
// pattern attributes across multiple functions so the frozen pattern cache
// distinguishes attributes and shares block-order tracking safely.
module attributes {transform.with_named_sequence} {
  func.func @cached_one(%x: tensor<2x3xf32>, %y: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>) {
    %a0 = stablehlo.add %x, %y : tensor<2x3xf32>
    %a1 = stablehlo.add %x, %y : tensor<2x3xf32>
    return %a0, %a1 : tensor<2x3xf32>, tensor<2x3xf32>
  }

  func.func @cached_two(%x: tensor<2x3xf32>, %y: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<3x2xf32>) {
    %t0 = stablehlo.transpose %x, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
    %t1 = stablehlo.transpose %y, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
    %s = stablehlo.add %t0, %t1 : tensor<3x2xf32>
    %r = stablehlo.transpose %s, dims = [1, 0] : (tensor<3x2xf32>) -> tensor<2x3xf32>
    return %r, %s : tensor<2x3xf32>, tensor<3x2xf32>
  }

  transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
    %funcs = transform.structured.match ops{["func.func"]} in %arg0 : (!transform.any_op) -> !transform.any_op
    transform.enzyme_hlo.apply_patterns to %funcs {
      transform.apply_patterns.enzyme_hlo.cse_add <benefit = 16>
      transform.apply_patterns.enzyme_hlo.transpose_elementwise <parameter = true>
    } : !transform.any_op
    transform.enzyme_hlo.apply_patterns to %funcs {
      transform.apply_patterns.enzyme_hlo.cse_add <benefit = 16>
      transform.apply_patterns.enzyme_hlo.transpose_elementwise <parameter = true>
    } : !transform.any_op
    transform.enzyme_hlo.apply_patterns to %funcs {
      transform.apply_patterns.enzyme_hlo.cse_add <benefit = 16>
      transform.apply_patterns.enzyme_hlo.transpose_elementwise <parameter = false>
    } : !transform.any_op
    transform.yield
  }
}

// CHECK-LABEL: func.func @cached_one
// CHECK-SAME:    (%[[X:.+]]: tensor<2x3xf32>, %[[Y:.+]]: tensor<2x3xf32>)
// CHECK:         %[[ADD:.+]] = stablehlo.add %[[X]], %[[Y]] : tensor<2x3xf32>
// CHECK-NOT:     stablehlo.add
// CHECK:         return %[[ADD]], %[[ADD]]

// CHECK-LABEL: func.func @cached_two
// CHECK-SAME:    (%[[X:.+]]: tensor<2x3xf32>, %[[Y:.+]]: tensor<2x3xf32>)
// CHECK-DAG:     %[[T0:.+]] = stablehlo.transpose %[[X]], dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
// CHECK-DAG:     %[[T1:.+]] = stablehlo.transpose %[[Y]], dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
// CHECK-DAG:     %[[S:.+]] = stablehlo.add %[[T0]], %[[T1]] : tensor<3x2xf32>
// CHECK-DAG:     %[[RT0:.+]] = stablehlo.transpose %[[T0]], dims = [1, 0] : (tensor<3x2xf32>) -> tensor<2x3xf32>
// CHECK-DAG:     %[[RT1:.+]] = stablehlo.transpose %[[T1]], dims = [1, 0] : (tensor<3x2xf32>) -> tensor<2x3xf32>
// CHECK:         %[[R:.+]] = stablehlo.add %[[RT0]], %[[RT1]] : tensor<2x3xf32>
// CHECK:         return %[[R]], %[[S]]

// -----

// Reject non-PatternDescriptorOpInterface children during verification.
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
    // expected-error @below {{expected children ops to implement PatternDescriptorOpInterface}}
    transform.enzyme_hlo.apply_patterns to %arg0 {
      // expected-note @below {{op without interface}}
      transform.yield
    } : !transform.any_op
    transform.yield
  }
}

// -----

// Reject applying the transform to an ancestor of itself.
// expected-note @below {{target payload op}}
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%arg0: !transform.any_op) {
    // expected-error @below {{cannot apply transform to itself (or one of its ancestors)}}
    transform.enzyme_hlo.apply_patterns to %arg0 {
      transform.apply_patterns.enzyme_hlo.cse_add
    } : !transform.any_op
    transform.yield
  }
}
