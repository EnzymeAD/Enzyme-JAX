// RUN: enzymexlamlir-opt --split-input-file --distributed-print-grammar-operators -verify-diagnostics %s

// A custom rule (from user IR, e.g. JAX custom_partitioning) does not say how
// its reduction factors combine, so the description treats them as additions
// and warns.
func.func @custom_rule_with_reduction(%a: tensor<4x8xf32>) -> tensor<4xf32> {
  // expected-warning @below {{custom sharding rule has reduction factors; they are treated as additions}}
  // expected-remark @below {{grammar sdy.stablehlo.custom_call axes #distributed.operator_axes<([i, j])->([i]) {i=4, j=8}> signature [parallel, reduce(add)]}}
  %0 = stablehlo.custom_call @my_reduce(%a) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i]) {i=4, j=8} reduction={j}, custom>} : (tensor<4x8xf32>) -> tensor<4xf32>
  return %0 : tensor<4xf32>
}

// -----

// A custom rule without reduction factors has nothing to warn about.
func.func @custom_rule_without_reduction(%a: tensor<4x8xf32>) -> tensor<4x8xf32> {
  // expected-remark @below {{grammar sdy.stablehlo.custom_call axes #distributed.operator_axes<([i, j])->([i, j]) {i=4, j=8}> signature [parallel, parallel]}}
  %0 = stablehlo.custom_call @my_copy(%a) {sdy.sharding_rule = #sdy.op_sharding_rule<([i, j])->([i, j]) {i=4, j=8}, custom>} : (tensor<4x8xf32>) -> tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

// A non-custom rule with a reduction factor is an ordinary description.
func.func @ordinary_rule_with_reduction(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>) -> tensor<4x16xf32> {
  // expected-remark @below {{grammar sdy.stablehlo.dot_general axes #distributed.operator_axes<([i, k], [k, j])->([i, j]) {i=4, j=16, k=8}> signature [parallel, parallel, reduce(add)]}}
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  return %0 : tensor<4x16xf32>
}

// -----

// A rule whose factors (i, j) only map a dimension they don't fit, together,
// leaves them describing nothing: the op gets no description and a warning.
func.func @rule_leaves_factors_undescribed(%a: tensor<8xf32>) -> tensor<8xf32> {
  // expected-warning @below {{sharding rule leaves factors i, j describing no dimension; the op is left undescribed}}
  %0 = stablehlo.custom_call @my_op(%a) {sdy.sharding_rule = #sdy.op_sharding_rule<([ij])->([ij]) {i=2, j=3}, custom>} : (tensor<8xf32>) -> tensor<8xf32>
  return %0 : tensor<8xf32>
}
