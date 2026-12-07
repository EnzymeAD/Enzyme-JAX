// RUN: enzymexlamlir-opt %s --distributed-split-runtime-offset-accesses=static-offset-limit=-1 --verify-diagnostics

// A negative limit is refused.
// expected-error @below {{static-offset-limit must be at least 0, got -1}}
module {
func.func @negative_limit(%a: tensor<4xf32>) -> tensor<4xf32> {
  return %a : tensor<4xf32>
}
}
