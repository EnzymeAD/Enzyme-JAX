// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s

// The module's decimation threshold is a non-negative i64.
// expected-error @+1 {{expects 'distributed.decimation_threshold' on a module, as a non-negative i64 that fits 32 bits, got -1 : i64}}
module @negative_threshold_below_zero attributes {distributed.decimation_threshold = -1 : i64} {
}

// -----

// A threshold of another integer type is refused.
// expected-error @+1 {{expects 'distributed.decimation_threshold' on a module, as a non-negative i64 that fits 32 bits, got 256 : i32}}
module @negative_threshold_i32 attributes {distributed.decimation_threshold = 256 : i32} {
}

// -----

// The threshold is accepted only on a module.
module {
  // expected-error @+1 {{expects 'distributed.decimation_threshold' on a module}}
  func.func @negative_threshold_on_function() attributes {distributed.decimation_threshold = 256 : i64} {
    return
  }
}
