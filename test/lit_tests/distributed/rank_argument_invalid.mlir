// RUN: enzymexlamlir-opt --split-input-file --distributed-rank-argument --verify-diagnostics %s

// distributed-rank-argument reads user-supplied exports, so a module not in
// distributed-to-stablehlo's form is a diagnostic. Each case reads
// partition_id unless the case is about the module's attributes.

// A bare per-device @main, with no @main_per_device to take the local rank.
// expected-error @+1 {{expected a func.func @main_per_device called from a global-shaped @main}}
module @negative_bare_per_device_main attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main(%arg0: tensor<2xf32> {mhlo.sharding = "{devices=[4]<=[4]}"}) -> tensor<ui32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    return %0 : tensor<ui32>
  }
}

// -----

// Without mhlo.num_partitions the global rank has no size.
// expected-error @+1 {{expected a positive integer 'mhlo.num_partitions'}}
module @negative_missing_num_partitions attributes {mhlo.num_replicas = 1 : i32} {
  func.func @main() -> tensor<ui32> {
    %0 = call @main_per_device() : () -> tensor<ui32>
    return %0 : tensor<ui32>
  }
  func.func private @main_per_device() -> tensor<ui32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    return %0 : tensor<ui32>
  }
}

// -----

// More than one replica, where replica_id is not the constant 0.
// expected-error @+1 {{expected one replica, found 'mhlo.num_replicas' = 2}}
module @negative_two_replicas attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 2 : i32} {
  func.func @main() -> tensor<ui32> {
    %0 = call @main_per_device() : () -> tensor<ui32>
    return %0 : tensor<ui32>
  }
  func.func private @main_per_device() -> tensor<ui32> {
    %0 = stablehlo.replica_id : tensor<ui32>
    return %0 : tensor<ui32>
  }
}

// -----

// @main_per_device called twice: the rank has no single place to enter.
module @negative_entry_called_twice attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main() -> tensor<ui32> {
    %0 = call @main_per_device() : () -> tensor<ui32>
    %1 = call @main_per_device() : () -> tensor<ui32>
    return %1 : tensor<ui32>
  }
  // expected-error @+1 {{expected exactly one reference to @main_per_device: a func.call in @main}}
  func.func private @main_per_device() -> tensor<ui32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    return %0 : tensor<ui32>
  }
}

// -----

// @main_per_device called from a function other than @main.
module @negative_entry_called_from_other_function attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main() -> tensor<ui32> {
    %0 = call @wrapper() : () -> tensor<ui32>
    return %0 : tensor<ui32>
  }
  func.func private @wrapper() -> tensor<ui32> {
    // expected-error @+1 {{expected exactly one reference to @main_per_device: a func.call in @main}}
    %0 = call @main_per_device() : () -> tensor<ui32>
    return %0 : tensor<ui32>
  }
  func.func private @main_per_device() -> tensor<ui32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    return %0 : tensor<ui32>
  }
}

// -----

// A function reading partition_id that @main_per_device never calls.
module @negative_unreached_reader attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main() -> tensor<ui32> {
    %0 = call @main_per_device() : () -> tensor<ui32>
    return %0 : tensor<ui32>
  }
  func.func private @main_per_device() -> tensor<ui32> {
    %0 = stablehlo.constant dense<0> : tensor<ui32>
    return %0 : tensor<ui32>
  }
  // expected-error @+1 {{expected @unreached, which reads the device rank, to be reached from @main_per_device through func.call}}
  func.func private @unreached() -> tensor<ui32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    return %0 : tensor<ui32>
  }
}

// -----

// The global @main calling a rank reader directly, outside the per-device
// program.
module @negative_reader_called_from_main attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main() -> tensor<ui32> {
    %0 = call @main_per_device() : () -> tensor<ui32>
    // expected-error @+1 {{expected @reader, which reads the device rank, to be called only from functions that @main_per_device reaches through func.call}}
    %1 = call @reader() : () -> tensor<ui32>
    return %1 : tensor<ui32>
  }
  func.func private @main_per_device() -> tensor<ui32> {
    %0 = call @reader() : () -> tensor<ui32>
    return %0 : tensor<ui32>
  }
  func.func private @reader() -> tensor<ui32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    return %0 : tensor<ui32>
  }
}

// -----

// A rank reader referenced other than by func.call, which can't pass the rank.
module @negative_reader_referenced_by_constant attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main() -> tensor<ui32> {
    %0 = call @main_per_device() : () -> tensor<ui32>
    return %0 : tensor<ui32>
  }
  func.func private @main_per_device() -> tensor<ui32> {
    // expected-error @+1 {{expected @reader, which reads the device rank, to be referenced only by func.call}}
    %f = func.constant @reader : () -> tensor<ui32>
    %0 = func.call_indirect %f() : () -> tensor<ui32>
    %1 = call @reader() : () -> tensor<ui32>
    return %1 : tensor<ui32>
  }
  func.func private @reader() -> tensor<ui32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    return %0 : tensor<ui32>
  }
}

// -----

// A zero partition count.
// expected-error @+1 {{expected a positive integer 'mhlo.num_partitions'}}
module @negative_zero_partitions attributes {mhlo.num_partitions = 0 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main() -> tensor<ui32> {
    %0 = call @main_per_device() : () -> tensor<ui32>
    return %0 : tensor<ui32>
  }
  func.func private @main_per_device() -> tensor<ui32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    return %0 : tensor<ui32>
  }
}

// -----

// A negative partition count.
// expected-error @+1 {{expected a positive integer 'mhlo.num_partitions'}}
module @negative_minus_one_partitions attributes {mhlo.num_partitions = -1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main() -> tensor<ui32> {
    %0 = call @main_per_device() : () -> tensor<ui32>
    return %0 : tensor<ui32>
  }
  func.func private @main_per_device() -> tensor<ui32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    return %0 : tensor<ui32>
  }
}

// -----

// @main_per_device called from the module body, outside any function.
module @negative_entry_called_from_module attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  // expected-error @+1 {{expected exactly one reference to @main_per_device: a func.call in @main}}
  %top = func.call @main_per_device() : () -> tensor<ui32>
  func.func private @main_per_device() -> tensor<ui32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    return %0 : tensor<ui32>
  }
}

// -----

// A rank reader called from the module body, outside any function.
module @negative_reader_called_from_module attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  // expected-error @+1 {{expected @reader, which reads the device rank, to be called only from functions that @main_per_device reaches through func.call}}
  %top = func.call @reader() : () -> tensor<ui32>
  func.func @main() -> tensor<ui32> {
    %0 = call @main_per_device() : () -> tensor<ui32>
    return %0 : tensor<ui32>
  }
  func.func private @main_per_device() -> tensor<ui32> {
    %0 = call @reader() : () -> tensor<ui32>
    return %0 : tensor<ui32>
  }
  func.func private @reader() -> tensor<ui32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    return %0 : tensor<ui32>
  }
}

// -----

// A partition_id beside an existing rank argument, which a second one would
// duplicate.
module @negative_partition_id_beside_rank_argument attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  func.func @main(%arg0: tensor<4xui32> {distributed.device_rank, mhlo.sharding = "{devices=[4]<=[4]}"}) -> tensor<ui32> {
    %0 = stablehlo.custom_call @Sharding(%arg0) {backend_config = "", mhlo.sharding = "{devices=[4]<=[4]}"} : (tensor<4xui32>) -> tensor<4xui32>
    %1 = stablehlo.custom_call @SPMDFullToShardShape(%0) {backend_config = "", mhlo.sharding = "{manual}"} : (tensor<4xui32>) -> tensor<1xui32>
    %2 = call @main_per_device(%1) : (tensor<1xui32>) -> tensor<ui32>
    return %2 : tensor<ui32>
  }
  // expected-error @+1 {{expected no partition_id in a module whose @main_per_device already takes the device rank}}
  func.func private @main_per_device(%arg0: tensor<1xui32> {distributed.device_rank}) -> tensor<ui32> {
    %0 = stablehlo.partition_id : tensor<ui32>
    return %0 : tensor<ui32>
  }
}
