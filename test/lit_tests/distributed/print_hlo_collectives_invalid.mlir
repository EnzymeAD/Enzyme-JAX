// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-hlo-collectives %s -o /dev/null

// A collective without a normal form here is an error.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @negative_collective_broadcast(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{exported-program scoring has no normal form for stablehlo.collective_broadcast}}
  %r = "stablehlo.collective_broadcast"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// Ids are read as partition ids, which needs one replica.
module attributes {mhlo.num_replicas = 2 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @negative_two_replicas(%x: tensor<4xf32>) -> tensor<4xf32> {
    // expected-error @below {{exported-program scoring reads ids as partition ids, which needs one replica, not 2}}
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> : (tensor<4xf32>) -> tensor<4xf32>
    return %r : tensor<4xf32>
  }
}

// -----

// Pricing needs a physical mesh.
// expected-error @below {{expected exactly one distributed physical mesh in module, found 0}}
module {
  func.func @negative_no_mesh(%x: tensor<4xf32>) -> tensor<4xf32> {
    return %x : tensor<4xf32>
  }
}

// -----

// Ids outside the mesh are an error.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @negative_id_outside_mesh(%x: tensor<4xf32>) -> tensor<8xf32> {
  // expected-error @below {{device id 2 is outside the mesh's 2 devices}}
  %r = "stablehlo.all_gather"(%x) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>, use_global_device_ids}> : (tensor<4xf32>) -> tensor<8xf32>
  return %r : tensor<8xf32>
}

// -----

// A permute's pairs are checked the same way.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @negative_pair_outside_mesh(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{device id 3 is outside the mesh's 2 devices}}
  %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, source_target_pairs = dense<[[0, 3]]> : tensor<1x2xi64>}> : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// A program partitioned for another device count can't be read on this mesh.
module attributes {mhlo.num_partitions = 4 : i32, mhlo.num_replicas = 1 : i32} {
  distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

  func.func @negative_partition_count(%x: tensor<4xf32>) -> tensor<4xf32> {
    // expected-error @below {{the program has 4 partitions but the mesh has 2 devices}}
    %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> : (tensor<4xf32>) -> tensor<4xf32>
    return %r : tensor<4xf32>
  }
}
