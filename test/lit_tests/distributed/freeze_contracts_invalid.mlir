// RUN: enzymexlamlir-opt --distributed-freeze-contracts --split-input-file --verify-diagnostics %s

// A Shardy axis of 2 over physical axes of 3 and 2 (mesh 2*3 against 3*2)
// straddles them indivisibly.
module @reject_mixed_radix {
  sdy.mesh @mesh = <["a"=2, "b"=3]>
  distributed.PhysicalMesh @mesh6 device_target "cpu" axes [!distributed.physical_comm_axis<3, 2>, !distributed.physical_comm_axis<2, 1>]
  // expected-error @+1 {{cannot freeze the declared sharding of argument 0: dimension 0 is sharded by a part of Shardy axis "a" that is not a digit of one physical axis}}
  func.func @main(%x: tensor<6x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<6x4xf32> {
    return %x : tensor<6x4xf32>
  }
}

// -----

// The major 2 of an axis of 6 laid out as physical 3 (major) by 2 (minor) is
// not a digit of either physical axis.
module @reject_sub_axis_across_physical_digits {
  sdy.mesh @mesh = <["a"=6]>
  distributed.PhysicalMesh @mesh6 device_target "cpu" axes [!distributed.physical_comm_axis<3, 2>, !distributed.physical_comm_axis<2, 1>]
  // expected-error @+1 {{cannot freeze the declared sharding of argument 0: dimension 0 is sharded by a part of Shardy axis "a" that is not a digit of one physical axis}}
  func.func @main(%x: tensor<6x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a":(1)2}, {}]>}) -> tensor<6x4xf32> {
    return %x : tensor<6x4xf32>
  }
}

// -----

// Explicit device ids reorder the mesh's devices.
module @reject_device_ids {
  sdy.mesh @mesh = <["a"=4], device_ids=[3, 2, 1, 0]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  // expected-error @+1 {{cannot freeze the declared sharding of argument 0: a Shardy mesh with explicit device_ids is not supported}}
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x4xf32> {
    return %x : tensor<8x4xf32>
  }
}

// -----

// A 4-device Shardy mesh on a 128-device PhysicalMesh.
module @reject_device_count_mismatch {
  sdy.mesh @mesh = <["a"=2, "b"=2]>
  distributed.PhysicalMesh @mesh128 device_target "cpu" axes [!distributed.physical_comm_axis<16, 8>, !distributed.physical_comm_axis<8, 1>]
  // expected-error @+1 {{cannot freeze the declared sharding of argument 0: the Shardy mesh has 4 devices but the PhysicalMesh has 128}}
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x4xf32> {
    return %x : tensor<8x4xf32>
  }
}

// -----

// Unreduced axes on a declared result.
module @reject_unreduced_axes {
  sdy.mesh @mesh = <["a"=2, "b"=2]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]
  // expected-error @+1 {{cannot freeze the declared sharding of result 0: unreduced_axes are not supported}}
  func.func @main(%x: tensor<8x4xf32>) -> (tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}], unreduced={"b"}>}) {
    return %x : tensor<8x4xf32>
  }
}

// -----

// Physical axes numbering devices column-major.
module @reject_non_row_major_physical_mesh {
  sdy.mesh @mesh = <["a"=2, "b"=2]>
  // expected-error @+1 {{freezing a declared sharding needs physical axes whose id strides number devices row-major in declaration order}}
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>, !distributed.physical_comm_axis<2, 2>]
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x4xf32> {
    return %x : tensor<8x4xf32>
  }
}

// -----

// An open dimension leaves its layout to propagation, which a contract
// cannot.
module @reject_open_dimension {
  sdy.mesh @mesh = <["a"=4]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  // expected-error @+1 {{cannot freeze the declared sharding of argument 0: dimension 1 is open (unconstrained); an open dimension in a declared sharding is not supported yet}}
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {?}]>}) -> tensor<8x4xf32> {
    return %x : tensor<8x4xf32>
  }
}

// -----

// Sub-axes "a":(1)2 and "a":(3)2 of an axis of 6 cut it at 3 and at 2, which
// do not nest.
module @reject_sub_axes_that_do_not_nest {
  sdy.mesh @mesh = <["a"=6]>
  distributed.PhysicalMesh @mesh6 device_target "cpu" axes [!distributed.physical_comm_axis<6, 1>]
  // expected-error @+1 {{cannot freeze the declared sharding of argument 0: the parts of Shardy axis "a" in the sharding do not nest}}
  func.func @main(%x: tensor<6x6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a":(1)2}, {"a":(3)2}]>}) -> tensor<6x6xf32> {
    return %x : tensor<6x6xf32>
  }
}

// -----

// A dimension of 6 sharded 4 ways.
module @reject_indivisible_dimension {
  sdy.mesh @mesh = <["a"=4]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  // expected-error @+1 {{cannot freeze the declared sharding of argument 0: dimension 0 of size 6 is not divisible by its sharding of 4}}
  func.func @main(%x: tensor<6x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<6x4xf32> {
    return %x : tensor<6x4xf32>
  }
}

// -----

// A declared value of dynamic shape has no device-local extent to pin.
module @reject_dynamic_shape {
  sdy.mesh @mesh = <["a"=4]>
  distributed.PhysicalMesh @mesh4 device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>]
  // expected-error @+1 {{cannot freeze the declared sharding of argument 0: a frozen value needs a static shape}}
  func.func @main(%x: tensor<?x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<?x4xf32> {
    return %x : tensor<?x4xf32>
  }
}

// -----

// A declared sharding with no PhysicalMesh to pin it on.
// expected-error @+1 {{expected exactly one distributed physical mesh in module, found 0}}
module @reject_missing_physical_mesh {
  sdy.mesh @mesh = <["a"=4]>
  func.func @main(%x: tensor<8x4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"a"}, {}]>}) -> tensor<8x4xf32> {
    return %x : tensor<8x4xf32>
  }
}
