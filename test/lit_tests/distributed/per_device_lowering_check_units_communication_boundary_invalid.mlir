// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-per-device-lowering=check-lowered-units=true %s -o /dev/null

// check-lowered-units checks every communication op of the module, a
// hand-written one too, and reports one it can't decode instead of failing on
// it.

// A summary naming an axis the mesh doesn't have.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_digit_outside_mesh(%x: tensor<2xf32>) -> tensor<2xf32> {
  // expected-error@+1 {{check-lowered-units: the device ids disagree with the communication summary: digit (3, 1, 2) lies within no axis of the mesh}}
  %y = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> {distributed.communication = {pattern = "permute", digits = [array<i64: 3, 1, 2>], shares = [1.0], bytes_in = 8, bytes_out = 8}} : (tensor<2xf32>) -> tensor<2xf32>
  return %y : tensor<2xf32>
}

// -----

// A communication op without a channel handle.
distributed.PhysicalMesh @mesh0 device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
func.func @negative_missing_channel(%x: tensor<2xf32>) -> tensor<2xf32> {
  // expected-error@+1 {{check-lowered-units: the device ids disagree with the communication summary: the op has no channel handle}}
  %y = "stablehlo.collective_permute"(%x) <{source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>}> {distributed.communication = {pattern = "permute", digits = [array<i64: 0, 1, 2>], shares = [1.0], bytes_in = 8, bytes_out = 8}} : (tensor<2xf32>) -> tensor<2xf32>
  return %y : tensor<2xf32>
}
