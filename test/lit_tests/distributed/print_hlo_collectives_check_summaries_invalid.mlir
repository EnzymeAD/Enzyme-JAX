// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-print-hlo-collectives=check-summaries %s -o /dev/null

// check-summaries fails where the decoder disagrees with what the lowering
// priced. The mesh's two axes have different round latencies, so a permute
// over one prices differently from one over the other.

// A permute whose summary declares axis 0 but whose pairs cross axis 1.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_latencies = [1.0e-6, 3.0e-6]}

func.func @negative_summary_disagrees(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{check-summaries: the permute decodes to}}
  %r = "stablehlo.collective_permute"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, source_target_pairs = dense<[[0, 1], [1, 0], [2, 3], [3, 2]]> : tensor<4x2xi64>}> {distributed.communication = {pattern = "permute", digits = [array<i64: 0, 1, 2>], shares = [1.0], bytes_in = 16 : i64, bytes_out = 16 : i64}} : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// The lowering emits one step per op, so a collective that plans as a chain
// over both axes is not one it emitted.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]

func.func @negative_not_one_step(%x: tensor<4xf32>) -> tensor<4xf32> {
  // expected-error @below {{check-summaries: a lowered collective decodes to something other than one step of its kind on one axis}}
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>, use_global_device_ids}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %s = stablehlo.add %a, %b : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}
