// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program %s -o /dev/null | FileCheck %s

// A stablehlo.while of a constant trip count is unrolled before pricing, so
// its body is priced once per trip. Each mesh has 2 devices on one axis, 1
// FLOP/ns and 1 byte/ns of memory, and a 1 byte/ns link with 1000 ns rounds
// and a 5000 ns launch. A negate on tensor<4xf32> costs 16 + 16 = 32 ns. An
// all-reduce of 16 bytes over 2 devices is timed alone at 6032 ns
// (score_exported_program.mlir derives it). Times are seconds, matched up to
// the rounding of their last digits.

// A loop from 1 while below 4 runs 3 trips of a 32 ns negate: 96 ns.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "collectives": [],
// CHECK:      "serial": {
// CHECK-NEXT:   "communication": 0,
// CHECK-NEXT:   "compute": {{9.6(0{10,}[0-9]*)?e-08}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %one = stablehlo.constant dense<1> : tensor<i64>
  %four = stablehlo.constant dense<4> : tensor<i64>
  %r:2 = stablehlo.while(%i = %one, %v = %x) : tensor<i64>, tensor<4xf32>
    cond {
      %c = stablehlo.compare LT, %i, %four : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %j = stablehlo.add %i, %one : tensor<i64>
      %w = stablehlo.negate %v : tensor<4xf32>
      stablehlo.return %j, %w : tensor<i64>, tensor<4xf32>
    }
  return %r#1 : tensor<4xf32>
}

// -----

// A collective in the body is issued once per trip: 3 all-reduces, each after
// its trip's negate, so 3 * 6032 ns of communication and 3 * 32 ns of compute.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "collectives": [
// CHECK-NEXT:   {
// CHECK:          "count": 3,
// CHECK:          "kind": "all_reduce",
// CHECK:      "serial": {
// CHECK-NEXT:   "communication": {{1.8096(0{10,}[0-9]*)?e-05}},
// CHECK-NEXT:   "compute": {{9.6(0{10,}[0-9]*)?e-08}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0> : tensor<i64>
  %one = stablehlo.constant dense<1> : tensor<i64>
  %three = stablehlo.constant dense<3> : tensor<i64>
  %r:2 = stablehlo.while(%i = %zero, %v = %x) : tensor<i64>, tensor<4xf32>
    cond {
      %c = stablehlo.compare LT, %i, %three : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %j = stablehlo.add %i, %one : tensor<i64>
      %w = stablehlo.negate %v : tensor<4xf32>
      %s = "stablehlo.all_reduce"(%w) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
      ^bb0(%l: tensor<f32>, %m: tensor<f32>):
        %t = stablehlo.add %l, %m : tensor<f32>
        stablehlo.return %t : tensor<f32>
      }) : (tensor<4xf32>) -> tensor<4xf32>
      stablehlo.return %j, %s : tensor<i64>, tensor<4xf32>
    }
  return %r#1 : tensor<4xf32>
}

// -----

// Nested loops unroll level by level: 2 outer trips of 3 inner trips of a
// 32 ns negate, 192 ns.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "serial": {
// CHECK-NEXT:   "communication": 0,
// CHECK-NEXT:   "compute": {{1.92(0{10,}[0-9]*)?e-07}}
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %zero = stablehlo.constant dense<0> : tensor<i64>
  %one = stablehlo.constant dense<1> : tensor<i64>
  %two = stablehlo.constant dense<2> : tensor<i64>
  %three = stablehlo.constant dense<3> : tensor<i64>
  %r:2 = stablehlo.while(%i = %zero, %v = %x) : tensor<i64>, tensor<4xf32>
    cond {
      %c = stablehlo.compare LT, %i, %two : (tensor<i64>, tensor<i64>) -> tensor<i1>
      stablehlo.return %c : tensor<i1>
    } do {
      %j = stablehlo.add %i, %one : tensor<i64>
      %inner:2 = stablehlo.while(%k = %zero, %u = %v) : tensor<i64>, tensor<4xf32>
        cond {
          %d = stablehlo.compare LT, %k, %three : (tensor<i64>, tensor<i64>) -> tensor<i1>
          stablehlo.return %d : tensor<i1>
        } do {
          %l = stablehlo.add %k, %one : tensor<i64>
          %w = stablehlo.negate %u : tensor<4xf32>
          stablehlo.return %l, %w : tensor<i64>, tensor<4xf32>
        }
      stablehlo.return %j, %inner#1 : tensor<i64>, tensor<4xf32>
    }
  return %r#1 : tensor<4xf32>
}
