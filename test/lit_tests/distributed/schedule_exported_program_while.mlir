// RUN: enzymexlamlir-opt --distributed-schedule-exported-program=schedule=latency-hiding %s | FileCheck %s

// The scheduler prepares the program as the scorer does, so a loop of a
// constant trip count is unrolled and each trip's collective is scheduled as
// a top-level collective. The copies share the loop's channel handle, which
// the round trip through HLO accepts.
// CHECK-LABEL: func.func @main
// CHECK-NOT:     stablehlo.while
// CHECK-COUNT-3: stablehlo.all_reduce
// CHECK-NOT:     stablehlo.all_reduce
// CHECK:         return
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
