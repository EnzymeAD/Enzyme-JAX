// RUN: enzymexlamlir-opt --split-input-file --distributed-schedule-exported-program=schedule=sync %s | FileCheck %s

// schedule=sync puts each done right after its start, so a collective whose
// reader doesn't follow it gets a barrier right after it, and later uses read
// the barrier.

// The independent negate after the all-reduce would overlap it; the barrier
// waits for the all-reduce first, and the add reads the barrier.
// CHECK-LABEL: func.func @main
// CHECK:         %[[R:.*]] = "stablehlo.all_reduce"
// CHECK:         }) :
// CHECK-NEXT:    %[[W:.*]] = stablehlo.optimization_barrier {distributed.schedule_wait} %[[R]]
// CHECK-NEXT:    %[[B:.*]] = stablehlo.negate %arg1
// CHECK-NEXT:    %[[C:.*]] = stablehlo.add %[[W]], %[[B]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.negate %x : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.negate %y : tensor<4096xf32>
  %c = stablehlo.add %r, %b : tensor<4096xf32>
  return %c : tensor<4096xf32>
}

// -----

// A collective whose reader comes right after it needs no barrier, and one
// read by another collective is received by it (the scorer's rule): the
// all-gather reads the all-to-all directly.
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    %[[T:.*]] = "stablehlo.all_to_all"(%arg0)
// CHECK-NEXT:    %[[G:.*]] = "stablehlo.all_gather"(%[[T]])
// CHECK-NEXT:    %[[E:.*]] = stablehlo.exponential %[[G]]
// CHECK-NOT:   stablehlo.optimization_barrier
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>) -> tensor<8192xf32> {
  %t = "stablehlo.all_to_all"(%x) <{split_dimension = 0 : i64, concat_dimension = 0 : i64, split_count = 2 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> : (tensor<4096xf32>) -> tensor<4096xf32>
  %g = "stablehlo.all_gather"(%t) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> : (tensor<4096xf32>) -> tensor<8192xf32>
  %e = stablehlo.exponential %g : tensor<8192xf32>
  return %e : tensor<8192xf32>
}

// -----

// A variadic all-reduce gets one barrier on both results, and each later use
// reads its result of the barrier.
// CHECK-LABEL: func.func @main
// CHECK:         %[[R:.*]]:2 = "stablehlo.all_reduce"
// CHECK:         }) :
// CHECK-NEXT:    %[[W:.*]]:2 = stablehlo.optimization_barrier {distributed.schedule_wait} %[[R]]#0, %[[R]]#1
// CHECK-NEXT:    %[[B:.*]] = stablehlo.negate %arg2
// CHECK-NEXT:    %[[C:.*]] = stablehlo.add %[[W]]#1, %[[B]]
// CHECK-NEXT:    %[[D:.*]] = stablehlo.add %[[W]]#0, %[[C]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>, %z: tensor<4096xf32>) -> tensor<4096xf32> {
  %r:2 = "stablehlo.all_reduce"(%x, %y) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>, tensor<4096xf32>) -> (tensor<4096xf32>, tensor<4096xf32>)
  %b = stablehlo.negate %z : tensor<4096xf32>
  %c = stablehlo.add %r#1, %b : tensor<4096xf32>
  %d = stablehlo.add %r#0, %c : tensor<4096xf32>
  return %d : tensor<4096xf32>
}

// -----

// A collective read only by the return, with compute after it, is waited for
// where it is issued; the return reads the barrier.
// CHECK-LABEL: func.func @main
// CHECK:         %[[P:.*]] = "stablehlo.collective_permute"(%arg0)
// CHECK-NEXT:    %[[W:.*]] = stablehlo.optimization_barrier {distributed.schedule_wait} %[[P]]
// CHECK-NEXT:    %[[B:.*]] = stablehlo.negate %arg1
// CHECK-NEXT:    return %[[W]], %[[B]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> (tensor<4096xf32>, tensor<4096xf32>) {
  %p = "stablehlo.collective_permute"(%x) <{source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>, channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>}> : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.negate %y : tensor<4096xf32>
  return %p, %b : tensor<4096xf32>, tensor<4096xf32>
}
