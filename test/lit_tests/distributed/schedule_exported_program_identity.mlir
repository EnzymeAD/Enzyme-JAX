// RUN: enzymexlamlir-opt --split-input-file --distributed-schedule-exported-program=schedule=identity %s | FileCheck %s

// schedule=identity round-trips the entry through HLO with async collectives
// and writes back the program's own order: each collective's done sits just
// before its first reader, so no barrier is written. Each program puts
// independent compute between a collective and its reader, which a post-order
// rebuild would move.

// An all-reduce.
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    %[[A:.*]] = stablehlo.negate %arg0
// CHECK-NEXT:    %[[R:.*]] = "stablehlo.all_reduce"(%[[A]])
// CHECK-NOT:     stablehlo.optimization_barrier
// CHECK:         %[[B:.*]] = stablehlo.negate %arg1
// CHECK-NEXT:    %[[C:.*]] = stablehlo.add %[[R]], %[[B]]
// CHECK-NEXT:    return %[[C]]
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

// An all-gather, its result read last.
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    %[[G:.*]] = "stablehlo.all_gather"(%arg0)
// CHECK-NEXT:    %[[B:.*]] = stablehlo.negate %arg1
// CHECK-NEXT:    %[[C:.*]] = stablehlo.add %[[G]], %[[B]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<2048xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %g = "stablehlo.all_gather"(%x) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> : (tensor<2048xf32>) -> tensor<4096xf32>
  %b = stablehlo.negate %y : tensor<4096xf32>
  %c = stablehlo.add %g, %b : tensor<4096xf32>
  return %c : tensor<4096xf32>
}

// -----

// A reduce-scatter.
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    %[[S:.*]] = "stablehlo.reduce_scatter"(%arg0)
// CHECK-NOT:     stablehlo.optimization_barrier
// CHECK:         %[[B:.*]] = stablehlo.negate %arg1
// CHECK-NEXT:    %[[C:.*]] = stablehlo.add %[[S]], %[[B]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<2048xf32>) -> tensor<2048xf32> {
  %s = "stablehlo.reduce_scatter"(%x) <{scatter_dimension = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %t = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %t : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<2048xf32>
  %b = stablehlo.negate %y : tensor<2048xf32>
  %c = stablehlo.add %s, %b : tensor<2048xf32>
  return %c : tensor<2048xf32>
}

// -----

// An all-to-all.
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    %[[T:.*]] = "stablehlo.all_to_all"(%arg0)
// CHECK-NEXT:    %[[B:.*]] = stablehlo.negate %arg1
// CHECK-NEXT:    %[[C:.*]] = stablehlo.add %[[T]], %[[B]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %t = "stablehlo.all_to_all"(%x) <{split_dimension = 0 : i64, concat_dimension = 0 : i64, split_count = 2 : i64, channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.negate %y : tensor<4096xf32>
  %c = stablehlo.add %t, %b : tensor<4096xf32>
  return %c : tensor<4096xf32>
}

// -----

// A collective-permute.
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    %[[P:.*]] = "stablehlo.collective_permute"(%arg0)
// CHECK-NEXT:    %[[B:.*]] = stablehlo.negate %arg1
// CHECK-NEXT:    %[[C:.*]] = stablehlo.add %[[P]], %[[B]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %p = "stablehlo.collective_permute"(%x) <{source_target_pairs = dense<[[0, 1], [1, 0]]> : tensor<2x2xi64>, channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>}> : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.negate %y : tensor<4096xf32>
  %c = stablehlo.add %p, %b : tensor<4096xf32>
  return %c : tensor<4096xf32>
}

// -----

// A variadic all-reduce, one tuple-shaped instruction in HLO, whose results
// are read at different points.
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    %[[R:.*]]:2 = "stablehlo.all_reduce"(%arg0, %arg1)
// CHECK-NOT:     stablehlo.optimization_barrier
// CHECK:         %[[B:.*]] = stablehlo.negate %arg2
// CHECK-NEXT:    %[[C:.*]] = stablehlo.add %[[R]]#1, %[[B]]
// CHECK-NEXT:    %[[D:.*]] = stablehlo.add %[[R]]#0, %[[C]]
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

// A program without collectives keeps its order, which isn't post order.
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    %[[A:.*]] = stablehlo.negate %arg0
// CHECK-NEXT:    %[[B:.*]] = stablehlo.exponential %arg1
// CHECK-NEXT:    %[[C:.*]] = stablehlo.add %[[A]], %[[A]]
// CHECK-NEXT:    %[[D:.*]] = stablehlo.add %[[B]], %[[C]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.negate %x : tensor<4096xf32>
  %b = stablehlo.exponential %y : tensor<4096xf32>
  %c = stablehlo.add %a, %a : tensor<4096xf32>
  %d = stablehlo.add %b, %c : tensor<4096xf32>
  return %d : tensor<4096xf32>
}

// -----

// Calls are inlined first, as the scorer inlines them, and the callee goes.
// CHECK-NOT:   func.func private @layer
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    %[[A:.*]] = stablehlo.negate %arg0
// CHECK-NEXT:    %[[R:.*]] = "stablehlo.all_reduce"(%[[A]])
// CHECK-NOT:     stablehlo.optimization_barrier
// CHECK:         %[[B:.*]] = stablehlo.negate %arg1
// CHECK-NEXT:    %[[C:.*]] = stablehlo.add %[[R]], %[[B]]
// CHECK-NOT:   func.call
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func private @layer(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.negate %x : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  return %r : tensor<4096xf32>
}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %r = func.call @layer(%x) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.negate %y : tensor<4096xf32>
  %c = stablehlo.add %r, %b : tensor<4096xf32>
  return %c : tensor<4096xf32>
}

// -----

// Constants, which the exporter leaves untagged, are written back first.
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    %[[K:.*]] = stablehlo.constant
// CHECK-NEXT:    %[[A:.*]] = stablehlo.negate %arg0
// CHECK-NEXT:    %[[R:.*]] = "stablehlo.all_reduce"(%[[A]])
// CHECK:         %[[B:.*]] = stablehlo.add %[[R]], %[[K]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %k = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>
  %b = stablehlo.add %r, %k : tensor<4xf32>
  return %b : tensor<4xf32>
}

// -----

// Replica groups naming an sdy.mesh by its axes: the mesh goes into the HLO
// export with the entry.
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    %[[A:.*]] = stablehlo.negate %arg0
// CHECK-NEXT:    %[[R:.*]] = "stablehlo.all_reduce"(%[[A]]) {{.*}}#stablehlo.replica_group_mesh_axes<mesh = @mesh
// CHECK:         %[[B:.*]] = stablehlo.negate %arg1
// CHECK-NEXT:    %[[C:.*]] = stablehlo.add %[[R]], %[[B]]
sdy.mesh @mesh = <["t"=2]>
distributed.PhysicalMesh @physical device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.negate %x : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @mesh, axes = [#stablehlo.axis_ref<name = "t">]>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.negate %y : tensor<4096xf32>
  %c = stablehlo.add %r, %b : tensor<4096xf32>
  return %c : tensor<4096xf32>
}
