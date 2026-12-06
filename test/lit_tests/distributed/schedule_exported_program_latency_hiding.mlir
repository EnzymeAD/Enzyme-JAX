// RUN: enzymexlamlir-opt --split-input-file --distributed-schedule-exported-program %s | FileCheck %s

// The default schedule=latency-hiding orders the entry as XLA's latency-hiding
// scheduler does under the scorer's cost model. On this mesh one 16 KiB
// collective takes about 22 us alone and one 4096-element exponential about
// 20 us, so a collective can hide one or two of them.

// Independent compute written after a collective's reader moves between the
// collective and its reader.
// CHECK-LABEL: func.func @main
// CHECK:         %[[R:.*]] = "stablehlo.all_reduce"
// CHECK:         }) :
// CHECK-NEXT:    %[[B:.*]] = stablehlo.exponential %arg1
// CHECK-NEXT:    %[[C:.*]] = stablehlo.add %[[R]], %[[R]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %c = stablehlo.add %r, %r : tensor<4096xf32>
  %b = stablehlo.exponential %y : tensor<4096xf32>
  %d = stablehlo.add %c, %b : tensor<4096xf32>
  return %d : tensor<4096xf32>
}

// -----

// A collective whose operand is ready early is issued right after its
// producer, ahead of compute written before it.
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    %[[A:.*]] = stablehlo.negate %arg0
// CHECK-NEXT:    %[[R:.*]] = "stablehlo.all_reduce"(%[[A]])
// CHECK:         stablehlo.exponential %arg1
// CHECK:         stablehlo.add %[[R]]
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.negate %x : tensor<4096xf32>
  %b = stablehlo.exponential %y : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %c = stablehlo.add %r, %b : tensor<4096xf32>
  return %c : tensor<4096xf32>
}

// -----

// With one collective in flight per axis, the first all-reduce is waited for
// (a barrier) before the second, on the same axis, is issued.
// CHECK-LABEL: func.func @main
// CHECK:         %[[R:.*]] = "stablehlo.all_reduce"(%arg0)
// CHECK:         stablehlo.optimization_barrier {distributed.schedule_wait} %[[R]]
// CHECK:         "stablehlo.all_reduce"(%arg1)
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12, axis_collectives_in_flight = [1]}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>, %z: tensor<4096xf32>) -> tensor<4096xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %q = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.exponential %z : tensor<4096xf32>
  %c = stablehlo.add %r, %q : tensor<4096xf32>
  %d = stablehlo.add %c, %b : tensor<4096xf32>
  return %d : tensor<4096xf32>
}

// -----

// Without a limit on the mesh the timeline's default applies, which keeps
// both all-reduces in flight: neither is waited for before the other issues.
// CHECK-LABEL: func.func @main
// CHECK:         "stablehlo.all_reduce"
// CHECK-NOT:     stablehlo.optimization_barrier
// CHECK:         "stablehlo.all_reduce"
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>, %z: tensor<4096xf32>) -> tensor<4096xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %q = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.exponential %z : tensor<4096xf32>
  %c = stablehlo.add %r, %q : tensor<4096xf32>
  %d = stablehlo.add %c, %b : tensor<4096xf32>
  return %d : tensor<4096xf32>
}

// -----

// A schedule the scorer prices slower than the given order is dropped. Here
// the scheduler waits for the returned all-reduce before it issues the other,
// so the two run one after the other, while in the given order both are in
// flight at once.
// CHECK-LABEL: func.func @main
// CHECK:         "stablehlo.all_reduce"(%arg0) <{channel_handle = #stablehlo.channel_handle<handle = 1,
// CHECK-NOT:     stablehlo.optimization_barrier
// CHECK:         "stablehlo.all_reduce"(%arg0) <{channel_handle = #stablehlo.channel_handle<handle = 2,
// CHECK-NOT:     stablehlo.optimization_barrier
// CHECK:         return
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%y: tensor<4096xf32>) -> (tensor<4096xf32>, tensor<4096xf32>) {
  %r = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.exponential %y : tensor<4096xf32>
  %q = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %c = stablehlo.add %r, %b : tensor<4096xf32>
  return %q, %c : tensor<4096xf32>, tensor<4096xf32>
}

// -----

// One collective in flight per axis, but the two all-reduces are on different
// axes, so both are in flight at once.
// CHECK-LABEL: func.func @main
// CHECK:         "stablehlo.all_reduce"
// CHECK-NOT:     stablehlo.optimization_barrier
// CHECK:         "stablehlo.all_reduce"
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e9], axis_latencies = [1.0e-6, 1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12, axis_collectives_in_flight = [1, 1]}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>, %z: tensor<4096xf32>) -> tensor<4096xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 2], [1, 3]]> : tensor<2x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %q = "stablehlo.all_reduce"(%y) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %b = stablehlo.exponential %z : tensor<4096xf32>
  %c = stablehlo.add %r, %q : tensor<4096xf32>
  %d = stablehlo.add %c, %b : tensor<4096xf32>
  return %d : tensor<4096xf32>
}

// -----

// Without a capacity the all-reduce is issued first, ahead of the chain of
// exponentials, which holds its operand and result through the chain (a peak
// of 64 KiB against 48 KiB as given).
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    stablehlo.negate %arg0
// CHECK-NEXT:    "stablehlo.all_reduce"
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %e1 = stablehlo.exponential %y : tensor<4096xf32>
  %e2 = stablehlo.exponential %e1 : tensor<4096xf32>
  %e3 = stablehlo.add %e1, %e2 : tensor<4096xf32>
  %e4 = stablehlo.exponential %e3 : tensor<4096xf32>
  %a = stablehlo.negate %x : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %c = stablehlo.add %r, %e4 : tensor<4096xf32>
  return %c : tensor<4096xf32>
}

// -----

// The same program on a device whose capacity barely exceeds the entry's
// parameters and result (48 KiB): the limit is the program's own peak as
// given, so the all-reduce is issued only after the chain's add and the extra
// buffers are not held.
// CHECK-LABEL: func.func @main
// CHECK:         stablehlo.add
// CHECK:         stablehlo.negate %arg0
// CHECK-NEXT:    "stablehlo.all_reduce"
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12, device_memory_capacity = 50000}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %e1 = stablehlo.exponential %y : tensor<4096xf32>
  %e2 = stablehlo.exponential %e1 : tensor<4096xf32>
  %e3 = stablehlo.add %e1, %e2 : tensor<4096xf32>
  %e4 = stablehlo.exponential %e3 : tensor<4096xf32>
  %a = stablehlo.negate %x : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %c = stablehlo.add %r, %e4 : tensor<4096xf32>
  return %c : tensor<4096xf32>
}

// -----

// With room beyond the parameters and result for the early issue's 64 KiB
// peak, the all-reduce is issued first, as without a capacity.
// CHECK-LABEL: func.func @main
// CHECK-NEXT:    stablehlo.negate %arg0
// CHECK-NEXT:    "stablehlo.all_reduce"
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12, device_memory_capacity = 120000}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> tensor<4096xf32> {
  %e1 = stablehlo.exponential %y : tensor<4096xf32>
  %e2 = stablehlo.exponential %e1 : tensor<4096xf32>
  %e3 = stablehlo.add %e1, %e2 : tensor<4096xf32>
  %e4 = stablehlo.exponential %e3 : tensor<4096xf32>
  %a = stablehlo.negate %x : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %c = stablehlo.add %r, %e4 : tensor<4096xf32>
  return %c : tensor<4096xf32>
}
