// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program="report=/dev/null graph=-" %s -o /dev/null | FileCheck %s

// distributed-score-exported-program reads replica groups given as
// #stablehlo.replica_group_mesh_axes, as Shardy exports them, as the device
// lists StableHLO expands them to. The checks read the decoded groups from
// the graph's group sets.

// An sdy.mesh symbol on a 2 x 4 mesh: axis "b" alone groups the minor axis,
// "a" alone the major axis, and both cover the mesh. Each list decodes the
// same as its dense table.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "group_sets": [
// CHECK-NEXT:  {"axes":[1],"groups":[{"axes":[1],"devices":[0,1,2,3],{{.*}}},{"axes":[1],"devices":[4,5,6,7],{{.*}}}],"whole_axes":true}
// CHECK-NEXT:  {"axes":[0],"groups":[{"axes":[0],"devices":[0,4],{{.*}}},{{.*}},{"axes":[0],"devices":[3,7],{{.*}}}],"whole_axes":true}
// CHECK-NEXT:  {"axes":[0,1],"groups":[{"axes":[0,1],"devices":[0,1,2,3,4,5,6,7],{{.*}}}],"whole_axes":true}
// CHECK-NEXT:  ],
// CHECK:       "group_set":0,"id":1,{{.*}}"op":"all_reduce"
// CHECK-NEXT:  "group_set":0,"id":2,{{.*}}"op":"all_reduce"
// CHECK-NEXT:  "group_set":1,"id":3,{{.*}}"op":"all_gather"
// CHECK-NEXT:  "group_set":2,"id":4,{{.*}}"op":"all_reduce"
sdy.mesh @logical = <["a"=2, "b"=4]>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e9, 1.0e9], axis_latencies = [1.0e-6, 1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>, %y: tensor<2xf32>) -> (tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>) {
  %a = stablehlo.negate %x : tensor<4xf32>
  %minor = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @logical, axes = [#stablehlo.axis_ref<name = "b">]>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %dense = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1, 2, 3], [4, 5, 6, 7]]> : tensor<2x4xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %major = "stablehlo.all_gather"(%y) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 3, type = 0>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @logical, axes = [#stablehlo.axis_ref<name = "a">]>, use_global_device_ids}> : (tensor<2xf32>) -> tensor<4xf32>
  %both = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 4, type = 0>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @logical, axes = [#stablehlo.axis_ref<name = "a">, #stablehlo.axis_ref<name = "b">]>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  return %minor, %dense, %major, %both : tensor<4xf32>, tensor<4xf32>, tensor<4xf32>, tensor<4xf32>
}

// -----

// An inline mesh with its own device order: the groups list those devices.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "group_sets": [
// CHECK-NEXT:  {"axes":[0,1],"groups":[{"axes":[0,1],"devices":[0,3],{{.*}}},{"axes":[0,1],"devices":[1,2],{{.*}}}],"whole_axes":false}
// CHECK-NEXT:  ],
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e9], axis_latencies = [1.0e-6, 1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %a = stablehlo.negate %x : tensor<4xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = #stablehlo.mesh<axes = [#stablehlo.mesh_axis<name = "x", size = 2>, #stablehlo.mesh_axis<name = "y", size = 2>], device_ids = dense<[0, 3, 1, 2]> : tensor<4xi64>>, axes = [#stablehlo.axis_ref<name = "y">]>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}

// -----

// A sub-axis: "x":(1)2 is the major half of x, so each group pairs devices
// two apart.
// CHECK-LABEL: "schema": "enzymexla.exported-graph/1",
// CHECK:       "group_sets": [
// CHECK-NEXT:  {"axes":[0],"groups":[{"axes":[0],"devices":[0,2],{{.*}}},{"axes":[0],"devices":[1,3],{{.*}}}],"whole_axes":false}
// CHECK-NEXT:  ],
sdy.mesh @logical = <["x"=4]>
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
  %r = "stablehlo.all_reduce"(%x) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = #stablehlo.replica_group_mesh_axes<mesh = @logical, axes = [#stablehlo.axis_ref<name = "x", sub_axis_info = (1)2>]>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  return %r : tensor<4xf32>
}
