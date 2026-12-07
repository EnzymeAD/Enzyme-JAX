// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program %s -o /dev/null | FileCheck %s

// A dynamic_update_slice that writes in place makes no new buffer in the
// scorer's peak memory: its result is the buffer of the value it updates,
// held until the last reader of either. x and y are 64 f32, 256 bytes; the
// arguments a (256), b (32) and i (4) hold 292. The all-reduce of b starts a
// second region where it is received, and its copy is 32 bytes. a is donated
// to the result, so y is returned in a's buffer.

// x, made in the first region, is updated in place in the second, which
// returns it: the second region holds 292 + x + the all-reduce's copy = 580
// (836 with a copy). Donated, x is returned in a's buffer: 324.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 580,
// CHECK-NEXT:   "peak_donated": 324,
// CHECK-NEXT:   "peak_region": 1,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%a: tensor<64xf32> {tf.aliasing_output = 0 : i32}, %b: tensor<8xf32>, %i: tensor<i32>) -> tensor<64xf32> {
  %x = stablehlo.negate %a : tensor<64xf32>
  %r = "stablehlo.all_reduce"(%b) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<8xf32>) -> tensor<8xf32>
  %y = stablehlo.dynamic_update_slice %x, %r, %i : (tensor<64xf32>, tensor<8xf32>, tensor<i32>) -> tensor<64xf32>
  return %y : tensor<64xf32>
}

// -----

// The add reads x after the update, through y, so the update copies x: the
// second region holds 292 + x + the copy + y (its buffer, read by the add)
// + z = 1092.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 1092,
// CHECK-NEXT:   "peak_donated": 836,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%a: tensor<64xf32> {tf.aliasing_output = 0 : i32}, %b: tensor<8xf32>, %i: tensor<i32>) -> tensor<64xf32> {
  %x = stablehlo.negate %a : tensor<64xf32>
  %r = "stablehlo.all_reduce"(%b) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<8xf32>) -> tensor<8xf32>
  %y = stablehlo.dynamic_update_slice %x, %r, %i : (tensor<64xf32>, tensor<8xf32>, tensor<i32>) -> tensor<64xf32>
  %z = stablehlo.add %y, %x : tensor<64xf32>
  return %z : tensor<64xf32>
}

// -----

// The update writes an argument, which it copies: 292 + the copy + y = 580
// (324 in place).
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 580,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%a: tensor<64xf32> {tf.aliasing_output = 0 : i32}, %b: tensor<8xf32>, %i: tensor<i32>) -> tensor<64xf32> {
  %r = "stablehlo.all_reduce"(%b) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<8xf32>) -> tensor<8xf32>
  %y = stablehlo.dynamic_update_slice %a, %r, %i : (tensor<64xf32>, tensor<8xf32>, tensor<i32>) -> tensor<64xf32>
  return %y : tensor<64xf32>
}

// -----

// One region makes x and updates it in place: x is no buffer of the region
// apart from y, its output, so the region holds 292 + y = 548 (804 with x as
// a buffer of its own).
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "memory": {
// CHECK:        "peak": 548,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%a: tensor<64xf32> {tf.aliasing_output = 0 : i32}, %b: tensor<8xf32>, %i: tensor<i32>) -> tensor<64xf32> {
  %x = stablehlo.negate %a : tensor<64xf32>
  %y = stablehlo.dynamic_update_slice %x, %b, %i : (tensor<64xf32>, tensor<8xf32>, tensor<i32>) -> tensor<64xf32>
  return %y : tensor<64xf32>
}
