// RUN: enzymexlamlir-opt --split-input-file --distributed-score-exported-program %s -o /dev/null | FileCheck %s

// The scorer prices a dynamic_update_slice of a region's input in place when
// no op after it in the whole entry reads the original (updatesInPlace on the
// entry): the region's module marks that parameter overwritable. x is 64 f32,
// 256 bytes; the update is 8 f32, 32 bytes. The all-reduce of b starts a
// second region where it is received, so x enters that region as an input.
// In place the update moves 2 * 32 = 64 bytes; as a copy, operand + update +
// index + result = 256 + 32 + 4 + 256 = 548.

// Nothing reads x after the update: in place.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "compute_by_class": {
// CHECK:        "movement": {
// CHECK-NEXT:     "bytes": 64,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%a: tensor<64xf32>, %b: tensor<8xf32>, %i: tensor<i32>) -> tensor<64xf32> {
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

// The add reads x after the update, through y, so the update copies x.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "compute_by_class": {
// CHECK:        "movement": {
// CHECK-NEXT:     "bytes": 548,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%a: tensor<64xf32>, %b: tensor<8xf32>, %i: tensor<i32>) -> tensor<64xf32> {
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

// The update writes the entry's argument, which is not donated: it copies.
// CHECK-LABEL: {{^[{]$}}
// CHECK:      "compute_by_class": {
// CHECK:        "movement": {
// CHECK-NEXT:     "bytes": 548,
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]

func.func @main(%a: tensor<64xf32>, %b: tensor<8xf32>, %i: tensor<i32>) -> tensor<64xf32> {
  %r = "stablehlo.all_reduce"(%b) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<8xf32>) -> tensor<8xf32>
  %y = stablehlo.dynamic_update_slice %a, %r, %i : (tensor<64xf32>, tensor<8xf32>, tensor<i32>) -> tensor<64xf32>
  return %y : tensor<64xf32>
}
