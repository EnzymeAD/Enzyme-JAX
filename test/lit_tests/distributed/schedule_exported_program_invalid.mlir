// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics --distributed-schedule-exported-program=schedule=identity %s
// RUN: not enzymexlamlir-opt --split-input-file --distributed-schedule-exported-program=schedule=bogus %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=MODE
// RUN: not enzymexlamlir-opt --split-input-file --distributed-schedule-exported-program="schedule=identity refine-rounds=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=REFINE
// RUN: not enzymexlamlir-opt --split-input-file --distributed-schedule-exported-program="schedule=sync depth-memory-reduction=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DEPTH

// An unknown schedule is rejected before anything else.
// MODE: error: unknown schedule 'bogus'

// Options of the latency-hiding scheduler are rejected with another schedule.
// REFINE: error: refine-rounds applies only to schedule=latency-hiding, not identity
// DEPTH: error: depth-memory-reduction applies only to schedule=latency-hiding, not sync

// A module without a physical mesh can't be priced, so it isn't scheduled.
// expected-error @below {{expected exactly one distributed physical mesh in module, found 0}}
module {
  func.func @main(%x: tensor<4096xf32>) -> tensor<4096xf32> {
    %a = stablehlo.negate %x : tensor<4096xf32>
    return %a : tensor<4096xf32>
  }
}

// -----

// The scorer's own diagnostics run first: a program it can't price isn't
// scheduled.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<i64>) -> tensor<i64> {
  // expected-error @below {{exported-program scoring can't price stablehlo.while}}
  %r = stablehlo.while(%i = %x) : tensor<i64>
  cond {
    %c = stablehlo.compare LT, %i, %i : (tensor<i64>, tensor<i64>) -> tensor<i1>
    stablehlo.return %c : tensor<i1>
  } do {
    stablehlo.return %i : tensor<i64>
  }
  return %r : tensor<i64>
}

// -----

// A program XLA's exporter rejects is reported on the entry.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

// expected-error-re @below {{can't convert the program to HLO: {{.*}}'arith.addf' op unsupported op for export to XLA}}
func.func @main(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = arith.addf %x, %x : tensor<4096xf32>
  return %a : tensor<4096xf32>
}

// -----

// Send and recv are not scheduled.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %t = stablehlo.after_all : !stablehlo.token
  // expected-error @below {{distributed-schedule-exported-program doesn't support stablehlo.send}}
  %s = "stablehlo.send"(%x, %t) {channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>, is_host_transfer = false} : (tensor<4096xf32>, !stablehlo.token) -> !stablehlo.token
  // expected-error @below {{distributed-schedule-exported-program doesn't support stablehlo.recv}}
  %r:2 = "stablehlo.recv"(%s) {channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>, is_host_transfer = false} : (!stablehlo.token) -> (tensor<4096xf32>, !stablehlo.token)
  return %r#0 : tensor<4096xf32>
}

// -----

// A composite in the entry is not scheduled: its instruction would carry no
// tag.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func private @decomposition(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  %a = stablehlo.negate %x : tensor<4096xf32>
  return %a : tensor<4096xf32>
}

func.func @main(%x: tensor<4096xf32>) -> tensor<4096xf32> {
  // expected-error @below {{distributed-schedule-exported-program doesn't support stablehlo.composite}}
  %a = stablehlo.composite "test.op" %x {decomposition = @decomposition} : (tensor<4096xf32>) -> tensor<4096xf32>
  return %a : tensor<4096xf32>
}

// -----

// A case on partition_id whose index the scorer can't evaluate per device is
// not scheduled.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %k: tensor<i32>) -> tensor<4096xf32> {
  %p = stablehlo.partition_id : tensor<ui32>
  %pi = stablehlo.convert %p : (tensor<ui32>) -> tensor<i32>
  %i = stablehlo.add %pi, %k : tensor<i32>
  // expected-error @below {{exported-program scoring can't price stablehlo.case on partition_id: its index can't be evaluated per device from partition_id and constants}}
  %a = "stablehlo.case"(%i) ({
    %n = stablehlo.negate %x : tensor<4096xf32>
    stablehlo.return %n : tensor<4096xf32>
  }, {
    stablehlo.return %x : tensor<4096xf32>
  }) : (tensor<i32>) -> tensor<4096xf32>
  return %a : tensor<4096xf32>
}

// -----

// A case on data is not scheduled: its branch is not known statically.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %k: tensor<i32>) -> tensor<4096xf32> {
  // expected-error @below {{exported-program scoring can't price stablehlo.case on data}}
  %a = "stablehlo.case"(%k) ({
    %n = stablehlo.negate %x : tensor<4096xf32>
    stablehlo.return %n : tensor<4096xf32>
  }, {
    stablehlo.return %x : tensor<4096xf32>
  }) : (tensor<i32>) -> tensor<4096xf32>
  return %a : tensor<4096xf32>
}

// -----

// A case on partition_id is resolved per device, but its result has a
// non-static shape.
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<?xf32>) -> tensor<?xf32> {
  %table = stablehlo.constant dense<[[0], [1]]> : tensor<2x1xi32>
  %zero = stablehlo.constant dense<0> : tensor<i32>
  %p = stablehlo.partition_id : tensor<ui32>
  %pi = stablehlo.convert %p : (tensor<ui32>) -> tensor<i32>
  %row = stablehlo.dynamic_slice %table, %pi, %zero, sizes = [1, 1] : (tensor<2x1xi32>, tensor<i32>, tensor<i32>) -> tensor<1x1xi32>
  %i = stablehlo.reshape %row : (tensor<1x1xi32>) -> tensor<i32>
  // expected-error @below {{exported-program scoring can't price non-static shapes}}
  %a = "stablehlo.case"(%i) ({
    stablehlo.return %x : tensor<?xf32>
  }, {
    stablehlo.return %x : tensor<?xf32>
  }) : (tensor<i32>) -> tensor<?xf32>
  return %a : tensor<?xf32>
}
