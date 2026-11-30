// RUN: enzymexlamlir-opt --distributed-score-exported-program --distributed-schedule-exported-program=schedule=identity --distributed-score-exported-program %s -o /dev/null | FileCheck %s --check-prefix=IDENTITY
// RUN: enzymexlamlir-opt --distributed-schedule-exported-program=schedule=sync --distributed-score-exported-program %s -o /dev/null | FileCheck %s --check-prefix=SYNC

// The schedule pass followed by the scorer, on a program whose all-reduce
// overlaps the exponential written between it and its reader, and whose
// all-gather is read only by the return.

// Under schedule=identity the scorer reports what it reports on the program
// as given: the first report's times and memory peak recur in the second.
// IDENTITY:      "peak": [[PEAK:[0-9.e+]+]],
// IDENTITY:      "time": {
// IDENTITY-NEXT:   "overlap": [[OVERLAP:[0-9.e-]+]],
// IDENTITY-NEXT:   "serial": [[SERIAL:[0-9.e-]+]]
// IDENTITY:      "peak": [[PEAK]],
// IDENTITY:      "time": {
// IDENTITY-NEXT:   "overlap": [[OVERLAP]],
// IDENTITY-NEXT:   "serial": [[SERIAL]]

// Under schedule=sync every collective is waited for where it is issued, so
// nothing overlaps: the barriers survive the scorer's own preparation and
// overlap equals serial.
// SYNC:      "time": {
// SYNC-NEXT:   "overlap": [[TIME:[0-9.e-]+]],
// SYNC-NEXT:   "serial": [[TIME]]

distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e12}

func.func @main(%x: tensor<4096xf32>, %y: tensor<4096xf32>) -> (tensor<4096xf32>, tensor<8192xf32>) {
  %a = stablehlo.negate %x : tensor<4096xf32>
  %r = "stablehlo.all_reduce"(%a) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4096xf32>) -> tensor<4096xf32>
  %g = "stablehlo.all_gather"(%y) <{all_gather_dim = 0 : i64, channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> : (tensor<4096xf32>) -> tensor<8192xf32>
  %b = stablehlo.exponential %y : tensor<4096xf32>
  %c = stablehlo.add %r, %b : tensor<4096xf32>
  return %c, %g : tensor<4096xf32>, tensor<8192xf32>
}
