// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s
// A roundtrip is only complete if the printed form parses back.
// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | enzymexlamlir-opt --split-input-file | FileCheck %s

// The cost metadata is optional and roundtrips when present.
module {
  // CHECK: distributed.PhysicalMesh @mesh0 device_target "gpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [9.000000e+11, 5.000000e+10], axis_latencies = [1.000000e-03, 5.000000e-03], device_flops = 1.000000e+15 : f64, device_mem_bandwidth = 3.000000e+12 : f64, launch_latency = 2.000000e-05 : f64}
  distributed.PhysicalMesh @mesh0 device_target "gpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [9.0e11, 5.0e10], axis_latencies = [1.0e-3, 5.0e-3], device_flops = 1.0e15, device_mem_bandwidth = 3.0e12, launch_latency = 2.0e-5}
}

// -----

module {
  // CHECK: distributed.PhysicalMesh @bare device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
  distributed.PhysicalMesh @bare device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>]
}

// -----

module {
  // expected-error @+1 {{requires axis_bandwidths to have one entry per axis (2), got 1}}
  distributed.PhysicalMesh @m device_target "gpu" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [9.0e11]}
}

// -----

module {
  // expected-error @+1 {{requires axis_bandwidths[0] to be positive and finite}}
  distributed.PhysicalMesh @m device_target "gpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [0.0e0]}
}

// -----

module {
  // expected-error @+1 {{requires axis_latencies[0] to be non-negative and finite}}
  distributed.PhysicalMesh @m device_target "gpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_latencies = [-1.0e-6]}
}

// -----

module {
  // expected-error @+1 {{requires device_flops to be positive and finite}}
  distributed.PhysicalMesh @m device_target "gpu" axes [!distributed.physical_comm_axis<2, 1>] {device_flops = 0.0e0}
}

// -----

module {
  // expected-error @+1 {{requires launch_latency to be non-negative and finite}}
  distributed.PhysicalMesh @m device_target "gpu" axes [!distributed.physical_comm_axis<2, 1>] {launch_latency = -1.0e0}
}

// -----

module {
  // expected-error @+1 {{requires device_mem_bandwidth to be positive and finite}}
  distributed.PhysicalMesh @m device_target "gpu" axes [!distributed.physical_comm_axis<2, 1>] {device_mem_bandwidth = 0.0e0}
}

// -----

// The collectives in flight per axis roundtrip, 0 standing for no limit.
module {
  // CHECK: distributed.PhysicalMesh @in_flight device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_collectives_in_flight = [2, 0]}
  distributed.PhysicalMesh @in_flight device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_collectives_in_flight = [2, 0]}
}

// -----

module {
  // expected-error @+1 {{requires axis_collectives_in_flight to have one entry per axis (2), got 1}}
  distributed.PhysicalMesh @m device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_collectives_in_flight = [2]}
}

// -----

module {
  // expected-error @+1 {{requires axis_collectives_in_flight[0] to be non-negative}}
  distributed.PhysicalMesh @m device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_collectives_in_flight = [-1]}
}

// -----

// The device memory capacity, in bytes, roundtrips.
module {
  // CHECK: distributed.PhysicalMesh @capacity device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_memory_capacity = 1048576 : i64}
  distributed.PhysicalMesh @capacity device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {device_memory_capacity = 1048576}
}

// -----

module {
  // expected-error @+1 {{requires device_memory_capacity to be positive}}
  distributed.PhysicalMesh @m device_target "gpu" axes [!distributed.physical_comm_axis<2, 1>] {device_memory_capacity = 0}
}

// -----

module {
  // expected-error @+1 {{requires device_memory_capacity to be positive}}
  distributed.PhysicalMesh @m device_target "gpu" axes [!distributed.physical_comm_axis<2, 1>] {device_memory_capacity = -1}
}

// -----

// The backend's overlap roundtrips.
module {
  // CHECK: distributed.PhysicalMesh @overlap device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {overlap = "emit"}
  distributed.PhysicalMesh @overlap device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {overlap = "emit"}
}

// -----

module {
  // expected-error @+1 {{requires overlap to be none, emit or backend, got 'sometimes'}}
  distributed.PhysicalMesh @m device_target "gpu" axes [!distributed.physical_comm_axis<2, 1>] {overlap = "sometimes"}
}

// -----

// The topology per axis roundtrips.
module {
  // CHECK: distributed.PhysicalMesh @topologies device_target "cpu" axes [!distributed.physical_comm_axis<4, 6>, !distributed.physical_comm_axis<3, 2>, !distributed.physical_comm_axis<2, 1>] {axis_topologies = ["ring", "line", "switch"]}
  distributed.PhysicalMesh @topologies device_target "cpu" axes [!distributed.physical_comm_axis<4, 6>, !distributed.physical_comm_axis<3, 2>, !distributed.physical_comm_axis<2, 1>] {axis_topologies = ["ring", "line", "switch"]}
}

// -----

module {
  // expected-error @+1 {{requires axis_topologies to have one entry per axis (2), got 1}}
  distributed.PhysicalMesh @m device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_topologies = ["ring"]}
}

// -----

module {
  // expected-error @+1 {{requires axis_topologies[1] to be switch, ring or line, got 'torus'}}
  distributed.PhysicalMesh @m device_target "cpu" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_topologies = ["ring", "torus"]}
}

// -----

// The collective group rule roundtrips, with or without its keys.
module {
  // CHECK: distributed.PhysicalMesh @groups device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {linked_pairs = false, multi_axis_groups = true}}
  distributed.PhysicalMesh @groups device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {linked_pairs = false, multi_axis_groups = true}}
  // CHECK: distributed.PhysicalMesh @default_groups device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {}}
  distributed.PhysicalMesh @default_groups device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {}}
}

// -----

module {
  // expected-error @+1 {{requires collective_groups to have only the keys linked_pairs, wraparound_pairs, multi_axis_groups and linked_permutes, got 'diagonal_pairs'}}
  distributed.PhysicalMesh @m device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {diagonal_pairs = true}}
}

// -----

module {
  // expected-error @+1 {{requires collective_groups to map linked_pairs to a boolean}}
  distributed.PhysicalMesh @m device_target "cpu" axes [!distributed.physical_comm_axis<4, 1>] {axis_topologies = ["ring"], collective_groups = {linked_pairs = 1 : i64}}
}
