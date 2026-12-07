// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 4>, !distributed.physical_comm_axis<4, 1>] {axis_bandwidths = [1.0e10, 2.0e10], axis_latencies = [1.0e-6, 2.0e-6], axis_collectives_in_flight = [1, 0], launch_latency = 5.0e-6, device_flops = 1.0e15, device_mem_bandwidth = 1.0e12}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ANNOTATED
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true vector-width=8 event-memory-factor=0" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DEFAULTS
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e10, 3.0e10], axis_latencies = [1.0e-6, 2.0e-6]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=EVEN
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<1, 1>]"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNIT
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_memory_capacity = 1048576}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CAPACITY
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>] {device_memory_capacity = 1048576}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true memory-capacity=4096" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=CAPACITY_OPTION
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>] {axis_topologies = [\"ring\", \"switch\"]}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RING
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 2>, !distributed.physical_comm_axis<2, 1>] {axis_topologies = [\"ring\", \"switch\"], collective_groups = {}}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="machine=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=RING_GROUPS

// The plan search's machine, read from the physical mesh, for a matmul. Each
// RUN line is one case, named by its check prefix.

// machine_annotated: a 2x4 mesh's attributes in SI units become one link per
// physical axis in B/ns and ns, with its count of collectives in flight (0 for
// no limit). The 4-way axis's two mesh digits share its
// link. The median link is over the three mesh digits (20 B/ns, 2000 ns); a
// median over the two axes would give 15 B/ns, 1500 ns.
// ANNOTATED: remark: machine
// ANNOTATED-NEXT: link 0: bandwidth 10 B/ns round latency 1000 ns in flight 1{{$}}
// ANNOTATED-NEXT: link 1: bandwidth 20 B/ns round latency 2000 ns in flight unbounded{{$}}
// ANNOTATED-NEXT: memory: bandwidth 1000 B/ns event factor 2
// ANNOTATED-NEXT: device: flops 1e+06 per ns launch latency 5000 ns vector width 1024 capacity none
// ANNOTATED-NEXT: mesh digit 0: link 0 level 0 shared []
// ANNOTATED-NEXT: mesh digit 1: link 1 level 1 shared []
// ANNOTATED-NEXT: mesh digit 2: link 1 level 1 shared []
// ANNOTATED-NEXT: median link: bandwidth 20 B/ns round latency 2000 ns

// machine_defaults: an unannotated 2x2 mesh takes the cost model's defaults,
// and the options are passed through as given.
// DEFAULTS: remark: machine
// DEFAULTS-NEXT: link 0: bandwidth 50 B/ns round latency 1000 ns in flight 2{{$}}
// DEFAULTS-NEXT: link 1: bandwidth 50 B/ns round latency 1000 ns in flight 2{{$}}
// DEFAULTS-NEXT: memory: bandwidth 3000 B/ns event factor 0
// DEFAULTS-NEXT: device: flops 100000 per ns launch latency 5000 ns vector width 8 capacity none
// DEFAULTS-NEXT: mesh digit 0: link 0 level 0 shared []
// DEFAULTS-NEXT: mesh digit 1: link 1 level 1 shared []
// DEFAULTS-NEXT: median link: bandwidth 50 B/ns round latency 1000 ns

// machine_even_median: on a 2x2 mesh the median of the two mesh digits'
// links is the mean of the middle two, 20 B/ns and 1500 ns.
// EVEN: remark: machine
// EVEN: median link: bandwidth 20 B/ns round latency 1500 ns

// machine_no_mesh_digits: a mesh whose axes all have extent 1 has no mesh
// digits and so no median link.
// UNIT: remark: machine
// UNIT-NEXT: link 0: bandwidth 50 B/ns round latency 1000 ns
// UNIT-NOT: mesh digit
// UNIT-NOT: median link

// machine_capacity: the mesh's device_memory_capacity is the machine's
// capacity in bytes.
// CAPACITY: remark: machine
// CAPACITY: device: {{.*}} capacity 1048576{{$}}

// machine_capacity_option: memory-capacity replaces the mesh's capacity.
// CAPACITY_OPTION: remark: machine
// CAPACITY_OPTION: device: {{.*}} capacity 4096{{$}}

// machine_ring: on [ring<4>, switch<2>] each ring digit has its lone-step
// link, an all-gather's on that digit alone. Digit 0 (stride 2) closes a pair
// round the ring, so each step crosses two links: half the port and two
// rounds' latency. Digit 1 (stride 1) is an open pair, its traffic one way
// on one link: half the port, one round. The switch digit's is its port, so
// its line names none. The median is over the three lone-step links.
// RING: remark: machine
// RING: mesh digit 0: link 0 level 0 shared [] lone step: bandwidth 25 B/ns round latency 2000 ns{{$}}
// RING-NEXT: mesh digit 1: link 0 level 0 shared [] lone step: bandwidth 25 B/ns round latency 1000 ns{{$}}
// RING-NEXT: mesh digit 2: link 1 level 1 shared []{{$}}
// RING-NEXT: median link: bandwidth 25 B/ns round latency 1000 ns

// machine_ring_enclosing_group: with collective_groups the runtime does not
// run the stride-2 pair, so its all-gather is the whole ring's, keeping the
// device's own pair: each port carries three shards where a switch's would
// carry one, a third of the port, in two rounds. The stride-1 pair is run as
// it is.
// RING_GROUPS: remark: machine
// RING_GROUPS: mesh digit 0: {{.*}} lone step: bandwidth 16.6667 B/ns round latency 2000 ns{{$}}
// RING_GROUPS-NEXT: mesh digit 1: {{.*}} lone step: bandwidth 25 B/ns round latency 1000 ns{{$}}
func.func @main(%a: tensor<2x16xf32>, %b: tensor<16x32xf32>) -> tensor<2x32xf32> {
  %0 = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<2x16xf32>, tensor<16x32xf32>) -> tensor<2x32xf32>
  return %0 : tensor<2x32xf32>
}
