// RUN: rm -rf %t.logs
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7, 1.0e7], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.logs module-name=chunkmod" --distributed-search-strategies="chunks=search search-rollouts=40 unit-plans=fixed" %s -o /dev/null
// RUN: cat %t.logs/chunkmod-*/Main/info.json | FileCheck %s --check-prefix=INFO
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7, 1.0e7], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.logs module-name=chunkoff" --distributed-search-strategies="chunks=off search-rollouts=40 unit-plans=fixed" %s -o /dev/null
// RUN: cat %t.logs/chunkoff-*/Main/info.json | FileCheck %s --check-prefix=OFF
// RUN: not enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e9, device_mem_bandwidth = 1.0e9, axis_bandwidths = [1.0e7, 1.0e7], overlap = \"emit\"}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="chunks=search part-cache=check force-part-key-fault=carries search-rollouts=40 unit-plans=fixed binding-start=first-fit" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=STALE
// RUN: not enzymexlamlir-opt --distributed-search-strategies="chunks=search force-part-key-fault=carries" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=UNCHECKED

// The plan search under chunks=search, on a mesh whose backend overlaps the
// chunks the program emits and whose links move 10 bytes per microsecond, so
// the all-reduce after the reduce stalls the multiply. Which plan wins and
// which runs it takes are the search's; these cases check what it reports and
// how its carry cache is checked.

// The info log reports chunking's queries, the stalls found insignificant,
// the runs left out as unwritable, the chunk-price study, the stalls the
// estimates served by where their collective sits, and the answer's stalls
// before and after its runs, each with their waits on resources. Its CPU
// comes in six parts, with the logging-only survey apart.
// INFO: "chunks":{"cache_hits":{{[0-9]+}},"insignificant_stalls":{{[0-9]+}},"prices":{"cached_modules":{{[0-9]+}},"legal_counts":{{{.*}}},"memory_passes":{{{.*}}},"negative_widths":{{[0-9]+}},"pairs":{{[0-9]+}},"refused_at_count":{{[0-9]+}},"widths":[{{.*}}]},"queries":{{[0-9]+}},"unit_layouts":{{[0-9]+}},"units":
// INFO-SAME: {"inside_unit":{"counts":{{{[^}]*}}},"gain":{{[0-9.e+-]+}},"recoverable":{{[0-9.e+-]+}},"stalls":{{[0-9]+}}},"outside":{"counts":{{{[^}]*}}},"gain":{{[0-9.e+-]+}},"recoverable":{{[0-9.e+-]+}},"stalls":{{[0-9]+}}},"sparse_end":{"all_recoverable":{{[0-9.e+-]+}},"all_stalls":{{[0-9]+}},"counts":{{{[^}]*}}},"gain":{{[0-9.e+-]+}},"recoverable":{{[0-9.e+-]+}},"stalls":{{[0-9]+}}},"wait_on_resources":{"by_kind":{{{.*}}},"hold_walks_capped":{{[0-9]+}}}},"unwritable_runs":{{[0-9]+}},"winner":
// INFO-SAME: {"judged":{{[0-9.e+-]+}},"largest_stall_after":{{[0-9.e+-]+}},"largest_stall_before":{{[0-9.e+-]+}},"plain_best_t_sim":{{[0-9.e+-]+}},"plain_best_won":{{true|false}},"runs":{{[0-9]+}},"served_stall_seconds":{{[0-9.e+-]+}},"stall_seconds":{{[0-9.e+-]+}},"t_sim":{{[0-9.e+-]+}},"wait_on_resources":{"by_kind":{{{.*}}},"hold_walks_capped":{{[0-9]+}}}}}
// INFO: "cpu_seconds":{{{.*}}"chunks":{"carries":{{[0-9.e+-]+}},"choice":{{[0-9.e+-]+}},"credit":{{[0-9.e+-]+}},"judge":{{[0-9.e+-]+}},"logging":{{[0-9.e+-]+}},"model":{{[0-9.e+-]+}},"queries":{{[0-9.e+-]+}},"stalls":{{[0-9.e+-]+}},"total":{{[0-9.e+-]+}}}

// Under chunks=off the info log has no chunk entries.
// OFF: "lns":
// OFF-NOT: "chunks"

// Under the debug-only carries fault a carry is reused from another
// placement of its op, and part-cache=check's fresh read catches it. The
// candidate then fails with the search's usual note.
// STALE: error: distributed-search-strategies: part-cache=check: the cached carries of the op at {{.*}} differ from a fresh read
// STALE: error: distributed-search-strategies: lns candidate {{[0-9]+}} failed

// The carries fault needs part-cache=check and chunks=search.
// UNCHECKED: error: distributed-search-strategies: force-part-key-fault=carries is unchecked: it needs part-cache=check and chunks=search
func.func @main(%a: tensor<64x512xf32>, %b: tensor<64xf32>) -> tensor<64xf32> {
  %zero = stablehlo.constant dense<0.0> : tensor<f32>
  %e = stablehlo.exponential %a : tensor<64x512xf32>
  %0 = stablehlo.reduce(%e init: %zero) applies stablehlo.add across dimensions = [1] : (tensor<64x512xf32>, tensor<f32>) -> tensor<64xf32>
  %1 = stablehlo.multiply %0, %b : tensor<64xf32>
  %2 = stablehlo.sine %1 : tensor<64xf32>
  return %2 : tensor<64xf32>
}
