// The search's convergence trace: one entry per change of the best plan, on
// log-progress's stderr and in Main/info.json, and one entry per episode
// between restarts in Main/info.json. The fixture is two independent matmuls
// large enough that sharding them beats the nothing-sharded start plan. The
// search restarts after every move that finds no new best, so restart plans
// often become bests too. Which plans become best, and when, depends on the
// random walk, so the checks cover the entries' fields and how they agree
// with the counters, never their values.

// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e12, device_mem_bandwidth = 1.0e12}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=tracemod" --verify-each --distributed-search-strategies="search-rollouts=40 patience=0 search-seed=1 early-stop=off log-progress=true" %s -o %t.out 2> %t.stderr
// RUN: FileCheck %s --check-prefix=LINES < %t.stderr
// RUN: cat %t.dir/tracemod-*/Main/info.json | FileCheck %s --check-prefix=JSON

// The first best is the start plan, met before any move, restart or other
// plan, with no gain. It is significant to the early stop.
// LINES: distributed-search-strategies: lns best 1: start, uid {{[0-9]+}}, time {{[-+.e0-9]+}} ns, significant, after 0 moves, {{[1-9][0-9]*}} rollouts, 1 plans, 0 restarts

// The last best is the answer: its uid is the winner's on the output module.
// RUN: test "$(sed -n 's/.* lns best [0-9]*: [a-z]*, uid \([0-9]*\),.*/\1/p' %t.stderr | tail -n 1)" = "$(sed -n 's/.*distributed.logging_candidate_uid = \([0-9]*\) : i64.*/\1/p' %t.out)"

// Each entry names its source. Each move that found a new best has an entry,
// and a restart has one only when its plan beat the best.
// RUN: test $(grep ' lns best ' %t.stderr | grep -vc ' lns best [0-9]*: \(start\|move\|restart\|finish\), ') -eq 0
// RUN: test $(grep -c ' lns best [0-9]*: move,' %t.stderr) -eq $(sed -n 's/.* lns: .*, \([0-9]*\) new bests,.*/\1/p' %t.stderr)
// RUN: test $(grep -c ' lns best [0-9]*: restart,' %t.stderr) -le $(sed -n 's/.* lns: .*, \([0-9]*\) restarts,.*/\1/p' %t.stderr)

// Without a capacity every plan is feasible here, so each best the search
// found after the start is faster than the one it replaced: its gain is
// positive. The effort at each entry never falls.
// RUN: test "$(grep ' lns best ' %t.stderr | grep -v -e ': start,' -e ': finish,' | grep -vc ', gain ')" = 0
// RUN: test "$(sed -n 's/.* lns best .*, gain \([^,]*\), after .*/\1/p' %t.stderr | awk '$1 <= 0 { bad = 1 } END { print bad + 0 }')" = 0
// RUN: test "$(sed -n 's/.* lns best .* after \([0-9]*\) moves, \([0-9]*\) rollouts, \([0-9]*\) plans, \([0-9]*\) restarts/\1 \2 \3 \4/p' %t.stderr | awk 'NR > 1 && ($1 < m || $2 < r || $3 < p || $4 < s) { bad = 1 } { m = $1; r = $2; p = $3; s = $4 } END { print bad + 0 }')" = 0

// Main/info.json holds the same entries, each with its effort, including the
// CPU and elapsed seconds and, under the default unit-plans=sparse, the keys
// the sparse archives hold.
// RUN: test $(grep -o '"source":' %t.dir/tracemod-*/Main/info.json | wc -l) -eq $(grep -c ' lns best ' %t.stderr)
// JSON: "best_trace":[{"answers":{{[0-9]+}},"cpu_seconds":{{[-+.e0-9]+}},"elapsed_seconds":{{[-+.e0-9]+}},"gain":null,"moves":0,"peak_resident_bytes":{{[0-9]+|null}},"plans":1,"restarts":0,"rollouts":{{[1-9][0-9]*}},"significant":true,"source":"start","time":{{[-+.e0-9]+}},"uid":{{[0-9]+}}}

// Every restart ends an episode, and the last episode, alone, ends at the
// budget (the early stop is off).
// RUN: test $(grep -o '"ended_by":"restart"' %t.dir/tracemod-*/Main/info.json | wc -l) -eq $(sed -n 's/.* lns: .*, \([0-9]*\) restarts,.*/\1/p' %t.stderr)
// RUN: grep -q '"ended_by":"budget","moves":[0-9]*,"rollouts":[0-9]*,"time":[-+.e0-9]*,"uid":[0-9]*}\],' %t.dir/tracemod-*/Main/info.json
// RUN: test $(grep -o '"ended_by":"budget"' %t.dir/tracemod-*/Main/info.json | wc -l) -eq 1
// JSON-SAME: "episodes":[{"best_moves":{{[0-9]+}},"ended_by":"{{restart|budget}}","moves":{{[0-9]+}},"rollouts":{{[1-9][0-9]*}},"time":{{[-+.e0-9]+}},"uid":{{[0-9]+}}}

// When finalists are judged, the trace ends at the answer as judged, with no
// gain, since a judged time isn't comparable with the search's.
// RUN: rm -rf %t.judged && mkdir -p %t.judged
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e12, device_mem_bandwidth = 1.0e12}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.judged module-name=judgedmod" --verify-each --distributed-search-strategies="search-rollouts=10 chunks=winner unit-plans=fixed log-progress=true" %s -o %t.judged.out 2> %t.judged.stderr
// RUN: grep ' lns best ' %t.judged.stderr | tail -n 1 | FileCheck %s --check-prefix=JUDGED
// RUN: test "$(sed -n 's/.* lns best [0-9]*: finish, uid \([0-9]*\),.*/\1/p' %t.judged.stderr)" = "$(sed -n 's/.*distributed.logging_candidate_uid = \([0-9]*\) : i64.*/\1/p' %t.judged.out)"
// JUDGED: lns best {{[0-9]+}}: finish, uid {{[0-9]+}}, time {{[-+.e0-9]+}} ns, after

// Under unit-plans=fixed there are no sparse archives.
// RUN: rm -rf %t.fixed && mkdir -p %t.fixed
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e12, device_mem_bandwidth = 1.0e12}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.fixed module-name=fixedmod" --verify-each --distributed-search-strategies="search-rollouts=10 unit-plans=fixed" %s -o /dev/null
// RUN: cat %t.fixed/fixedmod-*/Main/info.json | FileCheck %s --check-prefix=FIXED
// FIXED: "best_trace":[{"answers":null,

// Under a memory capacity each entry gives its plan's overflow. The capacity
// holds every plan here.
// RUN: rm -rf %t.capacity && mkdir -p %t.capacity
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e12, device_mem_bandwidth = 1.0e12}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.capacity module-name=capacitymod" --verify-each --distributed-search-strategies="search-rollouts=10 memory-capacity=1000000000 log-progress=true" %s -o /dev/null 2> %t.capacity.stderr
// RUN: FileCheck %s --check-prefix=CAPACITY < %t.capacity.stderr
// RUN: cat %t.capacity/capacitymod-*/Main/info.json | FileCheck %s --check-prefix=CAPACITY_JSON
// CAPACITY: distributed-search-strategies: lns best 1: start, uid {{[0-9]+}}, time {{[-+.e0-9]+}} ns, overflow 0 B, significant, after 0 moves,
// CAPACITY_JSON: "best_trace":[{"answers":{{[0-9]+}},"cpu_seconds":{{[-+.e0-9]+}},"elapsed_seconds":{{[-+.e0-9]+}},"gain":null,"moves":0,"overflow":0,
// CAPACITY_JSON-SAME: "episodes":[{"best_moves":{{[0-9]+}},"ended_by":"{{restart|budget}}","moves":{{[0-9]+}},"overflow":0,

module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<256x512xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>},
      %arg1: tensor<512x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %arg2: tensor<256x512xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}]>},
      %arg3: tensor<512x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {"x"}]>})
      -> (tensor<256x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<256x256xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<256x512xf32>, tensor<512x256xf32>) -> tensor<256x256xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<256x512xf32>, tensor<512x256xf32>) -> tensor<256x256xf32>
    return %0, %1 : tensor<256x256xf32>, tensor<256x256xf32>
  }
}
