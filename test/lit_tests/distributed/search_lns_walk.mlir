// RUN: rm -rf %t.dir && mkdir -p %t.dir
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.dir module-name=walkmod" --verify-each --distributed-search-strategies="strategy=lns search-moves=20 log-progress=true" %s -o /dev/null 2> %t.walk
// RUN: FileCheck %s --check-prefix=WALK < %t.walk
// RUN: test "$(sed -n 's/.* lns: \([0-9]*\) rollouts, .*, \([0-9]*\) plans, \([0-9]*\) walk trials kept,.*/\1 \2 \3/p' %t.walk | awk '{ print ($1 > $2) && ($3 >= 1) }')" = 1
// RUN: awk 1 %t.dir/walkmod-*/Candidates/*/info.json | FileCheck %s --check-prefix=WALK_LOG
// RUN: test "$(awk 1 %t.dir/walkmod-*/Candidates/*/info.json | sed -n 's/.*"binding":\[1\].*"start_rollout_time":\([-+.e0-9]*\),.*"summary":{.*"rollout_time":\([-+.e0-9]*\),.*/\2 \1/p' | awk '{ print $1 < $2 }')" = 1
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns search-moves=20 log-progress=true binding-walk=false" %s -o /dev/null 2> %t.nowalk
// RUN: FileCheck %s --check-prefix=NO_WALK < %t.nowalk
// RUN: test "$(sed -n 's/.* lns: \([0-9]*\) rollouts, .*, \([0-9]*\) plans, \([0-9]*\) walk trials kept,.*/\1 \2 \3/p' %t.nowalk | awk '{ print ($1 == $2) && ($3 == 0) }')" = 1

// The search walks each new plan's binding from its first-fit start. The
// program is one matmul whose contracting axis, of extent 2, is its only
// logical axis, on a 2x2 mesh whose physical axis 0 carries 1 B/ns and axis 1
// 100 B/ns. Two plans are legal: nothing sharded, which starts the search, and
// the axis on a mesh digit, which first-fit binds to the slow mesh digit 0.
// From nothing sharded, a move's child is the sharded plan with probability
// 1/2, so 20 moves meet it with probability 1 - 2^-20. The shell tests check
// only relations between the counters on the progress line:
//  - with the walk, the sharded plan's all-reduce is on the model's critical
//    path and faster on the fast digit, so its walk rolls out a trial there
//    and keeps it: rollouts exceed plans and a walk trial is kept;
//  - with binding-walk=false, each plan is rolled out once, at its start
//    binding: rollouts equal plans and no walk trial is kept.
// WALK: distributed-search-strategies: lns: {{[0-9]+}} rollouts, 20 moves,
// NO_WALK: distributed-search-strategies: lns: {{[0-9]+}} rollouts, 20 moves,

// The sharded plan's candidate log is written for its record binding, the
// fast mesh digit 1 its walk kept, and counts the walk's trial among its
// rollouts; its axis bindings are on the fast physical axis, and its rollout
// time beats its start binding's.
// WALK_LOG: "physical_factors":["!axis.axis_factor<!distributed.physical_comm_axis<2, 1>, 2, 1>"]}],"binding":[1],{{.*}}"rollouts":{{[2-9]|[1-9][0-9]+}},

// Walk trials count toward the budget: with search-rollouts=3 the sharded
// plan's start rollout and its trial use up the search phase's share, so the
// search stops long before the 5000-move cap.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns search-rollouts=3 log-progress=true" %s -o /dev/null 2> %t.budget
// RUN: test "$(sed -n 's/.* lns: [0-9]* rollouts, \([0-9]*\) moves,.*/\1/p' %t.budget)" -lt 5000

// The re-read of a walked plan's record binding hits the part cache and
// agrees with a fresh read.
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9, 1.0e11], device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-search-strategies="strategy=lns search-moves=20 log-progress=true part-cache=check" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=WALK_CACHE_CHECK
// WALK_CACHE_CHECK: distributed-search-strategies: lns: {{[0-9]+}} rollouts,

module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>})
      -> (tensor<1x1xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<1x2xf32>, tensor<2x1xf32>) -> tensor<1x1xf32>
    return %0 : tensor<1x1xf32>
  }
}
