// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1,4 binding=0 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=ONE-LINK
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e15, device_mem_bandwidth = 1.0e18}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --verify-each --distributed-print-plan-digits="plan=1;4 binding=0,1 rollout=true" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=TWO-LINKS

// The rollout of two independent matmuls whose all-reduces each move a 4 MiB
// replicated result, on a 2x2 mesh. Logical axes 1 and 4 are the two
// dot_generals' contracting axes. Each RUN line is one case, named by its check
// prefix. On the default links each all-reduce is one recursive-doubling
// round: 6000 ns of latency, then 4194304 B over 50 B/ns, 83886.08 ns. Each
// kernel takes 2 x 1024 x 1024 flop at 1e6 flop/ns, 2.097 ns. Memory carries
// 1e9 B/ns, so the all-reduces' memory traffic (2 x 4 MiB) takes under 0.01 ns
// and the cases show link sharing alone. The sum of parts is
// 2 x (6000 + 83886) + 2 x 2.097 = 179776 ns in both.

// rollout_contend_one_link: both axes in one group on mesh digit 0, so both
// all-reduces use physical axis 0's link. The first starts at 2.097 ns, the
// second at 4.194; from the first's latency ending at 6002.097 the link is
// busy until both have moved 2 x 4194304 B, at
// 2.097 + 6000 + 2 x 83886.08 = 173774.26 ns.
// The critical-path model is blind to the sharing: it times each all-reduce
// alone on the link, so the second ends at 4.194 + 6000 + 83886.08 =
// 89890.27 ns, below the rollout. The model's critical path is the two
// kernels, the second all-reduce (event 3) and `end`, not the first
// all-reduce (event 2).
// The rollout gives `end`'s delay to the all-reduces it waits on: equally
// while both are in flight, (173772.16 - 4.194) / 2 = 86883.98 ns each, and
// the 2.097 ns that event 3 runs on alone to event 3 (86886.08 ns in all).
// These are the exposed times, and the time is the kernels' 4.194 ns alone
// plus the delay.
// `end` last waited on event 3 alone, so the rollout's critical path runs
// through it and its supplier, kernel 1, and leaves event 2 off.
// Each all-reduce sums over its contracting axis, so event 2 is owned by axis
// 1 and event 3 by axis 4, both in group 0, whole. `end`'s delay by owner is
// then its slices by event: [1@0:86884 4@0:86886], summing to its delay.
// ONE-LINK: remark: rollout time 173774 ns, sum of parts 179776 ns
// ONE-LINK-NEXT: model time 89890 ns critical [0 1 3 4]
// ONE-LINK: op 4: step 4 start 173774 finish 173774 delay 173770
// ONE-LINK-SAME: slices [2: 86884 3: 86886] delays [1@0:86884 4@0:86886]{{$}}
// ONE-LINK-NEXT: event 2: start 2 finish 173772 exposed 86884
// ONE-LINK-SAME: owners [1@0:1.00]{{$}}
// ONE-LINK-NEXT: event 3: start 4 finish 173774 exposed 86886
// ONE-LINK-SAME: owners [4@0:1.00]{{$}}
// ONE-LINK-NEXT: rollout critical [0 1 3 4]

// rollout_overlap_large_two_links: each axis on a mesh digit of its own
// physical axis. The two all-reduces overlap fully on separate links, and the
// second ends at 4.194 + 6000 + 83886.08 = 89890.27 ns. Nothing shares a link,
// so the critical-path model equals the rollout. Axis 4 is in group 1 here,
// so its share of `end`'s delay is named 4@1.
// TWO-LINKS: remark: rollout time 89890 ns, sum of parts 179776 ns
// TWO-LINKS-NEXT: model time 89890 ns
// TWO-LINKS: op 4: step 4 start 89890 finish 89890 delay 89886
// TWO-LINKS-SAME: delays [1@0:44942 4@1:44944]{{$}}
module {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<1024x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}]>},
      %arg1: tensor<2x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {}]>},
      %arg2: tensor<1024x2xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"y"}]>},
      %arg3: tensor<2x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"y"}, {}]>})
      -> (tensor<1024x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>},
          tensor<1024x1024xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {}]>}) {
    %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] :
      (tensor<1024x2xf32>, tensor<2x1024xf32>) -> tensor<1024x1024xf32>
    %1 = stablehlo.dot_general %arg2, %arg3, contracting_dims = [1] x [0] :
      (tensor<1024x2xf32>, tensor<2x1024xf32>) -> tensor<1024x1024xf32>
    return %0, %1 : tensor<1024x1024xf32>, tensor<1024x1024xf32>
  }
}
