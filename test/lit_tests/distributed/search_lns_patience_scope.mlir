// The patience count's scope (patience-scope), read from Main/info.json's
// lns.episodes, where each episode gives the moves made when its best was found
// (best_moves) and when it ended (moves). The fixture is two independent
// matmuls large enough that sharding them beats the nothing-sharded start
// plan. With patience 2 a restart comes after the third move in a row that
// finds no new best. Which plans become bests, and when, depends on the random
// walk, so the checks cover only how each episode's two move counts relate.

// Under patience-scope=episode only the episode's own best restarts the count,
// so every episode a restart ended ended exactly patience + 1 moves after its
// best was found.
// RUN: rm -rf %t.episode && mkdir -p %t.episode
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e12, device_mem_bandwidth = 1.0e12}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.episode module-name=episodemod" --distributed-search-strategies="search-rollouts=40 search-moves=200 patience=2 patience-scope=episode search-seed=1 early-stop=off" %s -o /dev/null
// RUN: test $(grep -o '"ended_by":"restart"' %t.episode/episodemod-*/Main/info.json | wc -l) -gt 0
// RUN: test "$(grep -o '"best_moves":[0-9]*,"ended_by":"restart","moves":[0-9]*' %t.episode/episodemod-*/Main/info.json | sed 's/"best_moves":\([0-9]*\),.*"moves":\([0-9]*\)/\1 \2/' | awk '$2 - $1 != 3 { bad = 1 } END { print bad + 0 }')" = 0

// Under the default patience-scope=overall only a new best of the whole
// search restarts the count, so an episode still improving on its own best
// can be cut sooner: every episode a restart ended ended at most patience + 1
// moves after its best was found.
// RUN: rm -rf %t.overall && mkdir -p %t.overall
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @mesh4 device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 2>, !distributed.physical_comm_axis<2, 1>] {device_flops = 1.0e12, device_mem_bandwidth = 1.0e12}"' --mlir-print-op-on-diagnostic=false --shardy-to-distributed-pipeline=whole-program=true --cse --canonicalize --set-distributed-logging="root=%t.overall module-name=overallmod" --distributed-search-strategies="search-rollouts=40 search-moves=200 patience=2 search-seed=1 early-stop=off" %s -o /dev/null
// RUN: test $(grep -o '"ended_by":"restart"' %t.overall/overallmod-*/Main/info.json | wc -l) -gt 0
// RUN: test "$(grep -o '"best_moves":[0-9]*,"ended_by":"restart","moves":[0-9]*' %t.overall/overallmod-*/Main/info.json | sed 's/"best_moves":\([0-9]*\),.*"moves":\([0-9]*\)/\1 \2/' | awk '$2 - $1 > 3 || $2 < $1 { bad = 1 } END { print bad + 0 }')" = 0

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
