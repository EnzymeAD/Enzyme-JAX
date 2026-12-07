// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]"' --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=6 search-moves=100 search-seed=1 check-parts=all" %s -o /dev/null 2>&1 | FileCheck %s

// A search on the 16-device mesh, whose axes have extent 4: each unit's plan
// is placed on prime mesh digits (radix-2 atoms, two digits per axis), and the
// lowered parts of every candidate sum to what the search priced. Each run
// rolls out only six candidates in at most 100 moves, to keep the lit fast;
// with fewer candidates, no candidate binds the minor digit of an axis,
// which is what this mesh adds over one of prime axes.
// CHECK-NOT: error
// CHECK-NOT: mismatch
// CHECK: check-parts lowered sums for search candidate uid={{[0-9]+}}
// CHECK-NOT: mismatch

// Part cache modes (units): part-cache=check finds every hit equal to a fresh
// read, with both kernel and edge hits. The on, positional and off modes give
// the same progress line and the same plan id and binding for each candidate.
// One candidate's parts.json is the same under on and off except for the cache
// flags.
// RUN: rm -rf %t.modes && mkdir -p %t.modes
// RUN: for mode in on positional off check; do enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<4, 4>, !distributed.physical_comm_axis<4, 1>]"' --verify-each --shardy-to-distributed-pipeline="whole-program=true derive-operators=true" --cse --canonicalize --set-distributed-logging="root=%t.modes/$mode module-name=m" --distributed-search-strategies="early-stop-min-seconds=0 search-rollouts=6 search-moves=100 search-seed=1 log-progress=true part-cache=$mode" %s -o /dev/null 2> %t.modes/$mode.err || exit 1; done
// RUN: cat %t.modes/check/m-*/Main/info.json | FileCheck %s --check-prefix=MODES_CHECK
// RUN: for mode in on positional off; do sed -n 's/.* lns: /lns: /p' %t.modes/$mode.err > %t.modes/$mode.line; cat %t.modes/$mode/m-*/Candidates/*/info.json | sed -n 's/.*"binding":\(\[[^]]*\]\).*"plan_id":\("[^"]*"\).*"uid":\([0-9]*\).*/\3 \1 \2/p' | sort -n > %t.modes/$mode.candidates; done
// RUN: diff %t.modes/on.line %t.modes/off.line && diff %t.modes/positional.line %t.modes/off.line
// RUN: diff %t.modes/on.candidates %t.modes/off.candidates && diff %t.modes/positional.candidates %t.modes/off.candidates
// RUN: test -s %t.modes/on.candidates
// RUN: uid=$(ls %t.modes/on/m-*/Candidates | sort -n | tail -1) && diff <(sed 's/"cache":[a-z]*//g' %t.modes/on/m-*/Candidates/$uid/parts.json) <(sed 's/"cache":[a-z]*//g' %t.modes/off/m-*/Candidates/$uid/parts.json)
// MODES_CHECK: "part_cache":{"detail_reads":{{[0-9]+}},"edges":{"hits":{{[1-9][0-9]*}},"misses":{{[0-9]+}}},"hits":{{[0-9]+}},"kernels":{"hits":{{[1-9][0-9]*}},

func.func @main(%a: tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [32] : (tensor<32xcomplex<f32>>) -> tensor<32xcomplex<f32>>
  return %0 : tensor<32xcomplex<f32>>
}
