// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=seeded gradient-args=0,2,3 gradient-grid=1,1,1 gradient-constants=5,4 cuda-atomic-add=true schedule-loop-loads=2 tensor-core-reduce=true" | FileCheck %s --implicit-check-not=enzyme.dead_seed_clear
// RUN: sed 's/xf16/xbf16/g;s/<f16>/<bf16>/g;s/extf %%g :/extf %%g fastmath<fast> :/;s/truncf %%x :/truncf %%x fastmath<fast> :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=seeded gradient-args=0,2,3 gradient-grid=1,1,1 gradient-constants=5,4 cuda-atomic-add=true schedule-loop-loads=2 tensor-core-reduce=true" | FileCheck %s --implicit-check-not=enzyme.dead_seed_clear
// RUN: sed 's/arith.truncf %%x :/arith.truncf %%x toward_zero :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=seeded gradient-args=0,2,3 gradient-grid=1,1,1 gradient-constants=5,4 cuda-atomic-add=true schedule-loop-loads=2 tensor-core-reduce=true" | FileCheck %s --check-prefix=ROUND
// RUN: sed 's/arith.truncf %%x :/arith.truncf %%x fastmath<nnan> :/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=seeded gradient-args=0,2,3 gradient-grid=1,1,1 gradient-constants=5,4 cuda-atomic-add=true schedule-loop-loads=2 tensor-core-reduce=true" | FileCheck %s --check-prefix=FLAGS
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=seeded gradient-args=0,2,3 gradient-grid=1,1,1 gradient-constants=5,4 cuda-atomic-add=true schedule-loop-loads=2" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/ {enzyme.dead_seed_clear}//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=seeded gradient-args=0,2,3 gradient-grid=1,1,1 gradient-constants=5,4 cuda-atomic-add=true schedule-loop-loads=2 tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^      %%recurrent =/i\      gpu.barrier' %s | enzymexlamlir-opt --enzyme-triton-opt="function=seeded gradient-args=0,2,3 gradient-grid=1,1,1 gradient-constants=5,4 cuda-atomic-add=true schedule-loop-loads=2 tensor-core-reduce=true" | FileCheck %s --check-prefix=KEEP

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=seeded gradient-args=0,2,3 gradient-grid=2,1,1 gradient-constants=5,8 cuda-atomic-add=true schedule-loop-loads=2 tensor-core-reduce=true" --canonicalize | FileCheck %s --check-prefix=FULL
// RUN: sed 's/ {enzyme.dead_seed_clear}//' %s | enzymexlamlir-opt --enzyme-triton-opt="function=seeded gradient-args=0,2,3 gradient-grid=2,1,1 gradient-constants=5,8 cuda-atomic-add=true schedule-loop-loads=2 tensor-core-reduce=true" --canonicalize | FileCheck %s --check-prefix=FULL
// RUN: sed 's/^    }$/    } {tt.num_stages = 3 : i32}/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=seeded gradient-args=0,2,3 gradient-grid=2,1,1 gradient-constants=5,8 cuda-atomic-add=true schedule-loop-loads=2 tensor-core-reduce=true" --canonicalize | FileCheck %s --check-prefix=TAIL
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=seeded gradient-args=0,2,3 gradient-grid=2,1,1 gradient-constants=5,7 cuda-atomic-add=true schedule-loop-loads=2 tensor-core-reduce=true" --canonicalize | FileCheck %s --check-prefix=TAIL
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=seeded gradient-args=0,2,3 gradient-grid=2,1,1 gradient-constants=5,8 cuda-atomic-add=true schedule-loop-loads=3 tensor-core-reduce=true" --canonicalize | FileCheck %s --check-prefix=TAIL
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=seeded gradient-args=0,2,3 gradient-grid=2,1,1 gradient-constants=5,8 cuda-atomic-add=true schedule-loop-loads=1 tensor-core-reduce=true" --canonicalize | FileCheck %s --check-prefix=TAIL

// A two-stage product loop on complete tiles has a uniform bound even
// when the seed is live. An explicit loop depth overrides the launch.
// A ragged last tile needs its own upper bound. Keep the other launch
// schedules dynamic even for complete tiles.
// FULL-LABEL: tt.func public @seeded(
// FULL: %[[FOUR:.*]] = arith.constant 4 : i32
// FULL-NOT: arith.minsi
// FULL: scf.for {{.*}} to %[[FOUR]] step
// TAIL-LABEL: tt.func public @seeded(
// TAIL: %[[BOUND:.*]] = arith.minsi
// TAIL: scf.for {{.*}} to %[[BOUND]] step

// Prioritize the seed-only path and the recurrence ahead of the other output.
// Reuse the seed directly for its low-precision product but widen it for
// the full-precision state. Keep the gradient stores in their original order.
// CHECK-LABEL: tt.func public @seeded(
// CHECK: %[[W:.*]] = tt.load
// CHECK: scf.for
// CHECK: %[[S:.*]] = tt.load
// CHECK-NEXT: gpu.barrier
// CHECK: %[[SX:.*]] = arith.extf %[[S]]
// CHECK-NOT: arith.truncf %[[SX]]
// CHECK: %[[Y:.*]] = tt.dot %[[S]], %[[W]]
// CHECK-NEXT: %[[YS:.*]] = arith.truncf %[[Y]]
// CHECK: tt.dot %[[W]],
// CHECK-NEXT: arith.truncf
// CHECK: %[[Z:.*]] = tt.dot
// CHECK-NEXT: %[[ZS:.*]] = arith.truncf %[[Z]]
// CHECK: tt.store {{.*}}, %[[ZS]]
// CHECK: tt.store {{.*}}, %[[YS]]
// CHECK: arith.addf {{.*}}, %[[SX]]
// ROUND-LABEL: tt.func public @seeded(
// ROUND: %[[SX:.*]] = arith.extf
// ROUND: %[[SN:.*]] = arith.truncf %[[SX]] toward_zero
// ROUND: tt.dot %[[SN]],
// FLAGS-LABEL: tt.func public @seeded(
// FLAGS: %[[SX:.*]] = arith.extf
// FLAGS: %[[SN:.*]] = arith.truncf %[[SX]] fastmath<nnan>
// FLAGS: tt.dot %[[SN]],
// KEEP-LABEL: tt.func public @seeded(
// KEEP: %[[S:.*]] = tt.load %[[PTR:.*]] : tensor
// KEEP: %[[G:.*]] = tt.load %[[DY:.*]] : tensor
// KEEP-NEXT: gpu.barrier
// KEEP-NEXT: tt.store %[[DY]],
// KEEP: tt.dot

module {
  tt.func public @seeded(%seed: !tt.ptr<f16>, %w: !tt.ptr<f16>, %out: !tt.ptr<f16>, %local: !tt.ptr<f16>, %state: !tt.ptr<f32>, %steps: i32) {
    %begin = arith.constant 0 : i32
    %limit = arith.constant 4 : i32
    %pid = tt.get_program_id x : i32
    %start = arith.muli %pid, %limit : i32
    %left = arith.subi %steps, %start : i32
    %n = arith.minsi %left, %limit : i32
    %step = arith.constant 1 : i32
    %stride = arith.constant 256 : i32
    %pitch = arith.constant dense<16> : tensor<16x16xi32>
    %zero = arith.constant dense<0.0> : tensor<16x16xf16>
    %init = arith.constant dense<0.0> : tensor<16x16xf32>
    %r = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %xx = tt.expand_dims %r {axis = 1 : i32} : tensor<16xi32> -> tensor<16x1xi32>
    %yy = tt.expand_dims %r {axis = 0 : i32} : tensor<16xi32> -> tensor<1x16xi32>
    %rows = tt.broadcast %xx : tensor<16x1xi32> -> tensor<16x16xi32>
    %cols = tt.broadcast %yy : tensor<1x16xi32> -> tensor<16x16xi32>
    %base = arith.muli %rows, %pitch : tensor<16x16xi32>
    %xy = arith.addi %base, %cols : tensor<16x16xi32>
    %src = tt.splat %seed : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
    %dst = tt.splat %out : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
    %dst2 = tt.splat %local : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
    %ws = tt.splat %w : !tt.ptr<f16> -> tensor<16x16x!tt.ptr<f16>>
    %pw = tt.addptr %ws, %xy : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
    %m = tt.load %pw : tensor<16x16x!tt.ptr<f16>>
    %acc = scf.for %iv = %begin to %n step %step iter_args(%a = %init) -> (tensor<16x16xf32>) : i32 {
      %tile = arith.addi %start, %iv : i32
      %j = arith.muli %tile, %stride : i32
      %off = tt.splat %j : i32 -> tensor<16x16xi32>
      %indices = arith.addi %xy, %off : tensor<16x16xi32>
      %q = tt.addptr %dst, %indices : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
      %k = tt.addptr %dst2, %indices : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
      %p = tt.addptr %src, %indices : tensor<16x16x!tt.ptr<f16>>, tensor<16x16xi32>
      %g = tt.load %p : tensor<16x16x!tt.ptr<f16>>
      gpu.barrier
      tt.store %p, %zero {enzyme.dead_seed_clear} : tensor<16x16x!tt.ptr<f16>>
      %low = arith.truncf %a : tensor<16x16xf32> to tensor<16x16xf16>
      %temp = tt.dot %low, %m, %init : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
      %write = arith.truncf %temp : tensor<16x16xf32> to tensor<16x16xf16>
      %recurrent = tt.dot %m, %low, %init : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
      %link = arith.truncf %recurrent : tensor<16x16xf32> to tensor<16x16xf16>
      %x = arith.extf %g : tensor<16x16xf16> to tensor<16x16xf32>
      %seedLow = arith.truncf %x : tensor<16x16xf32> to tensor<16x16xf16>
      %dy = tt.dot %seedLow, %m, %init : tensor<16x16xf16> * tensor<16x16xf16> -> tensor<16x16xf32>
      %result = arith.truncf %dy : tensor<16x16xf32> to tensor<16x16xf16>
      tt.store %q, %write : tensor<16x16x!tt.ptr<f16>>
      tt.store %k, %result : tensor<16x16x!tt.ptr<f16>>
      %carry = arith.extf %link : tensor<16x16xf16> to tensor<16x16xf32>
      %next = arith.addf %carry, %x : tensor<16x16xf32>
      scf.yield %next : tensor<16x16xf32>
    }
    %ss = tt.splat %state : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>>
    %origin = arith.muli %pid, %stride : i32
    %baseId = tt.splat %origin : i32 -> tensor<16x16xi32>
    %stateId = arith.addi %baseId, %xy : tensor<16x16xi32>
    %ps = tt.addptr %ss, %stateId : tensor<16x16x!tt.ptr<f32>>, tensor<16x16xi32>
    tt.store %ps, %acc : tensor<16x16x!tt.ptr<f32>>
    tt.return
  }
}
