// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=taps gradient-args=0,1 gradient-grid=4,2,1 zeroed-args=0 cuda-atomic-add=true fp32-atomic-ftz=true" | FileCheck %s --check-prefix=BATCH
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=taps gradient-args=0,1 gradient-grid=4,2,1 gradient-constants=3,128 zeroed-args=0 cuda-atomic-add=true fp32-atomic-ftz=true" | FileCheck %s --check-prefix=PRIVATE
// RUN: sed 's/tt.addptr %w, %batch/tt.addptr %w, %pid/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=taps gradient-args=0,1 gradient-grid=4,2,1 zeroed-args=0 cuda-atomic-add=true fp32-atomic-ftz=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/ fastmath<reassoc>//g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=taps gradient-args=0,1 gradient-grid=4,2,1 zeroed-args=0 cuda-atomic-add=true fp32-atomic-ftz=true" | FileCheck %s --check-prefix=KEEP

// dx[t-k,c] += dy[t,c] * weight[c] for two nonzero shifts. Neither
// shifted read may cross the last tile. The batch stride is dynamic,
// so the combined update is still atomic unless the stride is known.
// BATCH-LABEL: tt.func @taps(
// BATCH-DAG: arith.constant dense<7> : tensor<8xi32>
// BATCH-DAG: arith.constant dense<6> : tensor<8xi32>
// BATCH: tt.get_num_programs x
// BATCH: tt.load {{.*}} : tensor<8x4x!tt.ptr<bf16>>
// BATCH: arith.extf
// BATCH: arith.mulf
// BATCH: arith.select
// BATCH: tt.elementwise_inline_asm
// BATCH: tt.load {{.*}} : tensor<8x4x!tt.ptr<bf16>>
// BATCH: arith.extf
// BATCH: arith.mulf
// BATCH: arith.select
// BATCH: tt.elementwise_inline_asm
// BATCH: tt.atomic_rmw fadd
// BATCH-NEXT: tt.return
// PRIVATE-LABEL: tt.func @taps(
// PRIVATE-NOT: tt.atomic_rmw
// PRIVATE: tt.store
// PRIVATE-NEXT: tt.return
// A coefficient indexed by the time program may change across the
// boundary. Strict products also keep the original sequence of updates.
// KEEP-LABEL: tt.func @taps(
// KEEP-NOT: tt.get_num_programs
// KEEP-COUNT-3: tt.atomic_rmw
// KEEP-NEXT: tt.return
tt.func @taps(%dx: !tt.ptr<f32>, %dy: !tt.ptr<bf16>, %w: !tt.ptr<f32>, %stride: i32) {
  %width = arith.constant 8 : i32
  %size = arith.constant 128 : i32
  %four = arith.constant dense<4> : tensor<8x1xi32>
  %one = arith.constant dense<4> : tensor<8x4xi32>
  %two = arith.constant dense<8> : tensor<8x4xi32>
  %pid = tt.get_program_id x : i32
  %batch = tt.get_program_id y : i32
  %xb = arith.muli %batch, %stride : i32
  %yb = arith.muli %batch, %size : i32
  %xptr = tt.addptr %dx, %xb : !tt.ptr<f32>, i32
  %yptr = tt.addptr %dy, %yb : !tt.ptr<bf16>, i32
  %wptr = tt.addptr %w, %batch : !tt.ptr<f32>, i32
  %start = arith.muli %pid, %width : i32
  %base = tt.splat %start : i32 -> tensor<8xi32>
  %lane = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
  %col = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %t = arith.addi %base, %lane : tensor<8xi32>
  %row = tt.expand_dims %t {axis = 1 : i32} : tensor<8xi32> -> tensor<8x1xi32>
  %channel = tt.expand_dims %col {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
  %offset = arith.muli %row, %four : tensor<8x1xi32>
  %rows = tt.broadcast %offset : tensor<8x1xi32> -> tensor<8x4xi32>
  %cols = tt.broadcast %channel : tensor<1x4xi32> -> tensor<8x4xi32>
  %i = arith.addi %rows, %cols : tensor<8x4xi32>
  %ok1 = arith.cmpi sge, %i, %one : tensor<8x4xi32>
  %ok2 = arith.cmpi sge, %i, %two : tensor<8x4xi32>
  %x = tt.splat %xptr : !tt.ptr<f32> -> tensor<8x4x!tt.ptr<f32>>
  %y = tt.splat %yptr : !tt.ptr<bf16> -> tensor<8x4x!tt.ptr<bf16>>
  %weights = tt.splat %wptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %wp = tt.addptr %weights, %col : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
  %f = tt.load %wp : tensor<4x!tt.ptr<f32>>
  %r = tt.expand_dims %f {axis = 0 : i32} : tensor<4xf32> -> tensor<1x4xf32>
  %factor = tt.broadcast %r : tensor<1x4xf32> -> tensor<8x4xf32>
  %src = tt.addptr %y, %i : tensor<8x4x!tt.ptr<bf16>>, tensor<8x4xi32>
  %here = tt.addptr %x, %i : tensor<8x4x!tt.ptr<f32>>, tensor<8x4xi32>
  %j = arith.subi %i, %one : tensor<8x4xi32>
  %k = arith.subi %i, %two : tensor<8x4xi32>
  %prev1 = tt.addptr %x, %j : tensor<8x4x!tt.ptr<f32>>, tensor<8x4xi32>
  %prev2 = tt.addptr %x, %k : tensor<8x4x!tt.ptr<f32>>, tensor<8x4xi32>
  %v = tt.load %src : tensor<8x4x!tt.ptr<bf16>>
  %val = arith.extf %v : tensor<8x4xbf16> to tensor<8x4xf32>
  %m = arith.mulf %val, %factor fastmath<reassoc> : tensor<8x4xf32>
  %a = tt.atomic_rmw fadd, relaxed, gpu, %here, %val : (tensor<8x4x!tt.ptr<f32>>, tensor<8x4xf32>) -> tensor<8x4xf32>
  %b = tt.atomic_rmw fadd, relaxed, gpu, %prev1, %m, %ok1 : (tensor<8x4x!tt.ptr<f32>>, tensor<8x4xf32>, tensor<8x4xi1>) -> tensor<8x4xf32>
  %c = tt.atomic_rmw fadd, relaxed, gpu, %prev2, %m, %ok2 : (tensor<8x4x!tt.ptr<f32>>, tensor<8x4xf32>, tensor<8x4xi1>) -> tensor<8x4xf32>
  tt.return
}
