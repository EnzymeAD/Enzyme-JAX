// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=inter_solve gradient-args=0 gradient-grid=1024,1,1 gradient-constants=1,8,2,1024,3,0 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefixes=ZERO,BOTH --implicit-check-not=tt.atomic_rmw --implicit-check-not=gpu.barrier
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=inter_solve gradient-args=0 gradient-grid=1024,1,1 gradient-constants=1,8,2,1024,3,0 cuda-atomic-add=true" | FileCheck %s --check-prefixes=ADD,BOTH --implicit-check-not=tt.atomic_rmw --implicit-check-not=gpu.barrier
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=inter_solve gradient-args=0 gradient-grid=1024,1,1 gradient-constants=1,8,2,1024,3,64 zeroed-args=0 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP --implicit-check-not=tt.store --implicit-check-not=gpu.barrier
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=inter_solve gradient-args=0 gradient-grid=1024,1,1 gradient-constants=1,8,2,1024,3,0 zeroed-args=0" | FileCheck %s --check-prefix=KEEP --implicit-check-not=tt.store --implicit-check-not=gpu.barrier

// Gated DeltaNet's inter-solve pullback updates both halves of dK first
// through W, then through the solve. Keep the actual flattened batch, head,
// chunk, loop and lane expressions. Shifting only the second loop by
// 64 elements introduces conflicts with the next head's program.
// BOTH-LABEL: tt.func @inter_solve(
// BOTH: scf.for
// ZERO-NOT: tt.load
// ZERO: tt.store
// ZERO-NOT: tt.load
// ZERO: tt.store
// ADD: tt.load
// ADD: tt.elementwise_inline_asm
// ADD: tt.store
// ADD: tt.load
// ADD: tt.elementwise_inline_asm
// ADD: tt.store
// BOTH: }
// BOTH: gpu.barrier
// BOTH-NEXT: scf.for
// BOTH: %[[OLD:.*]] = tt.load %[[PTR:.*]], %[[MASK:.*]],
// BOTH: %[[SUM:.*]] = tt.elementwise_inline_asm
// BOTH-SAME: fma.rn.bf16
// BOTH-SAME: %[[OLD]],
// BOTH: tt.store %[[PTR]], %[[SUM]], %[[MASK]]
// BOTH: tt.load
// BOTH: tt.elementwise_inline_asm
// BOTH: tt.store
// BOTH: tt.return
// KEEP-LABEL: tt.func @inter_solve(
// KEEP-COUNT-4: tt.atomic_rmw
// KEEP: tt.return
tt.func @inter_solve(%dk: !tt.ptr<bf16>, %B: i32, %T: i32, %shift: i32, %dw: tensor<32x32xbf16>, %ds: tensor<32x32xbf16>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %c8 = arith.constant 8 : i32
  %c32 = arith.constant 32 : i32
  %heads = arith.constant 8 : i64
  %half = arith.constant 32 : i64
  %width = arith.constant 64 : i64
  %limit = arith.constant dense<64> : tensor<32xi32>
  %stride = arith.constant dense<512> : tensor<32x1xi64>
  %bh = arith.muli %B, %c8 : i32
  %id = tt.get_program_id x : i32
  %pid = arith.extsi %id : i32 to i64
  %n = arith.extsi %bh : i32 to i64
  %index = arith.remsi %pid, %n : i64
  %chunk = arith.divsi %pid, %n : i64
  %batch = arith.divsi %index, %heads : i64
  %head = arith.remsi %index, %heads : i64
  %len = arith.extsi %T : i32 to i64
  %start = arith.muli %batch, %len : i64
  %batchOffset = arith.muli %start, %heads : i64
  %bhOffset = arith.addi %batchOffset, %head : i64
  %baseOffset = arith.muli %bhOffset, %width : i64
  %base = tt.addptr %dk, %baseOffset : !tt.ptr<bf16>, i64
  %ptr = tt.splat %base : !tt.ptr<bf16> -> tensor<32x1x!tt.ptr<bf16>>
  %first = arith.muli %chunk, %width : i64
  %second = arith.addi %first, %half : i64
  %lane = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
  %row = arith.extsi %lane : tensor<32xi32> to tensor<32xi64>
  %bound = tt.splat %len : i64 -> tensor<32xi64>
  %begin0 = tt.splat %first : i64 -> tensor<32xi64>
  %rows0 = arith.addi %begin0, %row : tensor<32xi64>
  %valid0 = arith.cmpi slt, %rows0, %bound : tensor<32xi64>
  %mask0 = tt.expand_dims %valid0 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
  %active0 = tt.broadcast %mask0 : tensor<32x1xi1> -> tensor<32x32xi1>
  %r0 = tt.expand_dims %rows0 {axis = 1 : i32} : tensor<32xi64> -> tensor<32x1xi64>
  %off0 = arith.muli %r0, %stride : tensor<32x1xi64>
  %p0 = tt.addptr %ptr, %off0 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi64>
  %tile0 = tt.broadcast %p0 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  %begin1 = tt.splat %second : i64 -> tensor<32xi64>
  %rows1 = arith.addi %begin1, %row : tensor<32xi64>
  %valid1 = arith.cmpi slt, %rows1, %bound : tensor<32xi64>
  %mask1 = tt.expand_dims %valid1 {axis = 1 : i32} : tensor<32xi1> -> tensor<32x1xi1>
  %active1 = tt.broadcast %mask1 : tensor<32x1xi1> -> tensor<32x32xi1>
  %r1 = tt.expand_dims %rows1 {axis = 1 : i32} : tensor<32xi64> -> tensor<32x1xi64>
  %off1 = arith.muli %r1, %stride : tensor<32x1xi64>
  %p1 = tt.addptr %ptr, %off1 : tensor<32x1x!tt.ptr<bf16>>, tensor<32x1xi64>
  %tile1 = tt.broadcast %p1 : tensor<32x1x!tt.ptr<bf16>> -> tensor<32x32x!tt.ptr<bf16>>
  scf.for %i = %c0 to %c2 step %c1 : i32 {
    %rev = arith.subi %c1, %i : i32
    %col = arith.muli %rev, %c32 : i32
    %j = tt.splat %col : i32 -> tensor<32xi32>
    %cols = arith.addi %j, %lane : tensor<32xi32>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cs = tt.broadcast %c : tensor<1x32xi32> -> tensor<32x32xi32>
    %valid = arith.cmpi slt, %cols, %limit : tensor<32xi32>
    %m = tt.expand_dims %valid {axis = 0 : i32} : tensor<32xi1> -> tensor<1x32xi1>
    %mask = tt.broadcast %m : tensor<1x32xi1> -> tensor<32x32xi1>
    %in1 = arith.andi %active1, %mask : tensor<32x32xi1>
    %x1 = tt.addptr %tile1, %cs : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %a1 = tt.atomic_rmw fadd, relaxed, gpu, %x1, %dw, %in1 : (tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xbf16>, tensor<32x32xi1>) -> tensor<32x32xbf16>
    %in0 = arith.andi %active0, %mask : tensor<32x32xi1>
    %x0 = tt.addptr %tile0, %cs : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %a0 = tt.atomic_rmw fadd, relaxed, gpu, %x0, %dw, %in0 : (tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xbf16>, tensor<32x32xi1>) -> tensor<32x32xbf16>
  }
  scf.for %i = %c0 to %c2 step %c1 : i32 {
    %rev = arith.subi %c1, %i : i32
    %col = arith.muli %rev, %c32 : i32
    %j = tt.splat %col : i32 -> tensor<32xi32>
    %cols = arith.addi %j, %lane : tensor<32xi32>
    %c = tt.expand_dims %cols {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
    %cs = tt.broadcast %c : tensor<1x32xi32> -> tensor<32x32xi32>
    %valid = arith.cmpi slt, %cols, %limit : tensor<32xi32>
    %m = tt.expand_dims %valid {axis = 0 : i32} : tensor<32xi1> -> tensor<1x32xi1>
    %mask = tt.broadcast %m : tensor<1x32xi1> -> tensor<32x32xi1>
    %delta = tt.splat %shift : i32 -> tensor<32x32xi32>
    %next = arith.addi %cs, %delta : tensor<32x32xi32>
    %in1 = arith.andi %active1, %mask : tensor<32x32xi1>
    %x1 = tt.addptr %tile1, %next : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %a1 = tt.atomic_rmw fadd, relaxed, gpu, %x1, %ds, %in1 : (tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xbf16>, tensor<32x32xi1>) -> tensor<32x32xbf16>
    %in0 = arith.andi %active0, %mask : tensor<32x32xi1>
    %x0 = tt.addptr %tile0, %next : tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xi32>
    %a0 = tt.atomic_rmw fadd, relaxed, gpu, %x0, %ds, %in0 : (tensor<32x32x!tt.ptr<bf16>>, tensor<32x32xbf16>, tensor<32x32xi1>) -> tensor<32x32xbf16>
  }
  tt.return
}
