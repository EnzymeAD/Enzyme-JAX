// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=mix gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,13 zeroed-args=0 cuda-atomic-add=true fp32-atomic-ftz=true" | FileCheck %s --check-prefix=GUARD
// RUN: sed 's/, %%second : (!tt.ptr<bf16>, bf16)/, %%second, %%valid : (!tt.ptr<bf16>, bf16, i1)/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,13 zeroed-args=0 cuda-atomic-add=true fp32-atomic-ftz=true" | FileCheck %s --check-prefix=STORE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=mix gradient-args=0 gradient-grid=2,2,1 gradient-constants=1,13 zeroed-args=0 cuda-atomic-add=true fp32-atomic-ftz=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=mix gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,17 zeroed-args=0 cuda-atomic-add=true fp32-atomic-ftz=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=mix gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,13 cuda-atomic-add=true fp32-atomic-ftz=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%row, %%col/%%row, %%pid/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,13 zeroed-args=0 cuda-atomic-add=true fp32-atomic-ftz=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/slt, %%idx, %%wide/sle, %%idx, %%wide/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,13 zeroed-args=0 cuda-atomic-add=true fp32-atomic-ftz=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%base, %%idx/%%base, %%wide/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=mix gradient-args=0 gradient-grid=2,1,1 gradient-constants=1,13 zeroed-args=0 cuda-atomic-add=true fp32-atomic-ftz=true" | FileCheck %s --check-prefix=KEEP

// The first point can be missing and the second can coincide with it.
// Keep all three atomics on the uniform off-row branch. With explicit
// bounds on both points the store is unconditional within the live block.
// GUARD-LABEL: tt.func @mix(
// GUARD: %[[OFF:.*]] = arith.cmpi uge, %arg2, %arg1
// GUARD: %[[PAIR:.*]]:2 = scf.if
// GUARD: %[[ACTIVE:.*]] = arith.andi {{.*}}, %[[OFF]]
// GUARD: tt.atomic_rmw {{.*}}, %[[ACTIVE]]
// GUARD: scf.yield
// GUARD: tt.atomic_rmw {{.*}}, %[[OFF]]
// GUARD: scf.if %[[OFF]]
// GUARD: tt.atomic_rmw
// GUARD: } else {
// GUARD: arith.cmpi eq, %[[PAIR]]#0, %arg2
// GUARD: tt.elementwise_inline_asm {{.*}}fma.rn.bf16
// GUARD: arith.select
// GUARD: tt.elementwise_inline_asm {{.*}}fma.rn.bf16
// GUARD: tt.store
// GUARD: tt.return
// STORE-LABEL: tt.func @mix(
// STORE-NOT: tt.atomic_rmw
// STORE: tt.store
// STORE-NOT: tt.atomic_rmw
// STORE: tt.return
// KEEP-LABEL: tt.func @mix(
// KEEP-COUNT-3: tt.atomic_rmw
// KEEP-NOT: tt.store
// KEEP: tt.return
tt.func @mix(%dx: !tt.ptr<bf16>, %width: i32, %col: i32,
             %ids: !tt.ptr<i64>, %skip: i1, %present: i1, %first: bf16,
             %second: bf16, %dense: tensor<16xbf16>) {
  %zero = arith.constant 0 : i32
  %zero64 = arith.constant 0 : i64
  %pid = tt.get_program_id x : i32
  cf.cond_br %skip, ^done, ^live
^live:
  %r = arith.extsi %pid : i32 to i64
  %wide = arith.extsi %width : i32 to i64
  %base = arith.muli %r, %wide : i64
  %row = tt.addptr %dx, %base : !tt.ptr<bf16>, i64
  scf.if %present {
    %p = tt.addptr %ids, %r : !tt.ptr<i64>, i64
    %idx = tt.load %p : !tt.ptr<i64>
    %lo = arith.cmpi sge, %idx, %zero64 : i64
    %hi = arith.cmpi slt, %idx, %wide : i64
    %ok = arith.andi %lo, %hi : i1
    %at = arith.addi %base, %idx : i64
    %offset = tt.addptr %dx, %at : !tt.ptr<bf16>, i64
    %a = tt.atomic_rmw fadd, relaxed, gpu, %offset, %first, %ok : (!tt.ptr<bf16>, bf16, i1) -> bf16
  }
  %slot = tt.addptr %row, %col : !tt.ptr<bf16>, i32
  %lower = arith.cmpi sge, %col, %zero : i32
  %upper = arith.cmpi slt, %col, %width : i32
  %valid = arith.andi %lower, %upper : i1
  %b = tt.atomic_rmw fadd, relaxed, gpu, %slot, %second : (!tt.ptr<bf16>, bf16) -> bf16
  %lanes = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %w = tt.splat %width : i32 -> tensor<16xi32>
  %mask = arith.cmpi slt, %lanes, %w : tensor<16xi32>
  %rows = tt.splat %row : !tt.ptr<bf16> -> tensor<16x!tt.ptr<bf16>>
  %ptrs = tt.addptr %rows, %lanes : tensor<16x!tt.ptr<bf16>>, tensor<16xi32>
  %d = tt.atomic_rmw fadd, relaxed, gpu, %ptrs, %dense, %mask : (tensor<16x!tt.ptr<bf16>>, tensor<16xbf16>, tensor<16xi1>) -> tensor<16xbf16>
  cf.br ^done
^done:
  tt.return
}
