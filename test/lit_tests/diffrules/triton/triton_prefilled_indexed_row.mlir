// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=update gradient-args=0 gradient-grid=9,1,1 gradient-constants=1,16 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --implicit-check-not=tt.atomic_rmw
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=update gradient-args=0 gradient-grid=9,1,1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=update gradient-args=0 gradient-grid=9,1,1 gradient-constants=1,15 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=update gradient-args=0 gradient-grid=9,2,1 gradient-constants=1,16 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=update gradient-args=0 gradient-grid=9,1,2 gradient-constants=1,16 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=update gradient-args=0 gradient-grid=9,1,1 gradient-constants=1,16 fp32-atomic-ftz=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=update gradient-args=0 gradient-grid=9,1,1 gradient-constants=1,16 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/slt, %%idx/sle, %%idx/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=update gradient-args=0 gradient-grid=9,1,1 gradient-constants=1,16 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/sge, %%idx/slt, %%idx/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=update gradient-args=0 gradient-grid=9,1,1 gradient-constants=1,16 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%sum = arith.addi %%base/%%sum = arith.addi %%pid64/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=update gradient-args=0 gradient-grid=9,1,1 gradient-constants=1,16 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/16x/32768x/g;s/end = 16/end = 32768/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=update gradient-args=0 gradient-grid=9,1,1 gradient-constants=1,32768 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^    %%ptrs =/a\    tt.store %%ptrs, %%row : tensor<16x!tt.ptr<f32>>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=update gradient-args=0 gradient-grid=9,1,1 gradient-constants=1,16 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP

// No zeroed-args. A non-taken or masked point must leave a prefilled
// gradient untouched before the dense update, even for -0 and i64
// indices which would wrap to a valid column on truncation.
// CHECK-LABEL: tt.func public @update(
// CHECK: %[[MINUS:.*]] = arith.constant -1 : i32
// CHECK: %[[IF:.*]]:2 = scf.if {{.*}} -> (f32, i1)
// CHECK: scf.yield %{{.*}}, %{{.*}} : f32, i1
// CHECK: } else {
// CHECK: scf.yield %{{.*}}, %false : f32, i1
// CHECK: %[[COL:.*]] = arith.select %[[IF]]#1, %{{.*}}, %[[MINUS]]
// CHECK: tt.splat %[[COL]]
// CHECK: %[[HIT:.*]] = arith.cmpi eq
// CHECK: %[[OLD:.*]] = tt.load %[[PTR:[^ ]+]]
// CHECK: %[[ADD:.*]] = tt.elementwise_inline_asm "add.rn.ftz.f32 {{.*}} %[[OLD]],
// CHECK: %[[CUR:.*]] = arith.select %[[HIT]], %[[ADD]], %[[OLD]]
// CHECK: %[[SUM:.*]] = tt.elementwise_inline_asm "add.rn.ftz.f32 {{.*}} %[[CUR]],
// CHECK: tt.store %[[PTR]], %[[SUM]]
// KEEP-LABEL: tt.func public @update(
// KEEP-COUNT-2: tt.atomic_rmw
module {
  tt.func public @update(%out: !tt.ptr<f32>, %width: i32, %idx: i64, %keep: i1, %v: f32, %row: tensor<16xf32>) {
    %zero = arith.constant 0 : i64
    %pid = tt.get_program_id x : i32
    %pid64 = arith.extsi %pid : i32 to i64
    %stride = arith.extsi %width : i32 to i64
    %base = arith.muli %pid64, %stride : i64
    scf.if %keep {
      %lo = arith.cmpi sge, %idx, %zero : i64
      %hi = arith.cmpi slt, %idx, %stride : i64
      %valid = arith.andi %lo, %hi : i1
      %sum = arith.addi %base, %idx : i64
      %p = tt.addptr %out, %sum : !tt.ptr<f32>, i64
      %small = tt.atomic_rmw fadd, relaxed, gpu, %p, %v, %valid : (!tt.ptr<f32>, f32, i1) -> f32
    }
    %start = tt.addptr %out, %base : !tt.ptr<f32>, i64
    %ptr = tt.splat %start : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %col = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %ptrs = tt.addptr %ptr, %col : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %large = tt.atomic_rmw fadd, relaxed, gpu, %ptrs, %row : (tensor<16x!tt.ptr<f32>>, tensor<16xf32>) -> tensor<16xf32>
    tt.return
  }
}
