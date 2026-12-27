// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=update zeroed-args=0 width-args=2 row-width=32000 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --implicit-check-not=tt.atomic_rmw
// RUN: sed 's/32768/16384/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=update zeroed-args=0 width-args=2 row-width=16000 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=LATE
// RUN: sed '/^  %%col = /d; /^  %%start = /i\    %%col = tt.make_range {start = 0 : i32, end = 32768 : i32} : tensor<32768xi32>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=update zeroed-args=0 width-args=2 row-width=32000 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=LATE
// RUN: sed 's/arith.addf %%prob, %%scale/arith.addf %%prob, %%prob/' %s | enzymexlamlir-opt --canonicalize --enzyme-triton-opt="function=update zeroed-args=0 width-args=2 row-width=32000 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=LATE

// Schedule the column comparison before the dense vector and its reduction
// only if both operands are already available there.
// CHECK-LABEL: tt.func public @update(
// CHECK: scf.if
// CHECK: %[[HIT:.*]] = arith.cmpi eq
// CHECK: math.exp
// CHECK: "tt.reduce"
// CHECK: arith.select %[[HIT]]
// CHECK: tt.store
// LATE-LABEL: tt.func public @update(
// LATE: math.exp
// LATE: arith.cmpi eq
// LATE: tt.store
tt.func public @update(%out: !tt.ptr<f32>, %labels: !tt.ptr<i64>, %width: i32, %x: tensor<32768xf32>, %amount: f32, %keep: i1) {
  %zero = arith.constant 0 : i64
  %id = tt.get_program_id x : i32
  %i = arith.extsi %id : i32 to i64
  %w = arith.extsi %width : i32 to i64
  %row = arith.muli %i, %w : i64
  %col = tt.make_range {start = 0 : i32, end = 32768 : i32} : tensor<32768xi32>
  %loc = tt.addptr %labels, %i : !tt.ptr<i64>, i64
  %target = tt.load %loc : !tt.ptr<i64>
  scf.if %keep {
    %lo = arith.cmpi sge, %target, %zero : i64
    %hi = arith.cmpi slt, %target, %w : i64
    %valid = arith.andi %lo, %hi : i1
    %off = arith.addi %row, %target : i64
    %ptr = tt.addptr %out, %off : !tt.ptr<f32>, i64
    %small = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %amount, %valid : (!tt.ptr<f32>, f32, i1) -> f32
  }
  %prob = math.exp %x : tensor<32768xf32>
  %sum = "tt.reduce"(%prob) <{axis = 0 : i32}> ({
  ^bb0(%a: f32, %b: f32):
    %z = arith.addf %a, %b : f32
    tt.reduce.return %z : f32
  }) : (tensor<32768xf32>) -> f32
  %scale = tt.splat %sum : f32 -> tensor<32768xf32>
  %vec = arith.addf %prob, %scale : tensor<32768xf32>
  %start = tt.addptr %out, %row : !tt.ptr<f32>, i64
  %base = tt.splat %start : !tt.ptr<f32> -> tensor<32768x!tt.ptr<f32>>
  %n = tt.splat %width : i32 -> tensor<32768xi32>
  %mask = arith.cmpi slt, %col, %n : tensor<32768xi32>
  %dst = tt.addptr %base, %col : tensor<32768x!tt.ptr<f32>>, tensor<32768xi32>
  %large = tt.atomic_rmw fadd, relaxed, gpu, %dst, %vec, %mask : (tensor<32768x!tt.ptr<f32>>, tensor<32768xf32>, tensor<32768xi1>) -> tensor<32768xf32>
  tt.return
}
