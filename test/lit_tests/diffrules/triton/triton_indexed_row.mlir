// REQUIRES: triton
// RUN: sed 's/f32/bf16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=BF16 --implicit-check-not=tt.atomic_rmw
// RUN: sed 's/f32/f16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=F16 --implicit-check-not=tt.atomic_rmw
// RUN: sed 's/f32/bf16/g' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --implicit-check-not=tt.atomic_rmw
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=row gradient-args=0 gradient-grid=2,1,1 gradient-constants=2,13 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/sge, %%target/sgt, %%target/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/slt, %%target/sle, %%target/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.minsi %%tileEnd, %%width/arith.minsi %%tileEnd, %%block/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.addi %%row, %%target/arith.addi %%stride, %%target/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed '/^    tt.return/i\    tt.store %%out, %%zero : !tt.ptr<f32>' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.addi %%row, %%target/arith.addi %%target, %%row/;s/arith.andi %%validLo, %%validHi/arith.andi %%validHi, %%validLo/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --implicit-check-not=tt.atomic_rmw
// RUN: sed 's/%%a = arith.extsi %%lo : i32 to i64/%%a = arith.constant 0 : i64/;s/arith.extsi %%hi/arith.extsi %%width/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --implicit-check-not=tt.atomic_rmw
// RUN: sed 's/arith.extsi %%lo/arith.extsi %%x/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/%%valid = arith.andi %%validLo, %%validHi/%%valid = arith.andi %%keep, %%validHi/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/arith.cmpi slt, %%target/arith.cmpi slt, %%row/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: sed 's/tt.atomic_rmw fadd, relaxed/tt.atomic_rmw fadd, acq_rel/' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=2 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=false cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --implicit-check-not=tt.atomic_rmw
// RUN: sed 's/%%loss = scf.if %%keep -> (f32)/scf.if %%keep/; /^      scf.yield %%value /,/^      scf.yield %%zero /d; s/tt.splat %%loss /tt.splat %%value /' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=SIMPLE --implicit-check-not=tt.atomic_rmw
// RUN: sed -e '/^    %%loss = scf.if/a\      scf.yield %%zero : f32\n    } else {' -e '/^    } else {$/,+1d' %s | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --implicit-check-not=tt.atomic_rmw
// RUN: sed 's/f32/f16/g;s/%%vec = tt.splat %%loss : f16 -> tensor<16xf16>/%%raw = tt.splat %%loss : f16 -> tensor<16xf16>\n    %%wide = arith.extf %%raw : tensor<16xf16> to tensor<16xf32>\n    %%product = arith.mulf %%wide, %%wide : tensor<16xf32>\n    %%vec = arith.truncf %%product : tensor<16xf32> to tensor<16xf16>/' %s > %t
// RUN: enzymexlamlir-opt %t --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=PRODUCT --implicit-check-not=tt.atomic_rmw --implicit-check-not=tt.elementwise_inline_asm
// RUN: sed 's/f16/bf16/g' %t | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=PRODUCT --implicit-check-not=tt.atomic_rmw --implicit-check-not=tt.elementwise_inline_asm
// RUN: sed 's/arith.mulf/arith.addf/' %t | enzymexlamlir-opt --enzyme-triton-opt="function=row zeroed-args=0 width-args=2 row-width=13 column-tiles=1 cuda-atomic-add=true" | FileCheck %s --check-prefix=F16 --implicit-check-not=tt.atomic_rmw

// A single column tile covers the row. The conditional contributes a
// scalar to a runtime index in that row, or nothing on ignored rows.
// SIMPLE-LABEL: tt.func public @row(
// SIMPLE: tt.elementwise_inline_asm
// SIMPLE: tt.store
// CHECK-LABEL: tt.func public @row(
// CHECK-NOT: tt.get_program_id y
// CHECK: scf.if
// CHECK: arith.select
// CHECK: arith.cmpi eq
// CHECK: %[[HIT:.+]] = tt.elementwise_inline_asm "add.rn.ftz.f32
// CHECK: math.absf
// CHECK: %[[MISS:.+]] = arith.select
// CHECK: %[[VALUE:.+]] = arith.select %{{.*}}, %[[HIT]], %[[MISS]]
// CHECK: tt.store %{{.*}}, %[[VALUE]],
// BF16-LABEL: tt.func public @row(
// BF16: scf.if {{.*}} -> (bf16, bf16)
// BF16: tt.elementwise_inline_asm {{.*}}fma.rn.bf16
// BF16: tt.store {{.*}} : tensor<16x!tt.ptr<bf16>>
// F16-LABEL: tt.func public @row(
// F16: scf.if {{.*}} -> (f16, f16)
// F16: tt.elementwise_inline_asm "add.rn.f16
// F16: tt.store {{.*}} : tensor<16x!tt.ptr<f16>>
// PRODUCT-LABEL: tt.func public @row(
// PRODUCT: %[[DENSE:.*]] = arith.truncf
// PRODUCT: %[[HIT:.*]] = arith.cmpi eq
// PRODUCT: %[[DELTA:.*]] = arith.select %[[HIT]],
// PRODUCT: %[[SUM:.*]] = arith.addf %[[DENSE]], %[[DELTA]]
// PRODUCT: tt.store {{.*}}, %[[SUM]]
// KEEP-LABEL: tt.func public @row(
// KEEP-COUNT-2: tt.atomic_rmw
module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op) {
    %kernels = transform.structured.match ops{["tt.func"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %kernels {
      transform.apply_patterns.enzyme_triton.store_zeroed_gradient <function = "row", zeroed_args = [0], width_args = [2], row_width = 13, column_tiles = 1, fp32_atomic_ftz = true, cuda_atomic_add = true>
    } : !transform.any_op
    transform.yield
  }

  tt.func public @row(%out: !tt.ptr<f32>, %labels: !tt.ptr<i64>, %width: i32, %value: f32, %keep: i1) {
    %one = arith.constant 1 : i32
    %block = arith.constant 16 : i32
    %zero = arith.constant 0.000000e+00 : f32
    %x = tt.get_program_id x : i32
    %y = tt.get_program_id y : i32
    %i = arith.extsi %x : i32 to i64
    %stride = arith.extsi %width : i32 to i64
    %row = arith.muli %i, %stride : i64
    %loc = tt.addptr %labels, %i : !tt.ptr<i64>, i64
    %target = tt.load %loc : !tt.ptr<i64>
    %lo = arith.muli %y, %block : i32
    %loss = scf.if %keep -> (f32) {
      %a = arith.extsi %lo : i32 to i64
      %next = arith.addi %y, %one : i32
      %tileEnd = arith.muli %next, %block : i32
      %hi = arith.minsi %tileEnd, %width : i32
      %b = arith.extsi %hi : i32 to i64
      %validLo = arith.cmpi sge, %target, %a : i64
      %validHi = arith.cmpi slt, %target, %b : i64
      %valid = arith.andi %validLo, %validHi : i1
      %off = arith.addi %row, %target : i64
      %ptr = tt.addptr %out, %off : !tt.ptr<f32>, i64
      %small = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %value, %valid : (!tt.ptr<f32>, f32, i1) -> f32
      scf.yield %value : f32
    } else {
      scf.yield %zero : f32
    }
    %start = tt.addptr %out, %row : !tt.ptr<f32>, i64
    %base = tt.splat %start : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>>
    %col = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %n = tt.splat %width : i32 -> tensor<16xi32>
    %mask = arith.cmpi slt, %col, %n : tensor<16xi32>
    %dst = tt.addptr %base, %col : tensor<16x!tt.ptr<f32>>, tensor<16xi32>
    %vec = tt.splat %loss : f32 -> tensor<16xf32>
    %large = tt.atomic_rmw fadd, relaxed, gpu, %dst, %vec, %mask : (tensor<16x!tt.ptr<f32>>, tensor<16xf32>, tensor<16xi1>) -> tensor<16xf32>
    tt.return
  }
}
