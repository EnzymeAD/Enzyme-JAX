// REQUIRES: triton
// The exact launch is (X,3,1) with X <= 8. Writer analysis uses (8,4,1).
// DEFINE: %{rev} = infn=split outfn=rev mode=ReverseModeCombined argTys=enzyme_dup,enzyme_const,enzyme_const,enzyme_dupnoneed,enzyme_dupnoneed dead-shadow-args=3,4
// DEFINE: %{cleanup} = --canonicalize --remove-unnecessary-enzyme-ops --canonicalize
// DEFINE: %{prove} = --enzyme-triton-opt="function=rev noalias-args=0,2,3,4,6 gradient-args=1,5,7 gradient-grid=8,4,1 zeroed-args=1" --lower-enzyme-triton --canonicalize
//
// The inverse exposes an affine address. Only the subsequent proof turns
// the atomic into a masked store. Without the prefix contract it must stay.
// RUN: enzymexlamlir-opt %s --enzyme-triton-jagged-wrap="assume-jagged-batches=3 %{rev}" %{cleanup} %{prove} | FileCheck %s --check-prefix=INVERT --implicit-check-not=tt.atomic --implicit-check-not=@split_
// RUN: enzymexlamlir-opt %s --enzyme-triton-jagged-wrap="assume-jagged-batches=3 %{rev}" %{cleanup} | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-jagged-wrap="%{rev}" %{cleanup} %{prove} | FileCheck %s --check-prefix=KEEP
//
// Without the zeroed guarantee, dX must still be read before the store.
// RUN: enzymexlamlir-opt %s --enzyme-triton-jagged-wrap="assume-jagged-batches=3 %{rev}" %{cleanup} --enzyme-triton-opt="function=rev noalias-args=0,2,3,4,6 gradient-args=1,5,7 gradient-grid=8,4,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=ACC --implicit-check-not=tt.atomic
//
// Skip-left specialization. Only B receives a seed.
// RUN: sed '/^  tt.store %da/d' %s > %t.one
// RUN: enzymexlamlir-opt %t.one --enzyme-triton-jagged-wrap="assume-jagged-batches=3 infn=split outfn=rev mode=ReverseModeCombined argTys=enzyme_dup,enzyme_const,enzyme_const,enzyme_const,enzyme_dupnoneed dead-shadow-args=4" %{cleanup} --enzyme-triton-opt="function=rev noalias-args=0,2,3,4,5 gradient-args=1,6 gradient-grid=8,4,1 zeroed-args=1" | FileCheck %s --check-prefix=ONE --implicit-check-not=tt.atomic
//
// Compare the complete derivatives before DCE for passive inputs and JVP.
// DEFINE: %{passive} = infn=split outfn=diff mode=ReverseModeCombined argTys=enzyme_const,enzyme_const,enzyme_const,enzyme_dup,enzyme_dup
// DEFINE: %{unseeded} = infn=split outfn=diff mode=ReverseModeCombined argTys=enzyme_dup,enzyme_const,enzyme_const,enzyme_const,enzyme_const
// DEFINE: %{jvp} = infn=split outfn=diff mode=ForwardMode argTys=enzyme_dup,enzyme_const,enzyme_const,enzyme_dup,enzyme_dup
// RUN: enzymexlamlir-opt %s --enzyme-wrap="%{passive}" > %t.base
// RUN: enzymexlamlir-opt %s --enzyme-triton-jagged-wrap="assume-jagged-batches=3 %{passive}" | diff %t.base -
// RUN: enzymexlamlir-opt %s --enzyme-wrap="%{unseeded}" > %t.base
// RUN: enzymexlamlir-opt %s --enzyme-triton-jagged-wrap="assume-jagged-batches=3 %{unseeded}" | diff %t.base -
// RUN: enzymexlamlir-opt %s --enzyme-wrap="%{jvp}" > %t.base
// RUN: enzymexlamlir-opt %s --enzyme-triton-jagged-wrap="assume-jagged-batches=3 %{jvp}" | diff %t.base -
//
// Reject a mismatched segment length and any unguarded store.
// RUN: sed 's/%len = arith.addi %la, %lb/%len = arith.addi %la, %la/' %s > %t.bad
// RUN: enzymexlamlir-opt %t.bad --enzyme-wrap="%{rev}" > %t.base
// RUN: enzymexlamlir-opt %t.bad --enzyme-triton-jagged-wrap="assume-jagged-batches=3 %{rev}" | diff %t.base -
// RUN: sed 's/tt.store %da, %v, %ma/tt.store %da, %v, %lhs/' %s > %t.bad
// RUN: enzymexlamlir-opt %t.bad --enzyme-wrap="%{rev}" > %t.base
// RUN: enzymexlamlir-opt %t.bad --enzyme-triton-jagged-wrap="assume-jagged-batches=3 %{rev}" | diff %t.base -

// The retained primal still looks up its original segment.
// INVERT-LABEL: tt.func public @split(
// INVERT: %[[Y:.*]] = tt.get_program_id y
// INVERT: tt.addptr %arg1, %[[Y]]
// INVERT: tt.return
// INVERT-LABEL: tt.func private @rev(
// INVERT-DAG: %[[N:.*]] = arith.constant 3 : i64
// INVERT-DAG: %[[X:.*]] = tt.get_program_id x
// INVERT-DAG: %[[Y:.*]] = tt.get_program_id y
// INVERT: %[[PX:.*]] = arith.extsi %[[X]] : i32 to i64
// INVERT: %[[PY:.*]] = arith.extsi %[[Y]] : i32 to i64
// INVERT: %[[BASE:.*]] = arith.muli %[[PX]], %[[N]]
// INVERT: %[[R:.*]] = arith.addi %[[BASE]], %[[PY]]
// INVERT: arith.cmpi sle, {{.*}}, %[[R]]
// INVERT: arith.select
// INVERT: arith.cmpi sle, {{.*}}, %[[R]]
// INVERT: %[[GRID:.*]] = arith.cmpi slt, %[[PY]], %[[N]]
// INVERT: %[[ROWS:.*]] = arith.cmpi slt, %[[R]], {{.*}}
// INVERT: %[[LIVE:.*]] = arith.andi %[[GRID]], %[[ROWS]]
// INVERT: arith.subi %[[R]],
// INVERT: %[[MASK:.*]] = tt.splat %[[LIVE]]
// INVERT: %[[TAIL:.*]] = arith.cmpi slt, {{.*}} : tensor<4xi32>
// INVERT: %[[BOUND:.*]] = arith.andi %[[MASK]], %[[TAIL]]
// INVERT: %[[OFF:.*]] = arith.muli %[[R]], %[[N]]
// INVERT: %[[DX:.*]] = tt.addptr %arg1, %[[OFF]]
// INVERT: %[[TILE:.*]] = tt.splat %[[DX]]
// INVERT: %[[PTR:.*]] = tt.addptr %[[TILE]],
// INVERT: tt.load
// INVERT: tt.load
// INVERT: tt.store %[[PTR]], {{.*}}, %[[BOUND]]
// INVERT: tt.return
// KEEP-LABEL: tt.func private @rev(
// KEEP: tt.atomic_rmw fadd
// ACC-LABEL: tt.func private @rev(
// ACC: %[[BASE:.*]] = tt.addptr %arg1,
// ACC: %[[TILE:.*]] = tt.splat %[[BASE]]
// ACC: %[[DX:.*]] = tt.addptr %[[TILE]],
// ACC: tt.load %[[DX]], %[[MASK:[0-9]+]],
// ACC: tt.store %[[DX]], {{.*}}, %[[MASK]]
// ONE-LABEL: tt.func private @rev(
// ONE: tt.addptr %arg1,
// ONE: tt.load {{.*}} : tensor<4x!tt.ptr<bf16>>
// ONE: tt.store
// ONE: tt.return

tt.func public @split(%input: !tt.ptr<bf16>, %a: !tt.ptr<i64>, %b: !tt.ptr<i64>, %outA: !tt.ptr<bf16>, %outB: !tt.ptr<bf16>) {
  %one = arith.constant 1 : i32
  %width = arith.constant 3 : i64
  %widths = arith.constant dense<3> : tensor<4xi32>
  %x = tt.get_program_id x : i32
  %y = tt.get_program_id y : i32
  %ap = tt.addptr %a, %y : !tt.ptr<i64>, i32
  %a0 = tt.load %ap : !tt.ptr<i64>
  %an = tt.addptr %ap, %one : !tt.ptr<i64>, i32
  %a1 = tt.load %an : !tt.ptr<i64>
  %la = arith.subi %a1, %a0 : i64
  %bp = tt.addptr %b, %y : !tt.ptr<i64>, i32
  %b0 = tt.load %bp : !tt.ptr<i64>
  %bn = tt.addptr %bp, %one : !tt.ptr<i64>, i32
  %b1 = tt.load %bn : !tt.ptr<i64>
  %lb = arith.subi %b1, %b0 : i64
  %len = arith.addi %la, %lb : i64
  %start = arith.addi %a0, %b0 : i64
  %p = arith.extsi %x : i32 to i64
  %ok = arith.cmpi slt, %p, %len : i64
  %inRow = tt.splat %ok : i1 -> tensor<4xi1>
  %cols = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %inCol = arith.cmpi slt, %cols, %widths : tensor<4xi32>
  %mask = arith.andi %inRow, %inCol : tensor<4xi1>
  %row = arith.addi %start, %p : i64
  %off = arith.muli %row, %width : i64
  %src = tt.addptr %input, %off : !tt.ptr<bf16>, i64
  %tile = tt.splat %src : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
  %ptr = tt.addptr %tile, %cols : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
  %v = tt.load %ptr, %mask : tensor<4x!tt.ptr<bf16>>
  %left = arith.cmpi slt, %p, %la : i64
  %lhs = tt.splat %left : i1 -> tensor<4xi1>
  %ma = arith.andi %lhs, %mask : tensor<4xi1>
  %ra = arith.addi %a0, %p : i64
  %oa = arith.muli %ra, %width : i64
  %pa = tt.addptr %outA, %oa : !tt.ptr<bf16>, i64
  %ta = tt.splat %pa : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
  %da = tt.addptr %ta, %cols : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
  tt.store %da, %v, %ma : tensor<4x!tt.ptr<bf16>>
  %right = arith.cmpi sge, %p, %la : i64
  // Combine the second guard before splatting, as in BLOCK_N=1.
  %guard = arith.andi %right, %ok : i1
  %rhs = tt.splat %guard : i1 -> tensor<4xi1>
  %mb = arith.andi %rhs, %inCol : tensor<4xi1>
  %q = arith.subi %p, %la : i64
  %rb = arith.addi %b0, %q : i64
  %ob = arith.muli %rb, %width : i64
  %pb = tt.addptr %outB, %ob : !tt.ptr<bf16>, i64
  %tb = tt.splat %pb : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
  %db = tt.addptr %tb, %cols : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
  tt.store %db, %v, %mb : tensor<4x!tt.ptr<bf16>>
  tt.return
}
