// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=halves outfn=rev argTys=enzyme_dupnoneed,enzyme_active,enzyme_const mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=rev gradient-args=1 gradient-grid=2,1,1 gradient-constants=3,4" | FileCheck %s --check-prefix=DISJOINT
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=halves outfn=rev argTys=enzyme_dupnoneed,enzyme_active,enzyme_const mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=rev gradient-args=1 gradient-grid=2,1,1 gradient-constants=3,2" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=halves outfn=rev argTys=enzyme_dupnoneed,enzyme_active,enzyme_const mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=rev gradient-args=1 gradient-grid=2,1,1 gradient-constants=3,8" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=halves outfn=rev argTys=enzyme_dupnoneed,enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=rev gradient-args=1 gradient-grid=2,1,1 gradient-constants=3,4" | FileCheck %s --check-prefix=KEEP

// Saved output columns keep their primal data. The separate final
// shadow must still be dead and the read addresses disjoint.
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=halves outfn=rev argTys=enzyme_dup,enzyme_active,enzyme_const mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=rev noalias-args=0 saved-output-args=0 gradient-args=1 gradient-grid=2,1,1 gradient-constants=3,4" | FileCheck %s --check-prefix=DISJOINT
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=halves outfn=rev argTys=enzyme_dup,enzyme_active,enzyme_const mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=rev noalias-args=0 saved-output-args=0 gradient-args=1 gradient-grid=2,1,1 gradient-constants=3,2" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=halves outfn=rev argTys=enzyme_dup,enzyme_active,enzyme_const mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=rev noalias-args=0 saved-output-args=0 gradient-args=1 gradient-grid=2,1,1 gradient-constants=3,8" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=halves outfn=rev argTys=enzyme_dup,enzyme_active,enzyme_const mode=ReverseModeCombined" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=rev noalias-args=0 saved-output-args=0 gradient-args=1 gradient-grid=2,1,1 gradient-constants=3,4" | FileCheck %s --check-prefix=KEEP

// The same shadow contract alone cannot suppress primal stores.
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=halves outfn=rev argTys=enzyme_dup,enzyme_active,enzyme_const mode=ReverseModeCombined dead-shadow-args=0" --canonicalize --remove-unnecessary-enzyme-ops --canonicalize --enzyme-triton-opt="function=rev gradient-args=1 gradient-grid=2,1,1 gradient-constants=3,4" | FileCheck %s --check-prefix=PRIMAL
// PRIMAL-LABEL: tt.func private @rev(
// PRIMAL: tt.store
// PRIMAL: tt.store
// PRIMAL: tt.load
// PRIMAL-NOT: tt.store
// PRIMAL: tt.load
// PRIMAL-NOT: tt.store
// PRIMAL: tt.return

// Rotary embedding writes two halves of one output. Offset four makes
// both seed reads disjoint. Offsets two and eight overlap in the same
// program and across programs, respectively. DuplicatedNoNeed alone
// does not say the outgoing shadow is dead.
// DISJOINT-LABEL: tt.func private @rev(
// DISJOINT: tt.load
// DISJOINT-NOT: tt.store
// DISJOINT-NOT: gpu.barrier
// DISJOINT: tt.load
// DISJOINT-NOT: tt.store
// DISJOINT-NOT: gpu.barrier
// DISJOINT: tt.return
// KEEP-LABEL: tt.func private @rev(
// KEEP: tt.load
// KEEP: gpu.barrier
// KEEP: tt.store
// KEEP: tt.load
// KEEP: gpu.barrier
// KEEP: tt.store
tt.func @halves(%out: !tt.ptr<f32>, %x: tensor<4xf32>, %offset: i32) {
  %tile = arith.constant 8 : i32
  %pid = tt.get_program_id x : i32
  %start = arith.muli %pid, %tile : i32
  %base = tt.addptr %out, %start : !tt.ptr<f32>, i32
  %ptr = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %lanes = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %lo = tt.addptr %ptr, %lanes : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
  %step = tt.splat %offset : i32 -> tensor<4xi32>
  %hi = tt.addptr %lo, %step : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
  tt.store %lo, %x : tensor<4x!tt.ptr<f32>>
  tt.store %hi, %x : tensor<4x!tt.ptr<f32>>
  tt.return
}

// Synchronization is independent of whether the caller observes the clear.
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=synchronized gradient-args=0 gradient-grid=2,1,1" | FileCheck %s --check-prefix=SYNC
// SYNC-LABEL: tt.func @synchronized(
// SYNC: tt.load
// SYNC-NEXT: gpu.barrier
// SYNC-NEXT: tt.return
tt.func @synchronized(%seed: !tt.ptr<f32>) -> f32 {
  %zero = arith.constant 0.0 : f32
  %pid = tt.get_program_id x : i32
  %p = tt.addptr %seed, %pid : !tt.ptr<f32>, i32
  %g = tt.load %p : !tt.ptr<f32>
  gpu.barrier
  tt.store %p, %zero {enzyme.dead_seed_clear} : !tt.ptr<f32>
  tt.return %g : f32
}

// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=8,1,1" | FileCheck %s --check-prefix=MASKED
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=masked gradient-args=0 gradient-grid=8,2,1" | FileCheck %s --check-prefix=ALIAS
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=ordered gradient-args=0 gradient-grid=8,1,1" | FileCheck %s --check-prefix=ORDER

// A skipped token stores zero loss in the forward pass. Only the taken
// branch needs its incoming seed. The two clears address the same element.
// MASKED-LABEL: tt.func @masked(
// MASKED: tt.load
// MASKED-NOT: tt.store
// MASKED: tt.return
// ALIAS-LABEL: tt.func @masked(
// ALIAS: tt.load
// ALIAS-COUNT-2: tt.store
// ALIAS: tt.return
tt.func @masked(%seed: !tt.ptr<f32>, %take: i1) -> f32 {
  %pid = tt.get_program_id x : i32
  %ptr = tt.addptr %seed, %pid : !tt.ptr<f32>, i32
  %zero = arith.constant 0.0 : f32
  %v = scf.if %take -> f32 {
    %val = tt.load %ptr : !tt.ptr<f32>
    tt.store %ptr, %zero {enzyme.dead_seed_clear} : !tt.ptr<f32>
    scf.yield %val : f32
  } else {
    tt.store %ptr, %zero {enzyme.dead_seed_clear} : !tt.ptr<f32>
    scf.yield %zero : f32
  }
  tt.return %v : f32
}

// A clear in a preceding conditional can be observed by the next read.
// ORDER-LABEL: tt.func @ordered(
// ORDER: tt.store
// ORDER: tt.load
// ORDER: tt.return
tt.func @ordered(%seed: !tt.ptr<f32>, %take: i1) -> f32 {
  %pid = tt.get_program_id x : i32
  %ptr = tt.addptr %seed, %pid : !tt.ptr<f32>, i32
  %zero = arith.constant 0.0 : f32
  scf.if %take {
    tt.store %ptr, %zero {enzyme.dead_seed_clear} : !tt.ptr<f32>
  }
  %val = tt.load %ptr : !tt.ptr<f32>
  tt.return %val : f32
}

// A packed projection has a constant column and a differentiable one.
// Offset one clears a different lane. Zero and two alias the read in
// this program and in the next program, respectively.
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=constant_column gradient-args=0 gradient-grid=8,1,1 gradient-constants=1,1" | FileCheck %s --check-prefix=COLUMN
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=constant_column gradient-args=0 gradient-grid=8,1,1 gradient-constants=1,0" | FileCheck %s --check-prefix=CONFLICT
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=constant_column gradient-args=0 gradient-grid=8,1,1 gradient-constants=1,2" | FileCheck %s --check-prefix=CONFLICT
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=constant_column gradient-args=0 gradient-grid=8,1,1" | FileCheck %s --check-prefix=CONFLICT
// COLUMN-LABEL: tt.func @constant_column(
// COLUMN-NOT: tt.store
// COLUMN: tt.load
// COLUMN-NOT: tt.store
// COLUMN: tt.return
// CONFLICT-LABEL: tt.func @constant_column(
// CONFLICT: tt.store
// CONFLICT: tt.load
// CONFLICT: tt.store
// CONFLICT: tt.return
tt.func @constant_column(%seed: !tt.ptr<f32>, %offset: i32) -> f32 {
  %pid = tt.get_program_id x : i32
  %two = arith.constant 2 : i32
  %row = arith.muli %pid, %two : i32
  %first = tt.addptr %seed, %row : !tt.ptr<f32>, i32
  %other = tt.addptr %first, %offset : !tt.ptr<f32>, i32
  %zero = arith.constant 0.0 : f32
  tt.store %other, %zero {enzyme.dead_seed_clear} : !tt.ptr<f32>
  %g = tt.load %first : !tt.ptr<f32>
  tt.store %first, %zero {enzyme.dead_seed_clear} : !tt.ptr<f32>
  tt.return %g : f32
}
