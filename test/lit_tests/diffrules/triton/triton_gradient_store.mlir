// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tile gradient-args=0 gradient-grid=32,2,1 zeroed-args=0 width-args=1,2 row-width=7 column-tiles=2" | FileCheck %s --check-prefix=TILE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tile zeroed-args=0 width-args=1,2 row-width=7 column-tiles=2" --enzyme-triton-opt="function=row zeroed-args=0 width-args=1 row-width=4 column-tiles=1" --enzyme-triton-opt="function=fp32 zeroed-args=0 width-args=1 row-width=4 column-tiles=1" --enzyme-triton-opt="function=unsafe zeroed-args=0,1,2,3,4,5 width-args=6 row-width=4 column-tiles=1" | FileCheck %s
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=fp32 zeroed-args=0 width-args=1 row-width=4 column-tiles=1 fp32-atomic-ftz=true" | FileCheck %s --check-prefix=FTZ
// RUN: enzymexlamlir-opt %s --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefix=TILE
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tile noalias-args=0" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tile zeroed-args=0 width-args=2 row-width=7 column-tiles=2" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tile zeroed-args=0 width-args=1 row-width=7 column-tiles=2" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=tile zeroed-args=0 width-args=1,2 row-width=7 column-tiles=1" | FileCheck %s --check-prefix=KEEP

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op) {
    %kernels = transform.structured.match ops{["tt.func"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %kernels {
      transform.apply_patterns.enzyme_triton.store_zeroed_gradient <function = "tile", zeroed_args = [0], width_args = [1, 2], row_width = 7, column_tiles = 2>
    } : !transform.any_op
    transform.yield
  }

  // CHECK-LABEL: tt.func @tile(
  // CHECK: %[[MASK:.*]] = arith.cmpi slt
  // CHECK: %[[PTR:.*]] = tt.addptr %{{.*}}, %{{.*}} : tensor
  // CHECK: arith.cmpf oeq
  // CHECK: %[[G:.*]] = arith.select
  // CHECK-NOT: tt.atomic_rmw
  // CHECK: tt.store %[[PTR]], %[[G]], %[[MASK]]
  // CHECK-NEXT: tt.return
  // TILE-LABEL: tt.func @tile(
  // TILE-NOT: tt.atomic_rmw
  // TILE: tt.store
  // KEEP-LABEL: tt.func @tile(
  // KEEP: tt.atomic_rmw fadd, relaxed, gpu
  tt.func @tile(%dx: !tt.ptr<bf16>, %stride: i32, %n: i32, %g: tensor<4xbf16>) {
    %x = tt.get_program_id x : i32
    %y = tt.get_program_id y : i32
    %r = arith.extsi %x : i32 to i64
    %s = arith.extsi %stride : i32 to i64
    %row = arith.muli %r, %s : i64
    %base = tt.addptr %dx, %row : !tt.ptr<bf16>, i64
    %ptrs = tt.splat %base : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %b = arith.constant 4 : i32
    %off = arith.muli %y, %b : i32
    %start = tt.splat %off : i32 -> tensor<4xi32>
    %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %col = arith.addi %start, %lane : tensor<4xi32>
    %size = tt.splat %n : i32 -> tensor<4xi32>
    %mask = arith.cmpi slt, %col, %size : tensor<4xi32>
    %p = tt.addptr %ptrs, %col : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %v = tt.atomic_rmw fadd, relaxed, gpu, %p, %g, %mask : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>, tensor<4xi1>) -> tensor<4xbf16>
    tt.return
  }

  // CHECK-LABEL: tt.func @row(
  // CHECK-NOT: tt.atomic_rmw
  // CHECK: tt.store
  // CHECK-NEXT: tt.return
  tt.func @row(%dx: !tt.ptr<bf16>, %stride: i32, %g: tensor<4xbf16>) {
    %x = tt.get_program_id x : i32
    %r = arith.extsi %x : i32 to i64
    %s = arith.extsi %stride : i32 to i64
    %row = arith.muli %s, %r : i64
    %base = tt.addptr %dx, %row : !tt.ptr<bf16>, i64
    %ptrs = tt.splat %base : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %p = tt.addptr %ptrs, %lane : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %v = tt.atomic_rmw fadd, relaxed, gpu, %p, %g : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
    tt.return
  }

  // The target has to promise FP32 global atomic flush-to-zero behavior.
  // CHECK-LABEL: tt.func @fp32(
  // CHECK: tt.atomic_rmw
  // FTZ-LABEL: tt.func @fp32(
  // FTZ: math.absf
  // FTZ: arith.cmpf olt
  // FTZ: arith.select
  // FTZ-NOT: tt.atomic_rmw
  // FTZ: tt.store
  tt.func @fp32(%dx: !tt.ptr<f32>, %stride: i32, %g: tensor<4xf32>) {
    %x = tt.get_program_id x : i32
    %r = arith.extsi %x : i32 to i64
    %s = arith.extsi %stride : i32 to i64
    %row = arith.muli %s, %r : i64
    %base = tt.addptr %dx, %row : !tt.ptr<f32>, i64
    %ptrs = tt.splat %base : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %p = tt.addptr %ptrs, %lane : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %v = tt.atomic_rmw fadd, relaxed, gpu, %p, %g : (tensor<4x!tt.ptr<f32>>, tensor<4xf32>) -> tensor<4xf32>
    tt.return
  }

  // CHECK-LABEL: tt.func @unsafe(
  // CHECK-COUNT-7: tt.atomic_rmw
  // CHECK-NOT: tt.store
  // CHECK: tt.return
  tt.func @unsafe(%a: !tt.ptr<bf16>, %b: !tt.ptr<bf16>, %c: !tt.ptr<bf16>, %d: !tt.ptr<bf16>, %e: !tt.ptr<bf16>, %f: !tt.ptr<bf16>, %stride: i32, %g: tensor<4xbf16>, %indices: tensor<4xi32>, %n: index) -> tensor<4xbf16> {
    %x = tt.get_program_id x : i32
    %r = arith.extsi %x : i32 to i64
    %s = arith.extsi %stride : i32 to i64
    %row = arith.muli %r, %s : i64
    %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    // All rows address the same four elements.
    %as = tt.splat %a : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %pa = tt.addptr %as, %lane : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %va = tt.atomic_rmw fadd, relaxed, gpu, %pa, %g : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
    // Distinct rows but potentially repeated lane indices.
    %br = tt.addptr %b, %row : !tt.ptr<bf16>, i64
    %bs = tt.splat %br : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %pb = tt.addptr %bs, %indices : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %vb = tt.atomic_rmw fadd, relaxed, gpu, %pb, %g : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
    // Multiple contributions to one buffer.
    %cr = tt.addptr %c, %row : !tt.ptr<bf16>, i64
    %cs = tt.splat %cr : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %pc = tt.addptr %cs, %lane : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %vc = tt.atomic_rmw fadd, relaxed, gpu, %pc, %g : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
    %vc2 = tt.atomic_rmw fadd, relaxed, gpu, %pc, %g : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
    // A single op can run more than once.
    %dr = tt.addptr %d, %row : !tt.ptr<bf16>, i64
    %ds = tt.splat %dr : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %pd = tt.addptr %ds, %lane : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %lo = arith.constant 0 : index
    %step = arith.constant 1 : index
    scf.for %i = %lo to %n step %step {
      %vd = tt.atomic_rmw fadd, relaxed, gpu, %pd, %g : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
    }
    // Stronger ordering or a live old value.
    %er = tt.addptr %e, %row : !tt.ptr<bf16>, i64
    %es = tt.splat %er : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %pe = tt.addptr %es, %lane : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %ve = tt.atomic_rmw fadd, acq_rel, gpu, %pe, %g : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
    %fr = tt.addptr %f, %row : !tt.ptr<bf16>, i64
    %fs = tt.splat %fr : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %pf = tt.addptr %fs, %lane : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %vf = tt.atomic_rmw fadd, relaxed, gpu, %pf, %g : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
    tt.return %vf : tensor<4xbf16>
  }
}
