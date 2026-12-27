// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=group gradient-args=0,1 gradient-grid=8192,1,1 zeroed-args=0,1" | FileCheck %s --check-prefix=GROUP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=group gradient-args=0,1 gradient-grid=8192,2,1 zeroed-args=0,1" | FileCheck %s --check-prefix=GRID
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=group gradient-args=0,1 gradient-grid=2097153,1,1 zeroed-args=0,1" | FileCheck %s --check-prefix=GRID
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=rgb gradient-args=0,1 gradient-grid=8,2,1 zeroed-args=0,1 fp32-atomic-ftz=true" | FileCheck %s --check-prefixes=RGB,FULLPIXELS
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=adamw gradient-args=0 gradient-grid=4097,1,1 fp32-atomic-ftz=true cuda-atomic-add=true" | FileCheck %s --check-prefix=ADAM
// RUN: enzymexlamlir-opt %s --transform-interpreter --enzyme-hlo-remove-transform | FileCheck %s --check-prefixes=RGB,PATTERNS,ADAM
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=adamw gradient-args=0 gradient-grid=4097,1,1 fp32-atomic-ftz=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=adamw gradient-args=0 gradient-grid=4097,1,1 cuda-atomic-add=true" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=uses gradient-args=0,1,2,3,4 gradient-grid=1,1,1 zeroed-args=0,1,2,3" | FileCheck %s --check-prefix=USES
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=normalize gradient-args=0 gradient-grid=16384,1,1 zeroed-args=0 fp32-atomic-ftz=true" | FileCheck %s --check-prefix=ROW
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=normalize gradient-args=0 gradient-grid=16384,2,1 zeroed-args=0 fp32-atomic-ftz=true" | FileCheck %s --check-prefix=SHARED

module attributes {transform.with_named_sequence} {
  transform.named_sequence @__transform_main(%root: !transform.any_op) {
    %kernels = transform.structured.match ops{["tt.func"]} in %root : (!transform.any_op) -> !transform.any_op
    transform.apply_patterns to %kernels {
      transform.apply_patterns.enzyme_triton.remove_atomics <function = "rgb", gradient_args = [0, 1], gradient_grid = [8, 2, 1], zeroed_args = [0, 1], fp32_atomic_ftz = true>
      transform.apply_patterns.enzyme_triton.remove_atomics <function = "adamw", gradient_args = [0], gradient_grid = [4097, 1, 1], fp32_atomic_ftz = true, cuda_atomic_add = true>
    } : !transform.any_op
    transform.yield
  }

  // GroupNorm. A program owns a tile of dX. Every batch updates the same dW.
  // A second grid dimension would repeat dX. In the overflow test, programs
  // 0 and 2^21 start at the same address after i32 wraparound.
  // GROUP-LABEL: tt.func @group(
  // GROUP-SAME: %arg0: !tt.ptr<bf16> {enzyme.written_elements = 16777216 : i64}, %arg1: !tt.ptr<bf16>,
  // GROUP: %[[PX:.*]] = tt.addptr {{.*}} : tensor<4x512x!tt.ptr<bf16>>
  // GROUP-NOT: tt.atomic_rmw
  // GROUP: tt.store %[[PX]],
  // GROUP: tt.atomic_rmw fadd, relaxed, gpu, {{.*}} : (tensor<4x!tt.ptr<bf16>>
  // GROUP-NEXT: tt.return
  // GRID-LABEL: tt.func @group(
  // GRID-NOT: enzyme.written_elements
  // GRID-COUNT-2: tt.atomic_rmw
  // GRID-NEXT: tt.return
  tt.func @group(%dx: !tt.ptr<bf16>, %dw: !tt.ptr<bf16>, %gx: tensor<4x512xbf16>, %gw: tensor<4xbf16>) {
    %tile = arith.constant 2048 : i32
    %groups = arith.constant 1024 : i32
    %width = arith.constant 4 : i32
    %stride = arith.constant dense<512> : tensor<4x1xi32>
    %p = tt.get_program_id x : i32
    %c = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %s = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32>
    %base = arith.muli %p, %tile : i32
    %rows = tt.splat %base : i32 -> tensor<4x1xi32>
    %cc = tt.expand_dims %c {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %offset = arith.muli %cc, %stride : tensor<4x1xi32>
    %row = arith.addi %rows, %offset : tensor<4x1xi32>
    %ss = tt.expand_dims %s {axis = 0 : i32} : tensor<512xi32> -> tensor<1x512xi32>
    %r = tt.broadcast %row : tensor<4x1xi32> -> tensor<4x512xi32>
    %col = tt.broadcast %ss : tensor<1x512xi32> -> tensor<4x512xi32>
    %i = arith.addi %r, %col : tensor<4x512xi32>
    %x = tt.splat %dx : !tt.ptr<bf16> -> tensor<4x512x!tt.ptr<bf16>>
    %px = tt.addptr %x, %i : tensor<4x512x!tt.ptr<bf16>>, tensor<4x512xi32>
    %ax = tt.atomic_rmw fadd, relaxed, gpu, %px, %gx : (tensor<4x512x!tt.ptr<bf16>>, tensor<4x512xbf16>) -> tensor<4x512xbf16>
    %g = arith.remsi %p, %groups : i32
    %start = arith.muli %g, %width : i32
    %starts = tt.splat %start : i32 -> tensor<4xi32>
    %j = arith.addi %starts, %c : tensor<4xi32>
    %w = tt.splat %dw : !tt.ptr<bf16> -> tensor<4x!tt.ptr<bf16>>
    %pw = tt.addptr %w, %j : tensor<4x!tt.ptr<bf16>>, tensor<4xi32>
    %aw = tt.atomic_rmw fadd, relaxed, gpu, %pw, %gw : (tensor<4x!tt.ptr<bf16>>, tensor<4xbf16>) -> tensor<4xbf16>
    tt.return
  }

  // Eight four-pixel programs cover exactly 32 pixels. The fourth channel
  // still aliases the next pixel, so the channel test must survive.
  // RGB-LABEL: tt.func @rgb(
  // FULLPIXELS: %[[CH:.*]] = arith.cmpi slt, {{.*}} : tensor<1x4xi32>
  // FULLPIXELS: %[[MASK:.*]] = tt.broadcast %[[CH]]
  // PATTERNS: %[[MASK:.*]] = arith.andi
  // RGB: %[[PTR:.*]] = tt.addptr
  // RGB: math.absf
  // RGB: arith.cmpf olt
  // RGB: %[[G:.*]] = arith.select
  // RGB: tt.store %[[PTR]], %[[G]], %[[MASK]]
  // RGB: tt.atomic_rmw fadd, relaxed, gpu
  // RGB-NEXT: tt.return
  tt.func @rgb(%image: !tt.ptr<f32>, %padded: !tt.ptr<f32>, %g: tensor<4x4xf32>) {
    %block = arith.constant 4 : i32
    %size = arith.constant 32 : i32
    %limit = arith.constant dense<32> : tensor<4xi32>
    %stride = arith.constant dense<3> : tensor<4x1xi32>
    %channels = arith.constant dense<3> : tensor<1x4xi32>
    %x = tt.get_program_id x : i32
    %y = tt.get_program_id y : i32
    %off = arith.muli %x, %block : i32
    %batch = arith.muli %y, %size : i32
    %starts = tt.splat %off : i32 -> tensor<4xi32>
    %bases = tt.splat %batch : i32 -> tensor<4xi32>
    %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %pixel = arith.addi %starts, %lane : tensor<4xi32>
    %valid = arith.cmpi slt, %pixel, %limit : tensor<4xi32>
    %idx = arith.addi %bases, %pixel : tensor<4xi32>
    %row = tt.expand_dims %idx {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %col = tt.expand_dims %lane {axis = 0 : i32} : tensor<4xi32> -> tensor<1x4xi32>
    %first = arith.muli %row, %stride : tensor<4x1xi32>
    %r = tt.broadcast %first : tensor<4x1xi32> -> tensor<4x4xi32>
    %c = tt.broadcast %col : tensor<1x4xi32> -> tensor<4x4xi32>
    %i = arith.addi %r, %c : tensor<4x4xi32>
    %v = tt.expand_dims %valid {axis = 1 : i32} : tensor<4xi1> -> tensor<4x1xi1>
    %rgb = arith.cmpi slt, %col, %channels : tensor<1x4xi32>
    %rows = tt.broadcast %v : tensor<4x1xi1> -> tensor<4x4xi1>
    %cols = tt.broadcast %rgb : tensor<1x4xi1> -> tensor<4x4xi1>
    %mask = arith.andi %rows, %cols : tensor<4x4xi1>
    %a = tt.splat %image : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>>
    %pa = tt.addptr %a, %i : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xi32>
    %va = tt.atomic_rmw fadd, relaxed, gpu, %pa, %g, %mask : (tensor<4x4x!tt.ptr<f32>>, tensor<4x4xf32>, tensor<4x4xi1>) -> tensor<4x4xf32>
    %b = tt.splat %padded : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>>
    %pb = tt.addptr %b, %i : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xi32>
    %vb = tt.atomic_rmw fadd, relaxed, gpu, %pb, %g, %rows : (tensor<4x4x!tt.ptr<f32>>, tensor<4x4xf32>, tensor<4x4xi1>) -> tensor<4x4xf32>
    tt.return
  }

  // A disjoint gradient may already contain a contribution. Keep the
  // dynamic tail mask on both accesses and preserve CUDA's FP32 rounding.
  // ADAM-LABEL: tt.func @adamw(
  // ADAM: %[[TAIL:.*]] = arith.cmpi slt
  // ADAM: %[[P:.*]] = tt.addptr
  // ADAM-NOT: tt.atomic_rmw
  // ADAM: %[[OLD:.*]] = tt.load %[[P]], %[[TAIL]]
  // ADAM: %[[SUM:.*]] = tt.elementwise_inline_asm
  // ADAM-SAME: add.rn.ftz.f32
  // ADAM-SAME: %[[OLD]]
  // ADAM: tt.store %[[P]], %[[SUM]], %[[TAIL]]
  // ADAM-NEXT: tt.return
  // KEEP-LABEL: tt.func @adamw(
  // KEEP: tt.atomic_rmw fadd, relaxed, gpu
  // KEEP-NEXT: tt.return
  tt.func @adamw(%dp: !tt.ptr<f32>, %n: i32, %g: tensor<1024xf32>) {
    %block = arith.constant 1024 : i32
    %pid = tt.get_program_id x : i32
    %start = arith.muli %pid, %block : i32
    %base = tt.splat %start : i32 -> tensor<1024xi32>
    %lane = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
    %i = arith.addi %base, %lane : tensor<1024xi32>
    %limit = tt.splat %n : i32 -> tensor<1024xi32>
    %mask = arith.cmpi slt, %i, %limit : tensor<1024xi32>
    %d = tt.splat %dp : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>>
    %p = tt.addptr %d, %i : tensor<1024x!tt.ptr<f32>>, tensor<1024xi32>
    %v = tt.atomic_rmw fadd, relaxed, gpu, %p, %g, %mask : (tensor<1024x!tt.ptr<f32>>, tensor<1024xf32>, tensor<1024xi1>) -> tensor<1024xf32>
    tt.return
  }

  // The normalization pullback adds one scalar dZ per row. Multiple
  // value tiles would contribute to the same dZ.
  // ROW-LABEL: tt.func @normalize(
  // ROW-SAME: enzyme.written_elements = 16384 : i64
  // ROW: %[[P:.*]] = tt.addptr
  // ROW: math.absf {{.*}} : f32
  // ROW: arith.cmpf olt
  // ROW: tt.store %[[P]],
  // ROW-NEXT: tt.return
  // SHARED-LABEL: tt.func @normalize(
  // SHARED-NOT: enzyme.written_elements
  // SHARED: tt.atomic_rmw fadd, relaxed, gpu
  // SHARED-NEXT: tt.return
  tt.func @normalize(%dz: !tt.ptr<f32>, %g: tensor<32xf32>) {
    %pid = tt.get_program_id x : i32
    %row = arith.extsi %pid : i32 to i64
    %p = tt.addptr %dz, %row : !tt.ptr<f32>, i64
    %sum = "tt.reduce"(%g) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %v = arith.addf %a, %b : f32
      tt.reduce.return %v : f32
    }) : (tensor<32xf32>) -> f32
    %old = tt.atomic_rmw fadd, relaxed, gpu, %p, %sum : (!tt.ptr<f32>, f32) -> f32
    tt.return
  }

  // The first buffer is fresh. Keep repeated writes, another read through
  // the same argument, indirect indices and a prefilled half gradient.
  // USES-LABEL: tt.func @uses(
  // USES-NOT: tt.load
  // USES: arith.cmpf oeq
  // USES: tt.store
  // USES-COUNT-5: tt.atomic_rmw
  // USES-NOT: tt.store
  // USES: tt.return
  tt.func @uses(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>, %c: !tt.ptr<f16>, %d: !tt.ptr<f16>, %e: !tt.ptr<f16>, %g: tensor<4xf16>, %index: tensor<4xi32>) -> tensor<4xf16> {
    %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %aa = tt.splat %a : !tt.ptr<f16> -> tensor<4x!tt.ptr<f16>>
    %pa = tt.addptr %aa, %lane : tensor<4x!tt.ptr<f16>>, tensor<4xi32>
    %va = tt.atomic_rmw fadd, relaxed, gpu, %pa, %g : (tensor<4x!tt.ptr<f16>>, tensor<4xf16>) -> tensor<4xf16>
    %bb = tt.splat %b : !tt.ptr<f16> -> tensor<4x!tt.ptr<f16>>
    %pb = tt.addptr %bb, %lane : tensor<4x!tt.ptr<f16>>, tensor<4xi32>
    %vb = tt.atomic_rmw fadd, relaxed, gpu, %pb, %g : (tensor<4x!tt.ptr<f16>>, tensor<4xf16>) -> tensor<4xf16>
    %vb2 = tt.atomic_rmw fadd, relaxed, gpu, %pb, %g : (tensor<4x!tt.ptr<f16>>, tensor<4xf16>) -> tensor<4xf16>
    %cc = tt.splat %c : !tt.ptr<f16> -> tensor<4x!tt.ptr<f16>>
    %pc = tt.addptr %cc, %lane : tensor<4x!tt.ptr<f16>>, tensor<4xi32>
    %vc = tt.atomic_rmw fadd, relaxed, gpu, %pc, %g : (tensor<4x!tt.ptr<f16>>, tensor<4xf16>) -> tensor<4xf16>
    %read = tt.load %pc : tensor<4x!tt.ptr<f16>>
    %dd = tt.splat %d : !tt.ptr<f16> -> tensor<4x!tt.ptr<f16>>
    %pd = tt.addptr %dd, %index : tensor<4x!tt.ptr<f16>>, tensor<4xi32>
    %vd = tt.atomic_rmw fadd, relaxed, gpu, %pd, %g : (tensor<4x!tt.ptr<f16>>, tensor<4xf16>) -> tensor<4xf16>
    %ee = tt.splat %e : !tt.ptr<f16> -> tensor<4x!tt.ptr<f16>>
    %pe = tt.addptr %ee, %lane : tensor<4x!tt.ptr<f16>>, tensor<4xi32>
    %ve = tt.atomic_rmw fadd, relaxed, gpu, %pe, %g : (tensor<4x!tt.ptr<f16>>, tensor<4xf16>) -> tensor<4xf16>
    tt.return %read : tensor<4xf16>
  }
}
