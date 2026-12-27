// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-triton-opt,enzyme-wrap{infn=vector outfn=backward argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const,enzyme_const mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,enzyme-triton-opt{function=backward noalias-args=0,2,4,6,8 gradient-args=1,3,5,7,9 gradient-grid=1,1,1 gradient-constants=10,8 zeroed-args=1,3,5,7 fp32-atomic-ftz=true cuda-atomic-add=true tensor-core-reduce=true})" | FileCheck %s --check-prefix=VECTOR
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-triton-opt,enzyme-wrap{infn=vector outfn=backward argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const,enzyme_const mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,enzyme-triton-opt{function=backward noalias-args=0,2,4,6,8 gradient-args=1,3,5,7,9 gradient-grid=1,1,1 gradient-constants=10,8 zeroed-args=1,3,5,7 fp32-atomic-ftz=true cuda-atomic-add=true tensor-core-reduce=true schedule-loop-loads=4})" | FileCheck %s --check-prefix=GROUP
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-triton-opt,enzyme-wrap{infn=scalar outfn=backward argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const,enzyme_const,enzyme_dup mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,enzyme-triton-opt{function=backward noalias-args=0,2,4,6,8,12 gradient-args=1,3,5,7,9,13 gradient-grid=1,1,1 gradient-constants=10,8 zeroed-args=1,3,5,7 fp32-atomic-ftz=true cuda-atomic-add=true tensor-core-reduce=true})" | FileCheck %s --check-prefix=SCALAR
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-triton-opt,enzyme-wrap{infn=vector outfn=backward argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const,enzyme_const mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,enzyme-triton-opt{function=backward noalias-args=0,2,4,6,8 gradient-args=1,3,5,7,9 gradient-grid=1,1,1 gradient-constants=10,8 zeroed-args=3,5,7 fp32-atomic-ftz=true cuda-atomic-add=true tensor-core-reduce=true})" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-triton-opt,enzyme-wrap{infn=vector outfn=backward argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const,enzyme_const mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,enzyme-triton-opt{function=backward noalias-args=0,2,4,6,8 gradient-args=1,3,5,7,9 gradient-grid=2,1,1 gradient-constants=10,8 zeroed-args=1,3,5,7 fp32-atomic-ftz=true cuda-atomic-add=true tensor-core-reduce=true})" | FileCheck %s --check-prefix=SHARED
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-triton-opt,enzyme-wrap{infn=column outfn=backward argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,enzyme-triton-opt{function=backward noalias-args=0,2,4,6,8 gradient-args=1,3,5,7,9 gradient-grid=1,1,1 gradient-constants=10,8 zeroed-args=1,3,5,7 fp32-atomic-ftz=true cuda-atomic-add=true tensor-core-reduce=true})" | FileCheck %s --check-prefix=COLUMN
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-triton-opt,enzyme-wrap{infn=column outfn=backward argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,enzyme-triton-opt{function=backward noalias-args=0,2,4,6 gradient-args=1,3,5,7,9 gradient-grid=1,1,1 gradient-constants=10,8 zeroed-args=1,3,5,7 fp32-atomic-ftz=true cuda-atomic-add=true tensor-core-reduce=true})" | FileCheck %s --check-prefix=ALIAS

// Differentiate the forward scans. The first two scale the query by a
// runtime factor already included in the moved gradient. Do not apply
// it a second time.
// Schedule only after projecting the matrix state and moving dQ. The
// grouped reverse loop reloads dQ before the first seed clear.
// GROUP-LABEL: tt.func private @backward(
// GROUP: %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : tensor<4xf32>
// GROUP-NOT: memref.alloc
// GROUP: scf.for
// GROUP-COUNT-20: tt.load
// GROUP: arith.mulf
// GROUP: scf.yield
// GROUP: gpu.barrier
// GROUP: scf.for
// GROUP-COUNT-24: tt.load
// GROUP-COUNT-4: tt.store {{.*}}, %[[ZERO]]
// GROUP: scf.yield
//
// VECTOR-LABEL: tt.func private @backward(
// VECTOR-SAME: %arg1: !tt.ptr<f32> {enzyme.written_elements = 32 : i64}
// VECTOR-NOT: memref.alloc
// VECTOR: scf.for
// VECTOR: tt.store
// VECTOR: tt.load
// VECTOR: "tt.reduce"{{.*}}axis = 1
// VECTOR: tt.store
// VECTOR: scf.yield
// VECTOR: gpu.barrier
// VECTOR: scf.for {{.*}}iter_args(%{{[^ ]+}} = %{{[^,]+}}, %[[ACC:[^ ]+]] = {{.*}}) -> (tensor<4x4xf32>, tensor<4xf32>)
// VECTOR: %[[Q:.*]] = tt.load
// VECTOR-NEXT: {{.*}} = arith.mulf %[[Q]],
// VECTOR: math.exp
// VECTOR: %[[SEED:.*]] = tt.load %[[PTR:[^ ]+]] :
// VECTOR: tt.store %[[PTR]],
// VECTOR: %[[DK:.*]] = "tt.reduce"{{.*}}axis = 1
// VECTOR: %[[DQ:.*]] = tt.load
// VECTOR-NEXT: %[[POS:.*]] = arith.mulf %[[Q]], %[[DQ]]
// VECTOR-NEXT: %[[NEG:.*]] = arith.mulf {{.*}}, %[[DK]]
// VECTOR-NEXT: %[[DELTA:.*]] = arith.subf %[[POS]], %[[NEG]]
// VECTOR-NEXT: %[[DG:.*]] = arith.addf %[[ACC]], %[[DELTA]]
// VECTOR: scf.yield %{{[^,]+}}, %[[DG]]

// SimpleGLA broadcasts one scale across both dimensions. A gradient of
// the final state contributes to the initial value of the scalar carry.
// SCALAR-LABEL: tt.func private @backward(
// SCALAR-NOT: memref.alloc
// SCALAR: %[[FINAL:.*]] = scf.for
// SCALAR: %[[TERMINAL:.*]] = tt.load {{.*}} : tensor<4x4x!tt.ptr<f32>>
// SCALAR: gpu.barrier
// SCALAR: %[[BOUNDARY:.*]] = arith.mulf %[[FINAL]], %[[TERMINAL]]
// SCALAR-NEXT: %[[ROWS:.*]] = "tt.reduce"(%[[BOUNDARY]]) {{.*}}axis = 1
// SCALAR: %[[INIT:.*]] = "tt.reduce"(%[[ROWS]]) {{.*}}axis = 0
// SCALAR: scf.for {{.*}}iter_args({{.*}} = %[[TERMINAL]], {{.*}} = %[[INIT]]) -> (tensor<4x4xf32>, f32)
// SCALAR: %[[DIFF:.*]] = arith.subf {{.*}} : tensor<4xf32>
// SCALAR-NEXT: %[[DS:.*]] = "tt.reduce"(%[[DIFF]]) {{.*}}axis = 0
// SCALAR: %[[DG:.*]] = arith.addf %{{[^,]+}}, %[[DS]] : f32
// SCALAR: scf.yield %{{[^,]+}}, %[[DG]] : tensor<4x4xf32>, f32

// An accumulating dQ includes an unknown previous value. When programs
// overlap, it can also include another program's contribution.
// KEEP-LABEL: tt.func private @backward(
// KEEP: memref.alloc{{.*}}memref<?xtensor<4x4xf32>>
// KEEP: enzyme.load
// KEEP: tt.elementwise_inline_asm
// SHARED-LABEL: tt.func private @backward(
// SHARED: memref.alloc{{.*}}memref<?xtensor<4x4xf32>>
// SHARED: enzyme.load
// SHARED: tt.atomic_rmw

tt.func public @vector(%q: !tt.ptr<f32>, %k: !tt.ptr<f32>, %v: !tt.ptr<f32>,
    %g: !tt.ptr<f32>, %o: !tt.ptr<f32>, %t: i32, %alpha: f32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %zero = arith.constant dense<0.0> : tensor<4x4xf32>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %coeff = tt.splat %alpha : f32 -> tensor<4xf32>
  %qs = tt.splat %q : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %ks = tt.splat %k : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %vs = tt.splat %v : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %os = tt.splat %o : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %last = scf.for %i = %c0 to %t step %c1 iter_args(%x = %zero) -> (tensor<4x4xf32>) : i32 {
    %step = arith.muli %i, %c4 : i32
    %base = tt.splat %step : i32 -> tensor<4xi32>
    %idx = arith.addi %base, %lane : tensor<4xi32>
    %pq = tt.addptr %qs, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pk = tt.addptr %ks, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pv = tt.addptr %vs, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %po = tt.addptr %os, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %qr = tt.load %pq : tensor<4x!tt.ptr<f32>>
    %qt = arith.mulf %qr, %coeff : tensor<4xf32>
    %kt = tt.load %pk : tensor<4x!tt.ptr<f32>>
    %vt = tt.load %pv : tensor<4x!tt.ptr<f32>>
    %gp = tt.splat %g : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %pg = tt.addptr %gp, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %log = tt.load %pg : tensor<4x!tt.ptr<f32>>
    %lg = tt.expand_dims %log {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %a = math.exp %lg : tensor<4x1xf32>
    %scale = tt.broadcast %a : tensor<4x1xf32> -> tensor<4x4xf32>
    %old = arith.mulf %x, %scale : tensor<4x4xf32>
    %k1 = tt.expand_dims %kt {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %v1 = tt.expand_dims %vt {axis = 0 : i32} : tensor<4xf32> -> tensor<1x4xf32>
    %kb = tt.broadcast %k1 : tensor<4x1xf32> -> tensor<4x4xf32>
    %vb = tt.broadcast %v1 : tensor<1x4xf32> -> tensor<4x4xf32>
    %b = arith.mulf %kb, %vb : tensor<4x4xf32>
    %y = arith.addf %old, %b : tensor<4x4xf32>
    %q1 = tt.expand_dims %qt {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %qb = tt.broadcast %q1 : tensor<4x1xf32> -> tensor<4x4xf32>
    %prod = arith.mulf %y, %qb : tensor<4x4xf32>
    %out = "tt.reduce"(%prod) <{axis = 0 : i32}> ({
    ^bb0(%l: f32, %r: f32):
      %sum = arith.addf %l, %r : f32
      tt.reduce.return %sum : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>
    tt.store %po, %out : tensor<4x!tt.ptr<f32>>
    scf.yield %y : tensor<4x4xf32>
  }
  tt.return
}

tt.func public @scalar(%q: !tt.ptr<f32>, %k: !tt.ptr<f32>, %v: !tt.ptr<f32>,
    %g: !tt.ptr<f32>, %o: !tt.ptr<f32>, %t: i32, %alpha: f32, %ht: !tt.ptr<f32>) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %zero = arith.constant dense<0.0> : tensor<4x4xf32>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %coeff = tt.splat %alpha : f32 -> tensor<4xf32>
  %qs = tt.splat %q : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %ks = tt.splat %k : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %vs = tt.splat %v : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %os = tt.splat %o : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %last:2 = scf.for %i = %c0 to %t step %c1 iter_args(%x = %zero, %gp = %g) -> (tensor<4x4xf32>, !tt.ptr<f32>) : i32 {
    %step = arith.muli %i, %c4 : i32
    %base = tt.splat %step : i32 -> tensor<4xi32>
    %idx = arith.addi %base, %lane : tensor<4xi32>
    %pq = tt.addptr %qs, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pk = tt.addptr %ks, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pv = tt.addptr %vs, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %po = tt.addptr %os, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %qr = tt.load %pq : tensor<4x!tt.ptr<f32>>
    %qt = arith.mulf %qr, %coeff : tensor<4xf32>
    %kt = tt.load %pk : tensor<4x!tt.ptr<f32>>
    %vt = tt.load %pv : tensor<4x!tt.ptr<f32>>
    %log = tt.load %gp : !tt.ptr<f32>
    %a = math.exp %log : f32
    %scale = tt.splat %a : f32 -> tensor<4x4xf32>
    %next = tt.addptr %gp, %c1 : !tt.ptr<f32>, i32
    %old = arith.mulf %x, %scale : tensor<4x4xf32>
    %k1 = tt.expand_dims %kt {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %v1 = tt.expand_dims %vt {axis = 0 : i32} : tensor<4xf32> -> tensor<1x4xf32>
    %kb = tt.broadcast %k1 : tensor<4x1xf32> -> tensor<4x4xf32>
    %vb = tt.broadcast %v1 : tensor<1x4xf32> -> tensor<4x4xf32>
    %b = arith.mulf %kb, %vb : tensor<4x4xf32>
    %y = arith.addf %old, %b : tensor<4x4xf32>
    %q1 = tt.expand_dims %qt {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %qb = tt.broadcast %q1 : tensor<4x1xf32> -> tensor<4x4xf32>
    %prod = arith.mulf %y, %qb : tensor<4x4xf32>
    %out = "tt.reduce"(%prod) <{axis = 0 : i32}> ({
    ^bb0(%l: f32, %r: f32):
      %sum = arith.addf %l, %r : f32
      tt.reduce.return %sum : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>
    tt.store %po, %out : tensor<4x!tt.ptr<f32>>
    scf.yield %y, %next : tensor<4x4xf32>, !tt.ptr<f32>
  }
  %linear = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
  %matrix = tt.reshape %linear : tensor<16xi32> -> tensor<4x4xi32>
  %h = tt.splat %ht : !tt.ptr<f32> -> tensor<4x4x!tt.ptr<f32>>
  %ptr = tt.addptr %h, %matrix : tensor<4x4x!tt.ptr<f32>>, tensor<4x4xi32>
  tt.store %ptr, %last#0 : tensor<4x4x!tt.ptr<f32>>
  tt.return
}

// With a column gate we can reuse o * do and v * dv. The output
// pointer must be disjoint, and the seed still gets cleared.
// COLUMN-LABEL: tt.func private @backward(
// COLUMN-NOT: memref.alloc
// COLUMN: %[[OUT:.*]] = tt.splat %arg8 :
// COLUMN: scf.for
// COLUMN: gpu.barrier
// COLUMN: scf.for {{.*}} -> (tensor<4x4xf32>, tensor<4xf32>)
// COLUMN: math.exp
// COLUMN: %[[DO:.*]] = tt.load %[[DP:[^ ]+]] :
// COLUMN: tt.store %[[DP]],
// COLUMN: %[[DV:.*]] = "tt.reduce"{{.*}}axis = 0
// COLUMN: %[[OPTR:.*]] = tt.addptr %[[OUT]],
// COLUMN-NEXT: %[[O:.*]] = tt.load %[[OPTR]]
// COLUMN-NEXT: %[[POS:.*]] = arith.mulf %[[DO]], %[[O]]
// COLUMN-NEXT: %[[NEG:.*]] = arith.mulf {{.*}}, %[[DV]]
// COLUMN-NEXT: %[[DELTA:.*]] = arith.subf %[[POS]], %[[NEG]]
// COLUMN-NEXT: %[[DG:.*]] = arith.addf {{.*}}, %[[DELTA]]
// COLUMN: scf.yield %{{[^,]+}}, %[[DG]]
// ALIAS-LABEL: tt.func private @backward(
// ALIAS: memref.alloc{{.*}}memref<?xtensor<4x4xf32>>
// ALIAS: enzyme.load

tt.func public @column(%q: !tt.ptr<f32>, %k: !tt.ptr<f32>, %v: !tt.ptr<f32>,
    %g: !tt.ptr<f32>, %o: !tt.ptr<f32>, %t: i32) {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %c4 = arith.constant 4 : i32
  %zero = arith.constant dense<0.0> : tensor<4x4xf32>
  %lane = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
  %qs = tt.splat %q : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %ks = tt.splat %k : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %vs = tt.splat %v : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %os = tt.splat %o : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
  %last = scf.for %i = %c0 to %t step %c1 iter_args(%x = %zero) -> (tensor<4x4xf32>) : i32 {
    %step = arith.muli %i, %c4 : i32
    %base = tt.splat %step : i32 -> tensor<4xi32>
    %idx = arith.addi %base, %lane : tensor<4xi32>
    %pq = tt.addptr %qs, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pk = tt.addptr %ks, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %pv = tt.addptr %vs, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %po = tt.addptr %os, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %qr = tt.load %pq : tensor<4x!tt.ptr<f32>>
    %kt = tt.load %pk : tensor<4x!tt.ptr<f32>>
    %vt = tt.load %pv : tensor<4x!tt.ptr<f32>>
    %gp = tt.splat %g : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %pg = tt.addptr %gp, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    %log = tt.load %pg : tensor<4x!tt.ptr<f32>>
    %lg = tt.expand_dims %log {axis = 0 : i32} : tensor<4xf32> -> tensor<1x4xf32>
    %a = math.exp %lg : tensor<1x4xf32>
    %scale = tt.broadcast %a : tensor<1x4xf32> -> tensor<4x4xf32>
    %old = arith.mulf %x, %scale : tensor<4x4xf32>
    %k1 = tt.expand_dims %kt {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %v1 = tt.expand_dims %vt {axis = 0 : i32} : tensor<4xf32> -> tensor<1x4xf32>
    %kb = tt.broadcast %k1 : tensor<4x1xf32> -> tensor<4x4xf32>
    %vb = tt.broadcast %v1 : tensor<1x4xf32> -> tensor<4x4xf32>
    %b = arith.mulf %kb, %vb : tensor<4x4xf32>
    %y = arith.addf %old, %b : tensor<4x4xf32>
    %q1 = tt.expand_dims %qr {axis = 1 : i32} : tensor<4xf32> -> tensor<4x1xf32>
    %qb = tt.broadcast %q1 : tensor<4x1xf32> -> tensor<4x4xf32>
    %prod = arith.mulf %y, %qb : tensor<4x4xf32>
    %out = "tt.reduce"(%prod) <{axis = 0 : i32}> ({
    ^bb0(%l: f32, %r: f32):
      %sum = arith.addf %l, %r : f32
      tt.reduce.return %sum : f32
    }) : (tensor<4x4xf32>) -> tensor<4xf32>
    tt.store %po, %out : tensor<4x!tt.ptr<f32>>
    scf.yield %y : tensor<4x4xf32>
  }
  tt.return
}
