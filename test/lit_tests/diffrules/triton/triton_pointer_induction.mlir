// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt | FileCheck %s
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-triton-opt,enzyme-wrap{infn=hgrn outfn=hgrn_bwd argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,enzyme-triton-opt{function=hgrn_bwd noalias-args=0,2,4 gradient-args=1,3,5 gradient-grid=128,1,1 gradient-constants=6,1024 fp32-atomic-ftz=true cuda-atomic-add=true},lower-enzyme-triton,canonicalize)" | FileCheck %s --check-prefix=AD --implicit-check-not=tt.atomic_rmw
// The same VJP should use only the state tape when the pointer stride is a launch argument.
// RUN: sed 's/%arg3: i32)/%arg3: i32, %%pitch: i32)/;s/%cst_0 = arith.constant dense<512> : tensor<32xi32>/%cst_0 = tt.splat %%pitch : i32 -> tensor<32xi32>/' %s | enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-triton-opt,enzyme-wrap{infn=hgrn outfn=hgrn_bwd argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const,enzyme_const mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,enzyme-triton-opt{function=hgrn_bwd noalias-args=0,2,4 gradient-args=1,3,5 gradient-grid=128,1,1 gradient-constants=6,1024,7,512 fp32-atomic-ftz=true cuda-atomic-add=true},lower-enzyme-triton,canonicalize)" | FileCheck %s --check-prefix=AD --implicit-check-not=tt.atomic_rmw
// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(enzyme-triton-opt,enzyme-wrap{infn=hgrn outfn=hgrn_bwd argTys=enzyme_dup,enzyme_dup,enzyme_dup,enzyme_const mode=ReverseModeCombined},canonicalize,remove-unnecessary-enzyme-ops,canonicalize,enzyme-triton-opt{function=hgrn_bwd noalias-args=0,2,4 gradient-args=1,3,5 gradient-grid=128,1,1 gradient-constants=6,1024 zeroed-args=1,3 fp32-atomic-ftz=true schedule-loop-loads=3 cuda-atomic-add=true},lower-enzyme-triton,canonicalize)" | FileCheck %s --check-prefix=GROUP --implicit-check-not=tt.atomic_rmw

// FLA fused recurrent HGRN, B=8, T=1024, D=512, BD=32. The three
// pointers advance by D each step. Only the FP32 state is recurrent.
// CHECK-LABEL: tt.func public @hgrn(
// CHECK: scf.for %[[IV:[a-zA-Z0-9_]+]] = {{.*}} -> (tensor<32xf32>)
// CHECK: %[[T:.*]] = arith.extsi %[[IV]] : i32 to i64
// CHECK: %[[OFFSET:.*]] = arith.muli %[[T]], {{.*}} : i64
// CHECK: %[[DELTA:.*]] = tt.splat %[[OFFSET]] : i64 -> tensor<32xi64>
// CHECK: %[[X:.*]] = tt.addptr {{.*}}, %[[DELTA]] : tensor<32x!tt.ptr<bf16>>, tensor<32xi64>
// CHECK: tt.load %[[X]],
// CHECK: tt.load
// CHECK: tt.store
// CHECK: scf.yield %{{[^ ]+}} : tensor<32xf32>

// The 32 x 1024 FP32 states are the only tape. Replay the gate load
// and let the existing writer analysis prove both gradient updates.
// AD-LABEL: tt.func private @hgrn_bwd(
// AD-NOT: ttg.global_scratch_alloc
// AD: ttg.global_scratch_alloc {{.*}}nbytes = 131072 : i32{{.*}} : !tt.ptr<f32>
// AD-NOT: ttg.global_scratch_alloc
// AD: scf.for
// AD: scf.for
// AD: tt.store
// AD: tt.store
// AD: tt.store
// AD: tt.return
//
// The loop requests 16 iterations in flight, overriding three at launch.
// All input loads precede the first update. The tail keeps the original step.
// GROUP-LABEL: tt.func private @hgrn_bwd(
// GROUP: scf.for {{.*}}step %c16_i32
// GROUP-COUNT-32: tt.load
// GROUP: math.exp
// GROUP: scf.yield
// GROUP: scf.for {{.*}}step %c1_i32
// GROUP: gpu.barrier
// GROUP: scf.for {{.*}}step %c16_i32
// GROUP-COUNT-48: tt.load
// GROUP: gpu.barrier
// GROUP-NEXT: tt.store
// GROUP-COUNT-15: gpu.barrier
// GROUP: scf.yield
// GROUP: scf.for {{.*}}step %c1_i32
// GROUP: gpu.barrier
// GROUP-NEXT: tt.store
// GROUP: tt.return
module {
  tt.func public @hgrn(%arg0: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg1: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg2: !tt.ptr<bf16> {tt.divisibility = 16 : i32}, %arg3: i32) attributes {noinline = false} {
    %c32_i64 = arith.constant 32 : i64
    %c512_i64 = arith.constant 512 : i64
    %cst = arith.constant dense<512> : tensor<32xi64>
    %c1024_i32 = arith.constant 1024 : i32
    %cst_0 = arith.constant dense<512> : tensor<32xi32>
    %c16_i64 = arith.constant 16 : i64
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %cst_1 = arith.constant dense<0.000000e+00> : tensor<32xbf16>
    %cst_2 = arith.constant dense<0.000000e+00> : tensor<32xf32>
    %0 = tt.get_program_id x : i32
    %1 = arith.extsi %0 : i32 to i64
    %2 = arith.remsi %1, %c16_i64 : i64
    %3 = arith.divsi %1, %c16_i64 : i64
    %4 = arith.extsi %arg3 : i32 to i64
    %5 = arith.muli %3, %4 : i64
    %6 = arith.muli %2, %c32_i64 : i64
    %7 = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32>
    %8 = arith.extsi %7 : tensor<32xi32> to tensor<32xi64>
    %9 = tt.splat %6 : i64 -> tensor<32xi64>
    %10 = arith.addi %9, %8 : tensor<32xi64>
    %11 = arith.cmpi slt, %10, %cst : tensor<32xi64>
    %12 = arith.muli %5, %c512_i64 : i64
    %13 = tt.addptr %arg0, %12 : !tt.ptr<bf16>, i64
    %14 = tt.splat %13 : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %15 = tt.addptr %14, %10 : tensor<32x!tt.ptr<bf16>>, tensor<32xi64>
    %16 = tt.addptr %arg1, %12 : !tt.ptr<bf16>, i64
    %17 = tt.splat %16 : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %18 = tt.addptr %17, %10 : tensor<32x!tt.ptr<bf16>>, tensor<32xi64>
    %19 = tt.addptr %arg2, %12 : !tt.ptr<bf16>, i64
    %20 = tt.splat %19 : !tt.ptr<bf16> -> tensor<32x!tt.ptr<bf16>>
    %21 = tt.addptr %20, %10 : tensor<32x!tt.ptr<bf16>>, tensor<32xi64>
    %22 = arith.minsi %arg3, %c1024_i32 : i32
    %23:4 = scf.for %arg4 = %c0_i32 to %22 step %c1_i32 iter_args(%arg5 = %15, %arg6 = %18, %arg7 = %21, %arg8 = %cst_2) -> (tensor<32x!tt.ptr<bf16>>, tensor<32x!tt.ptr<bf16>>, tensor<32x!tt.ptr<bf16>>, tensor<32xf32>)  : i32 {
      %24 = tt.load %arg5, %11, %cst_1 : tensor<32x!tt.ptr<bf16>>
      %25 = arith.extf %24 : tensor<32xbf16> to tensor<32xf32>
      %26 = tt.load %arg6, %11, %cst_1 : tensor<32x!tt.ptr<bf16>>
      %27 = arith.extf %26 : tensor<32xbf16> to tensor<32xf32>
      %28 = math.exp %27 : tensor<32xf32>
      %29 = arith.mulf %28, %arg8 : tensor<32xf32>
      %30 = arith.addf %29, %25 : tensor<32xf32>
      %31 = arith.truncf %30 : tensor<32xf32> to tensor<32xbf16>
      tt.store %arg7, %31, %11 : tensor<32x!tt.ptr<bf16>>
      %32 = tt.addptr %arg5, %cst_0 : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
      %33 = tt.addptr %arg6, %cst_0 : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
      %34 = tt.addptr %arg7, %cst_0 : tensor<32x!tt.ptr<bf16>>, tensor<32xi32>
      scf.yield %32, %33, %34, %30 : tensor<32x!tt.ptr<bf16>>, tensor<32x!tt.ptr<bf16>>, tensor<32x!tt.ptr<bf16>>, tensor<32xf32>
    } {tt.num_stages = 16 : i32}
    tt.return
  }

  // SimpleGLA advances a scalar log-gate pointer by the head count.
  // CHECK-LABEL: tt.func @scalar(
  // CHECK: scf.for %[[STEP:.*]] = {{.*}} iter_args({{.*}}) -> (f32)
  // CHECK: %[[TIME:.*]] = arith.extsi %[[STEP]] : i32 to i64
  // CHECK: %[[DIST:.*]] = arith.muli %[[TIME]], {{.*}} : i64
  // CHECK: %[[GATE:.*]] = tt.addptr {{.*}}, %[[DIST]] : !tt.ptr<f32>, i64
  // CHECK: tt.load %[[GATE]]
  // CHECK: scf.yield {{.*}} : f32
  tt.func @scalar(%p: !tt.ptr<f32>, %out: !tt.ptr<f32>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %stride = arith.constant 8 : i32
    %zero = arith.constant 0.0 : f32
    %r:2 = scf.for %t = %c0 to %n step %c1 iter_args(%ptr = %p, %acc = %zero) -> (!tt.ptr<f32>, f32) : i32 {
      %g = tt.load %ptr : !tt.ptr<f32>
      %val = arith.addf %acc, %g : f32
      %next = tt.addptr %ptr, %stride : !tt.ptr<f32>, i32
      scf.yield %next, %val : !tt.ptr<f32>, f32
    }
    tt.store %out, %r#1 : !tt.ptr<f32>
    tt.return
  }

  // A live final pointer and a per-lane stride both retain their carries.
  // CHECK-LABEL: tt.func @keep(
  // CHECK: %[[LOOP:.*]]:2 = scf.for {{.*}} -> (tensor<32x!tt.ptr<f32>>, tensor<32x!tt.ptr<f32>>)
  // CHECK: scf.yield
  // CHECK: tt.store %[[LOOP]]#0,
  tt.func @keep(%p: tensor<32x!tt.ptr<f32>>, %q: tensor<32x!tt.ptr<f32>>, %stride: tensor<32xi32>, %n: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %d = arith.constant dense<512> : tensor<32xi32>
    %zero = arith.constant dense<0.0> : tensor<32xf32>
    %r:2 = scf.for %t = %c0 to %n step %c1 iter_args(%a = %p, %b = %q) -> (tensor<32x!tt.ptr<f32>>, tensor<32x!tt.ptr<f32>>) : i32 {
      tt.store %b, %zero : tensor<32x!tt.ptr<f32>>
      %u = tt.addptr %a, %d : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
      %v = tt.addptr %b, %stride : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
      scf.yield %u, %v : tensor<32x!tt.ptr<f32>>, tensor<32x!tt.ptr<f32>>
    }
    tt.store %r#0, %zero : tensor<32x!tt.ptr<f32>>
    tt.return
  }
}
