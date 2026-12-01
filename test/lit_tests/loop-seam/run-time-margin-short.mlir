// RUN: rm -f %t.report
// RUN: enzymexlamlir-opt %s --loop-seam="flat-block-threads=128 report=%t.report" -o /dev/null
// RUN: FileCheck %s --input-file=%t.report

// A 4096 x 4096 five-point stencil that does not fit in L2 runs 1700 steps.
// The RL2 graph is cheaper per step, but with its one-time cost it does not
// beat R over the run by the target's margin, so R is chosen.

#alias_scope_domain = #llvm.alias_scope_domain<id = distinct[0]<>, description = "reactant$_Z19__device_stub__stepPKfPf">
#alias_scope = #llvm.alias_scope<id = distinct[1]<>, domain = #alias_scope_domain>
#alias_scope1 = #llvm.alias_scope<id = distinct[2]<>, domain = #alias_scope_domain>
module attributes {dlti.dl_spec = #dlti.dl_spec<!llvm.ptr<270> = dense<32> : vector<4xi64>, !llvm.ptr<271> = dense<32> : vector<4xi64>, !llvm.ptr<272> = dense<64> : vector<4xi64>, i64 = dense<64> : vector<2xi64>, i128 = dense<128> : vector<2xi64>, f80 = dense<128> : vector<2xi64>, !llvm.ptr = dense<64> : vector<4xi64>, i1 = dense<8> : vector<2xi64>, i8 = dense<8> : vector<2xi64>, i16 = dense<16> : vector<2xi64>, i32 = dense<32> : vector<2xi64>, f16 = dense<16> : vector<2xi64>, f64 = dense<64> : vector<2xi64>, f128 = dense<128> : vector<2xi64>, "dlti.endianness" = "little", "dlti.mangling_mode" = "e", "dlti.legal_int_widths" = array<i32: 8, 16, 32, 64>, "dlti.stack_alignment" = 128 : i64>, llvm.module_asm = [], llvm.target_triple = "x86_64-unknown-linux-gnu"} {
  llvm.module_flags [#llvm.mlir.module_flag<min, "PIC Level", 0 : i32>, #llvm.mlir.module_flag<max, "PIE Level", 2 : i32>, #llvm.mlir.module_flag<max, "uwtable", 2 : i32>, #llvm.mlir.module_flag<override, "nvvm-reflect-ftz", 0 : i32>, #llvm.mlir.module_flag<max, "frame-pointer", 2 : i32>]
  llvm.mlir.global external local_unnamed_addr @stderr() {addr_space = 0 : i32, alignment = 8 : i64} : !llvm.ptr
  llvm.mlir.global private unnamed_addr constant @".str"("cudaMalloc failed\0A\00") {addr_space = 0 : i32, alignment = 1 : i64, dso_local}
  llvm.mlir.global private unnamed_addr constant @".str.1"("CUDA error: %s\0A\00") {addr_space = 0 : i32, alignment = 1 : i64, dso_local}
  llvm.mlir.global private unnamed_addr constant @".str.2"("took %.0f\0A\00") {addr_space = 0 : i32, alignment = 1 : i64, dso_local}
  llvm.mlir.global private unnamed_addr constant @".str.3"("hash a %016llx b %016llx\0A\00") {addr_space = 0 : i32, alignment = 1 : i64, dso_local}
  llvm.func local_unnamed_addr @_Z3runiPfS_(%arg0: i32 {llvm.noundef}, %arg1: !llvm.ptr {llvm.noundef}, %arg2: !llvm.ptr {llvm.noundef}) attributes {dso_local, no_inline, no_signed_zeros_fp_math = true, passthrough = ["mustprogress", ["min-legal-vector-width", "0"], ["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "x86-64"]], target_cpu = "x86-64", target_features = #llvm.target_features<["+cmov", "+cx8", "+fxsr", "+mmx", "+sse", "+sse2", "+x87"]>, tune_cpu = "generic", uniform_work_group_size, uwtable_kind = #llvm.uwtableKind<async>} {
    %cst = arith.constant 2.000000e-01 : f32
    %c256 = arith.constant 256 : index
    %c1 = arith.constant 1 : index
    %c4096 = arith.constant 4096 : index
    %c16 = arith.constant 16 : index
    %0 = arith.constant 1700 : index
    %1:2 = affine.for %arg3 = 0 to %0 iter_args(%arg4 = %arg1, %arg5 = %arg2) -> (!llvm.ptr, !llvm.ptr) {
      %2 = "enzymexla.gpu_wrapper"(%c16, %c4096, %c1, %c256, %c1, %c1) ({
        affine.parallel (%arg6, %arg7) = (0, 0) to (4096, 4096) {
          llvm.intr.experimental.noalias.scope.decl #alias_scope
          llvm.intr.experimental.noalias.scope.decl #alias_scope1
          %3 = "enzymexla.pointer2memref"(%arg4) : (!llvm.ptr) -> memref<?xf32>
          %4 = affine.load %3[%arg7 + %arg6 * 4098 + 4099] : memref<?xf32>
          %5 = affine.load %3[%arg7 + %arg6 * 4098 + 4098] : memref<?xf32>
          %6 = affine.load %3[%arg7 + %arg6 * 4098 + 4100] : memref<?xf32>
          %7 = affine.load %3[%arg7 + %arg6 * 4098 + 1] : memref<?xf32>
          %8 = affine.load %3[%arg7 + %arg6 * 4098 + 8197] : memref<?xf32>
          %9 = arith.addf %5, %4 fastmath<fast> : f32
          %10 = arith.addf %9, %6 fastmath<fast> : f32
          %11 = arith.addf %10, %7 fastmath<fast> : f32
          %12 = arith.addf %11, %8 fastmath<fast> : f32
          %13 = arith.mulf %12, %cst fastmath<fast> : f32
          %14 = "enzymexla.pointer2memref"(%arg5) : (!llvm.ptr) -> memref<?xf32>
          affine.store %13, %14[%arg7 + %arg6 * 4098 + 4099] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {passthrough = ["mustprogress", "nofree", "norecurse", "nosync", ["no-trapping-math", "true"], ["polygeist.host_symbol", "_Z19__device_stub__stepPKfPf"], ["stack-protector-buffer-size", "8"], ["target-cpu", "sm_120"]], target_cpu = "sm_120", target_features = #llvm.target_features<["+ptx88"]>} : (index, index, index, index, index, index) -> index
      affine.yield %arg5, %arg4 : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
  llvm.func local_unnamed_addr @malloc(i64 {llvm.noundef}) -> (!llvm.ptr {llvm.noalias, llvm.noundef}) attributes {allocsize = array<i32: 0>, memory_effects = #llvm.memory_effects<other = none, argMem = none, inaccessibleMem = readwrite, errnoMem = write, targetMem0 = none, targetMem1 = none>, no_unwind, passthrough = ["mustprogress", "nofree", ["allockind", "9"], ["alloc-family", "malloc"], ["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "x86-64"]], sym_visibility = "private", target_cpu = "x86-64", target_features = #llvm.target_features<["+cmov", "+cx8", "+fxsr", "+mmx", "+sse", "+sse2", "+x87"]>, uniform_work_group_size, will_return}
  llvm.func local_unnamed_addr @fprintf(!llvm.ptr {llvm.nocapture, llvm.noundef}, !llvm.ptr {llvm.nocapture, llvm.noundef, llvm.readonly}, ...) -> (i32 {llvm.noundef}) attributes {no_unwind, passthrough = ["nofree", ["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "x86-64"]], sym_visibility = "private", target_cpu = "x86-64", target_features = #llvm.target_features<["+cmov", "+cx8", "+fxsr", "+mmx", "+sse", "+sse2", "+x87"]>, uniform_work_group_size}
  llvm.func local_unnamed_addr @cudaDeviceSynchronize() -> i32 attributes {passthrough = [["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "x86-64"]], sym_visibility = "private", target_cpu = "x86-64", target_features = #llvm.target_features<["+cmov", "+cx8", "+fxsr", "+mmx", "+sse", "+sse2", "+x87"]>, uniform_work_group_size}
  llvm.func local_unnamed_addr @cudaEventCreate(!llvm.ptr {llvm.noundef}) -> i32 attributes {passthrough = [["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "x86-64"]], sym_visibility = "private", target_cpu = "x86-64", target_features = #llvm.target_features<["+cmov", "+cx8", "+fxsr", "+mmx", "+sse", "+sse2", "+x87"]>, uniform_work_group_size}
  llvm.func local_unnamed_addr @cudaEventRecord(!llvm.ptr {llvm.noundef}, !llvm.ptr {llvm.noundef}) -> i32 attributes {passthrough = [["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "x86-64"]], sym_visibility = "private", target_cpu = "x86-64", target_features = #llvm.target_features<["+cmov", "+cx8", "+fxsr", "+mmx", "+sse", "+sse2", "+x87"]>, uniform_work_group_size}
  llvm.func local_unnamed_addr @cudaEventSynchronize(!llvm.ptr {llvm.noundef}) -> i32 attributes {passthrough = [["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "x86-64"]], sym_visibility = "private", target_cpu = "x86-64", target_features = #llvm.target_features<["+cmov", "+cx8", "+fxsr", "+mmx", "+sse", "+sse2", "+x87"]>, uniform_work_group_size}
  llvm.func local_unnamed_addr @cudaEventElapsedTime(!llvm.ptr {llvm.noundef}, !llvm.ptr {llvm.noundef}, !llvm.ptr {llvm.noundef}) -> i32 attributes {passthrough = [["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "x86-64"]], sym_visibility = "private", target_cpu = "x86-64", target_features = #llvm.target_features<["+cmov", "+cx8", "+fxsr", "+mmx", "+sse", "+sse2", "+x87"]>, uniform_work_group_size}
  llvm.func local_unnamed_addr @cudaGetLastError() -> i32 attributes {passthrough = [["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "x86-64"]], sym_visibility = "private", target_cpu = "x86-64", target_features = #llvm.target_features<["+cmov", "+cx8", "+fxsr", "+mmx", "+sse", "+sse2", "+x87"]>, uniform_work_group_size}
  llvm.func local_unnamed_addr @cudaGetErrorString(i32 {llvm.noundef}) -> !llvm.ptr attributes {passthrough = [["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "x86-64"]], sym_visibility = "private", target_cpu = "x86-64", target_features = #llvm.target_features<["+cmov", "+cx8", "+fxsr", "+mmx", "+sse", "+sse2", "+x87"]>, uniform_work_group_size}
  llvm.func local_unnamed_addr @printf(!llvm.ptr {llvm.nocapture, llvm.noundef, llvm.readonly}, ...) -> (i32 {llvm.noundef}) attributes {no_unwind, passthrough = ["nofree", ["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "x86-64"]], sym_visibility = "private", target_cpu = "x86-64", target_features = #llvm.target_features<["+cmov", "+cx8", "+fxsr", "+mmx", "+sse", "+sse2", "+x87"]>, uniform_work_group_size}
  llvm.func local_unnamed_addr @__isoc23_strtol(!llvm.ptr {llvm.noundef}, !llvm.ptr {llvm.noundef}, i32 {llvm.noundef}) -> i64 attributes {no_unwind, passthrough = [["no-trapping-math", "true"], ["stack-protector-buffer-size", "8"], ["target-cpu", "x86-64"]], sym_visibility = "private", target_cpu = "x86-64", target_features = #llvm.target_features<["+cmov", "+cx8", "+fxsr", "+mmx", "+sse", "+sse2", "+x87"]>, uniform_work_group_size}
}

// CHECK:       loop	_Z3runiPfS_:0	target=sm_120	iterations=1700	guarded=0
// CHECK-DAG:   plan	_Z3runiPfS_:0	chosen	construction=R k=2 tile=32,8 threads=256	47.6433
// CHECK-DAG:   plan	_Z3runiPfS_:0	-	construction=RL2 k=2 tile=32,8 threads=352 slab-rows=16 band=4 backpressure=4 protocol=graph slab-order=0	
// CHECK:       built	_Z3runiPfS_:0	R k=2 tile 32x8 threads 256	
