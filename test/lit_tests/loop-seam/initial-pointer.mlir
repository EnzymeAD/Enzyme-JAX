// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis -o /dev/null | FileCheck %s --check-prefix=FACTS
// RUN: enzymexlamlir-opt %s --loop-seam | FileCheck %s --check-prefix=IR

// An initial pointer names one buffer in every iteration, so it has no parity.

#set = affine_set<(d0) : (d0 == 0)>
module {
  // a[i + 100] reads slots no iteration writes.
  llvm.func @fixed_read(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %half = arith.constant 5.000000e-01 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i) = (0) to (32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %fix = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xf32>
          %l = affine.load %in[%i] : memref<?xf32>
          %h = affine.load %in[%i + 2] : memref<?xf32>
          %x = affine.load %fix[%i + 100] : memref<?xf32>
          %s = arith.addf %l, %h : f32
          %m = arith.mulf %s, %half : f32
          %v = arith.addf %m, %x : f32
          affine.store %v, %out[%i + 1] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  // The loop stops below a residual tolerance. The stencil reads its output
  // slot through %arg3, the second buffer's initial pointer, so restoring only
  // F^t's buffer could leave a speculative write visible to replay.
  llvm.func @guarded_fixed_read(%arg0: i32, %arg1: f32, %arg2: !llvm.ptr, %arg3: !llvm.ptr, %arg4: !llvm.ptr, %arg5: !llvm.ptr, %arg6: !llvm.ptr) -> i32 {
    %cst = arith.constant 0x7F800000 : f32
    %c512 = arith.constant 512 : index
    %c1 = arith.constant 1 : index
    %c32 = arith.constant 32 : index
    %c4 = arith.constant 4 : index
    %cst_0 = arith.constant 2.500000e-01 : f32
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %0 = ub.poison : i32
    %1 = ub.poison : f32
    %true = arith.constant true
    %false = arith.constant false
    %alloca = memref.alloca() alignment = 4 : memref<1xf32>
    %2 = arith.cmpi sgt, %arg0, %c0_i32 : i32
    %3 = arith.index_cast %arg0 : i32 to index
    affine.store %cst, %alloca[0] : memref<1xf32>
    %4:8 = affine.for %arg7 = 0 to %3 iter_args(%arg8 = %arg2, %arg9 = %arg3, %arg10 = %c0_i32, %arg11 = %arg3, %arg12 = %arg2, %arg13 = %0, %arg14 = %1, %arg15 = %true) -> (!llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i32, f32, i1) {
      %8 = arith.select %arg15, %arg9, %arg11 : !llvm.ptr
      %9 = arith.select %arg15, %arg8, %arg12 : !llvm.ptr
      %10 = arith.addi %arg10, %c1_i32 overflow<nsw, nuw> : i32
      %11 = arith.select %arg15, %10, %arg13 : i32
      %12:2 = scf.if %arg15 -> (f32, i1) {
        %13 = "enzymexla.gpu_wrapper"(%c512, %c1, %c1, %c512, %c1, %c1) ({
          affine.parallel (%arg16, %arg17) = (0, 0) to (512, 512) {
            %19 = "enzymexla.pointer2memref"(%arg8) : (!llvm.ptr) -> memref<?xf32>
            %20 = affine.load %19[%arg17 + %arg16 * 514 + 514] : memref<?xf32>
            %21 = affine.load %19[%arg17 + %arg16 * 514 + 516] : memref<?xf32>
            %22 = affine.load %19[%arg17 + %arg16 * 514 + 1] : memref<?xf32>
            %23 = affine.load %19[%arg17 + %arg16 * 514 + 1029] : memref<?xf32>
            %24 = arith.addf %21, %20 fastmath<fast> : f32
            %25 = arith.addf %24, %22 fastmath<fast> : f32
            %26 = arith.addf %25, %23 fastmath<fast> : f32
            %m = arith.mulf %26, %cst_0 fastmath<fast> : f32
            %fx = "enzymexla.pointer2memref"(%arg3) : (!llvm.ptr) -> memref<?xf32>
            %old = affine.load %fx[%arg17 + %arg16 * 514 + 515] : memref<?xf32>
            %27 = arith.addf %m, %old fastmath<fast> : f32
            %28 = "enzymexla.pointer2memref"(%arg9) : (!llvm.ptr) -> memref<?xf32>
            affine.store %27, %28[%arg17 + %arg16 * 514 + 515] : memref<?xf32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %14 = "enzymexla.gpu_wrapper"(%c512, %c1, %c1, %c32, %c1, %c1) ({
          affine.parallel (%arg16, %arg17) = (0, 0) to (512, 32) {
            affine.if #set(%arg17) {
              %19 = affine.parallel (%arg18) = (0) to (512) reduce ("addf") -> (f32) {
                %21 = "enzymexla.pointer2memref"(%arg9) : (!llvm.ptr) -> memref<?xf32>
                %22 = affine.load %21[%arg18 + %arg16 * 514 + 515] : memref<?xf32>
                %23 = "enzymexla.pointer2memref"(%arg8) : (!llvm.ptr) -> memref<?xf32>
                %24 = affine.load %23[%arg18 + %arg16 * 514 + 515] : memref<?xf32>
                %25 = arith.subf %22, %24 fastmath<fast> : f32
                %26 = arith.mulf %25, %25 fastmath<fast> : f32
                affine.yield %26 : f32
              }
              %20 = "enzymexla.pointer2memref"(%arg4) : (!llvm.ptr) -> memref<?xf32>
              affine.store %19, %20[%arg16] : memref<?xf32>
            }
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %15 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
          affine.parallel (%arg16) = (0) to (32) {
            affine.if #set(%arg16) {
              %19 = affine.parallel (%arg17) = (0) to (512) reduce ("addf") -> (f32) {
                %21 = "enzymexla.pointer2memref"(%arg4) : (!llvm.ptr) -> memref<?xf32>
                %22 = affine.load %21[%arg17] : memref<?xf32>
                affine.yield %22 : f32
              }
              %20 = "enzymexla.pointer2memref"(%arg5) : (!llvm.ptr) -> memref<?xf32>
              affine.store %19, %20[0] : memref<?xf32>
            }
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %16 = "enzymexla.pointer2memref"(%arg5) : (!llvm.ptr) -> memref<?xf32, 1>
        enzymexla.memcpy  %alloca, %16, %c4 : memref<1xf32>, memref<?xf32, 1>
        %17 = affine.load %alloca[0] : memref<1xf32>
        %18 = arith.cmpf ogt, %17, %arg1 fastmath<fast> : f32
        scf.yield %17, %18 : f32, i1
      } else {
        scf.yield %arg14, %false : f32, i1
      }
      affine.yield %8, %9, %11, %8, %9, %11, %12#0, %12#1 : !llvm.ptr, !llvm.ptr, i32, !llvm.ptr, !llvm.ptr, i32, f32, i1
    }
    %5 = arith.select %2, %4#5, %c0_i32 : i32
    %6 = arith.select %2, %4#6, %cst : f32
    %7 = "enzymexla.pointer2memref"(%arg6) : (!llvm.ptr) -> memref<?xf32>
    affine.store %6, %7[0] : memref<?xf32>
    llvm.return %5 : i32
  }
}

// FACTS:      loop-seam: @fixed_read loop 0 (scf.for)
// FACTS-NEXT:   rejected: a kernel accesses an exchanged buffer through its initial pointer instead of the iterator argument
// FACTS:      loop-seam: @guarded_fixed_read loop 0 (affine.for)
// FACTS-NEXT:   rejected: a kernel accesses an exchanged buffer through its initial pointer instead of the iterator argument

// Both loops remain unchanged.
// IR-LABEL: llvm.func @fixed_read
// IR-NOT:     scf.if
// IR:         scf.for {{.*}} iter_args(%{{.*}} = %arg1, %{{.*}} = %arg2)
// IR-COUNT-1: enzymexla.gpu_wrapper
// IR-NOT:     enzymexla.gpu_wrapper
// IR-LABEL: llvm.func @guarded_fixed_read
// IR-NOT:     scf.if
// IR-NOT:     enzymexla.gpu_try_alloc
// IR:         affine.for
// IR-COUNT-3: enzymexla.gpu_wrapper
// IR-NOT:     enzymexla.gpu_wrapper
