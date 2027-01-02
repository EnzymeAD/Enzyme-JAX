// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis="candidates=true" -o /dev/null | FileCheck %s --check-prefix=FACTS
// RUN: enzymexlamlir-opt %s --loop-seam | FileCheck %s --check-prefix=IR

// The loop of speculate.mlir with noalias pointers, so the bases are disjoint
// without a run-time check, and the row sums at an unbounded run-time offset.

#set = affine_set<(d0) : (d0 == 0)>
module {
  llvm.func @run_until(%arg0: i32, %arg1: f32, %arg2: !llvm.ptr {llvm.noalias}, %arg3: !llvm.ptr {llvm.noalias}, %arg4: !llvm.ptr {llvm.noalias}, %arg5: !llvm.ptr {llvm.noalias}, %arg6: !llvm.ptr {llvm.noalias}, %offi: i64) -> i32 {
    %off = arith.index_cast %offi : i64 to index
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
            %27 = arith.mulf %26, %cst_0 fastmath<fast> : f32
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
              affine.store %19, %20[%arg16 + symbol(%off)] : memref<?xf32>
            }
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %15 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
          affine.parallel (%arg16) = (0) to (32) {
            affine.if #set(%arg16) {
              %19 = affine.parallel (%arg17) = (0) to (512) reduce ("addf") -> (f32) {
                %21 = "enzymexla.pointer2memref"(%arg4) : (!llvm.ptr) -> memref<?xf32>
                %22 = affine.load %21[%arg17 + symbol(%off)] : memref<?xf32>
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

// Slab bands need a per-iteration row-sum copy, impossible for unbounded bytes.
// FACTS:        bytes of base 3: [-9223372036854775808, 9223372036854775807)
// FACTS:        bases disjoint: proven
// FACTS:        no kernels after the slabs: the bytes of base 3 a step uses are not bounded
// FACTS-NOT:    best L2:
// FACTS:        chosen: G whole domain in speculative bands of {{[0-9]+}}

// Whole-domain speculation allocates only records and the checkpoint.
// IR-LABEL: llvm.func @run_until
// IR:           scf.if
// IR-NEXT:        arith.constant
// IR-NEXT:        enzymexla.gpu_try_alloc %c{{[0-9]+}}{{(_[0-9]+)?}} : <1>
// IR-NEXT:        arith.constant
// IR-NEXT:        enzymexla.gpu_try_alloc %c{{[0-9]+}}{{(_[0-9]+)?}} : <1>
// IR-NEXT:        scf.yield
// IR-NOT:       enzymexla.gpu_try_alloc
// IR:           loop_seam.candidate = "G whole domain in speculative bands of
