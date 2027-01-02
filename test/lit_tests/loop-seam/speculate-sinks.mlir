// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis -o /dev/null | FileCheck %s --check-prefix=FACTS
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=128 band=4 backpressure=2 protocol=graph horizon=4 slab-order=0" | FileCheck %s --check-prefix=GRAPH
// RUN: rm -f %t.capture
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=128 band=4 backpressure=2 protocol=graph horizon=4 slab-order=0 capture-after=1 report=%t.capture" -o /dev/null
// RUN: FileCheck %s --check-prefix=REPORT --input-file=%t.capture
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=L2 slab-rows=128 band=4 backpressure=2 protocol=graph horizon=4 slab-order=0 capture-after=1" steps=13' -o /dev/null | FileCheck %s --check-prefix=CAPTURE1
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=L2 slab-rows=128 band=4 backpressure=2 protocol=graph horizon=4 slab-order=0 capture-after=2305843009213693952" steps=13' -o /dev/null | FileCheck %s --check-prefix=NEVER
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=128 band=4 backpressure=2 protocol=graph horizon=4 slab-order=0 capture-after=2305843009213693952" | FileCheck %s --check-prefix=NEVERIR
// RUN: rm -f %t.slabs
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=128 band=4 backpressure=2 protocol=graph horizon=4 slab-order=0 capture-after=1 plain-bands=slabs report=%t.slabs" -o /dev/null
// RUN: FileCheck %s --check-prefix=REPORTSLABS --input-file=%t.slabs
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=L2 slab-rows=128 band=4 backpressure=2 protocol=graph horizon=4 slab-order=0 capture-after=1 plain-bands=slabs" steps=13' -o /dev/null | FileCheck %s --check-prefix=CAPTURE1SLABS

// The loop of speculate.mlir with the row sums taken first, over the state the
// step starts from, so the stencil depends on no slab of them.

#set = affine_set<(d0) : (d0 == 0)>
module {
  llvm.func @norm_first(%arg0: i32, %arg1: f32, %arg2: !llvm.ptr, %arg3: !llvm.ptr, %arg4: !llvm.ptr, %arg5: !llvm.ptr, %arg6: !llvm.ptr) -> i32 {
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
        %13 = "enzymexla.gpu_wrapper"(%c512, %c1, %c1, %c32, %c1, %c1) ({
          affine.parallel (%arg16, %arg17) = (0, 0) to (512, 32) {
            affine.if #set(%arg17) {
              %19 = affine.parallel (%arg18) = (0) to (512) reduce ("addf") -> (f32) {
                %23 = "enzymexla.pointer2memref"(%arg8) : (!llvm.ptr) -> memref<?xf32>
                %24 = affine.load %23[%arg18 + %arg16 * 514 + 515] : memref<?xf32>
                %26 = arith.mulf %24, %24 fastmath<fast> : f32
                affine.yield %26 : f32
              }
              %20 = "enzymexla.pointer2memref"(%arg4) : (!llvm.ptr) -> memref<?xf32>
              affine.store %19, %20[%arg16] : memref<?xf32>
            }
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %14 = "enzymexla.gpu_wrapper"(%c512, %c1, %c1, %c512, %c1, %c1) ({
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

// FACTS:      loop-seam: @norm_first loop 0 (affine.for)
// FACTS:        kernels 2 to 2 run after the slabs of a step, over the whole domain
// FACTS-NEXT:   private to a step: base {{[0-9]+}} base {{[0-9]+}}

// GRAPH-LABEL: llvm.func @norm_first
// GRAPH:         enzymexla.gpu_graph_capture
// The row sums wait for the stencil's slab before them, the capacity edge
// and the slab order, which they keep although the plan drops it.
// GRAPH:           enzymexla.gpu_capture_dependencies %{{.+}}, %{{.+}}[%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}] :
// GRAPH:           "enzymexla.gpu_wrapper"(%c128{{.*}}, %c32
// GRAPH:           enzymexla.gpu_capture_record
// GRAPH:           enzymexla.gpu_capture_dependencies
// GRAPH:           "enzymexla.gpu_wrapper"(%c128{{.*}}, %c512
// GRAPH:           enzymexla.gpu_capture_record
// The total waits on each kernel's last slab, and through slab order on all.
// GRAPH:           enzymexla.gpu_capture_dependencies %{{.+}}, %{{.+}}[%{{[^,]+}}, %{{[^,]+}}] :
// GRAPH:           "enzymexla.gpu_wrapper"(%c1{{(_[0-9]+)?}}, %c1{{(_[0-9]+)?}}, %c1{{(_[0-9]+)?}}, %c32
// GRAPH:         loop_seam.candidate = "L2 slabs of 128 rows, band 4, backpressure 2, graph without slab order, in speculative bands of 4"

// REPORT: plan{{.*}}chosen{{.*}}horizon=4 capture-after=1{{[[:space:]]}}
// CAPTURE1: speculative band 1 [4, 8) {switch: whole-domain speculative bands to the captured band
// With plain-bands=slabs, bands without the graph run over slabs on the stream.
// REPORTSLABS: plan{{.*}}chosen{{.*}}horizon=4 capture-after=1 plain-bands=slabs{{[[:space:]]}}
// CAPTURE1SLABS: speculative band 1 [4, 8) {switch: speculative bands over slabs on the stream to the captured band
// Capture after 2^61 bands of 4 is past int64 in iterations and saturates to
// INT64_MAX, which no run reaches, so neither the check nor the IR captures.
// NEVER-NOT: captured band
// NEVERIR: arith.cmpi sge, %{{.*}}, %c9223372036854775807 : index
