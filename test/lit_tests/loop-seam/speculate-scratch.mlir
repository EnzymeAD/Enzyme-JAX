// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='carries=true plan="construction=L2 slab-rows=128 band=4 backpressure=2 protocol=graph horizon=4 slab-order=0" obligations=true' -o /dev/null | FileCheck %s --check-prefix=LEDGER
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=L2 slab-rows=128 band=4 backpressure=2 protocol=graph horizon=4 slab-order=0" near-miss=unfilled-copies' -o /dev/null | FileCheck %s --check-prefix=UNFILLED
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=128 band=4 backpressure=2 protocol=graph horizon=4 slab-order=0" | FileCheck %s --check-prefix=GRAPH

// The loop of speculate-sinks.mlir with the row sums in even slots only. A
// band's last copy goes back over the whole buffer, so copies start filled.

#set = affine_set<(d0) : (d0 == 0)>
module {
  llvm.func @sparse_rows(%arg0: i32, %arg1: f32, %arg2: !llvm.ptr, %arg3: !llvm.ptr, %arg4: !llvm.ptr, %arg5: !llvm.ptr, %arg6: !llvm.ptr) -> i32 {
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
              affine.store %19, %20[%arg16 * 2] : memref<?xf32>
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
                %22 = affine.load %21[%arg17 * 2] : memref<?xf32>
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

// LEDGER:       carry c2 base 3, outside the state: producers p4, uses u6
// LEDGER:       verdict: accepted
// LEDGER:       obligation L6.bind#u5 discharged by template: the last record goes back over the base, which holds just the value read back
// LEDGER:       obligation L6.bind#u6 discharged by template: emitSpeculation fills every copy from the base before the first band and puts the copy of a band's last iteration back

// UNFILLED:     near miss unfilled-copies: applied
// UNFILLED-NEXT: verdict: rejected
// UNFILLED:     failed L6.bind#u6 legality failure (checkScratch): {{.*}}: base 3: after a band the copy of its last iteration goes back over bytes [0, 4092) of the base, but the copies start unfilled; the source leaves the bytes no iteration writes as they were at the loop's entry

// GRAPH-LABEL: llvm.func @sparse_rows
// The four copies, one per band iteration, are filled once before the bands.
// GRAPH:         %[[TAKEN:[0-9]+]]:3 = scf.if
// GRAPH:           enzymexla.gpu_try_alloc %c16368
// GRAPH:         scf.for %[[I:.+]] = %{{.+}} to %c4{{(_[0-9]+)?}} step
// GRAPH:           %[[AT:.+]] = arith.muli %[[I]], %c4092
// GRAPH:           llvm.getelementptr %[[TAKEN]]#2
// GRAPH:           enzymexla.memcpy {{.+}}, %c4092{{(_[0-9]+)?}} :
// GRAPH:         scf.while
// After a band, the last iteration's copy goes back over the buffer.
// GRAPH:           llvm.getelementptr %[[TAKEN]]#2
// GRAPH:           enzymexla.memcpy {{.+}}, %c4092{{(_[0-9]+)?}} :
// GRAPH:         loop_seam.candidate = "L2 slabs of 128 rows, band 4, backpressure 2, graph without slab order, in speculative bands of 4"
