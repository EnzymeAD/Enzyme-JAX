// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis="candidates=true" -o /dev/null | FileCheck %s --check-prefix=FACTS
// RUN: enzymexlamlir-opt %s --loop-seam="construction=G horizon=8 protocol=stream" | FileCheck %s --check-prefix=SPEC
// RUN: enzymexlamlir-opt %s --loop-seam="construction=G horizon=8 protocol=graph" | FileCheck %s --check-prefix=WHOLE
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=G horizon=8 protocol=graph" obligations=true' -o /dev/null | FileCheck %s --check-prefix=WHOLELEDGER
// RUN: enzymexlamlir-opt %s --loop-seam="construction=G horizon=8 verbose=true" -o /dev/null 2>&1 | FileCheck %s --check-prefix=PICK
// RUN: enzymexlamlir-opt %s --loop-seam="horizon=8 verbose=true" -o /dev/null 2>&1 | FileCheck %s --check-prefix=PICK-AUTO
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=128 band=4 protocol=stream horizon=8" | FileCheck %s --check-prefix=SLABS
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=128 band=4 backpressure=2 protocol=graph horizon=4 slab-order=0" | FileCheck %s --check-prefix=GRAPH
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=128 band=4 backpressure=2 protocol=graph horizon=4 slab-order=0 plain-bands=slabs" | FileCheck %s --check-prefix=PLAIN
// RUN: rm -f %t.odd
// RUN: enzymexlamlir-opt %s --loop-seam="construction=G horizon=3 report=%t.odd" -o /dev/null
// RUN: FileCheck %s --check-prefix=ODD --input-file=%t.odd

// A counted loop carries a flag guarding the stencil and two reductions. Each
// active step reads the residual back to update the flag.

#set = affine_set<(d0) : (d0 == 0)>
module {
  llvm.func @run_until(%arg0: i32, %arg1: f32, %arg2: !llvm.ptr, %arg3: !llvm.ptr, %arg4: !llvm.ptr, %arg5: !llvm.ptr, %arg6: !llvm.ptr) -> i32 {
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

// FACTS:      loop-seam: @run_until loop 0 (affine.for)
// FACTS-NEXT:   form: for, logical iterations per host iteration: 1
// FACTS-NEXT:   error checks: 0
// FACTS-NEXT:   runs while a decision holds: 4 bytes of base 2 read back every iteration
// FACTS-NEXT:   state: buffer 0 = argument 2, buffer 1 = argument 3
// FACTS-NEXT:   base 2: argument 5, other
// FACTS-NEXT:   base 3: argument 4, other
// FACTS:        state writes injective and unconditional: yes
// Each step writes the row sums and the residual before reading them.
// FACTS-NEXT:   replayable from a checkpoint of the buffer holding version t: yes
// Which bytes a step writes does not depend on data.
// FACTS-NEXT:   writes the same bytes every iteration: yes
// The total reads every row sum, so it waits for all slabs of its step.
// FACTS:        kernels 2 to 2 run after the slabs of a step, over the whole domain
// FACTS-NEXT:   private to a step: base 2 base 3
// The trip count is a run-time value, so the pick minimizes the worst relative
// loss to the best plan on run lengths from the first where speculation wins.
// FACTS:        best speculative: G whole domain in speculative bands of 32,
// FACTS:        best L2: L2 slabs of {{[0-9]+}} rows, band {{[0-9]+}}, backpressure {{[0-9]}}, graph{{( without slab order)?}}, in speculative bands of {{[0-9]+}},
// FACTS:        chosen: L2 slabs of {{[0-9]+}} rows, band {{[0-9]+}}, backpressure {{[0-9]}}, graph{{( without slab order)?}}, in speculative bands of {{[0-9]+}}
// FACTS-NEXT:   a stop inside a band: about {{[0-9]+}} us
// FACTS-NEXT:   band length: loses at most {{[0-9.]+}}% to the best one on runs of {{[0-9]+}} to 1048576 (trip count unknown) logical iterations

// SLABS-LABEL: llvm.func @run_until
// Allocate eight records, the checkpoint, and eight 2048-byte row-sum copies.
// SLABS:         %[[TAKEN:[0-9]+]]:3 = scf.if
// SLABS:           enzymexla.gpu_try_alloc %c32{{.*}} : <1>
// SLABS:           enzymexla.gpu_try_alloc %c1056776{{.*}} : <1>
// SLABS:           enzymexla.gpu_try_alloc %c16384{{.*}} : <1>
// Fill the checkpoint once. The stencil and row sums run over 128-row slabs,
// each step's row sums in their own copy.
// SLABS:         enzymexla.memcpy %{{.+}}, %{{.+}}, %{{.+}} : memref<?xi8, 1>, memref<?xi8, 1>
// SLABS:         scf.while
// SLABS:           llvm.getelementptr %[[TAKEN]]#2[%{{.+}}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i8
// SLABS:           "enzymexla.gpu_wrapper"(%c128{{.*}}, %c512
// SLABS:           "enzymexla.gpu_wrapper"(%c128{{.*}}, %c32
// The total runs after the last slab and writes the step's decision record.
// SLABS:           llvm.getelementptr %[[TAKEN]]#0[%{{.+}}] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i8
// SLABS:           "enzymexla.gpu_wrapper"(%c1{{(_[0-9]+)?}}, %c1{{(_[0-9]+)?}}, %c1{{(_[0-9]+)?}}, %c32
// Copy the last step's row sums and residual back, then read the 8 decisions.
// SLABS:           enzymexla.memcpy %{{.+}}, %{{.+}}, %c2048{{.*}} : memref<?xi8, 1>, memref<?xi8, 1>
// SLABS:           enzymexla.memcpy %{{.+}}, %{{.+}}, %c4{{.*}} : memref<?xi8, 1>, memref<?xi8, 1>
// SLABS:           enzymexla.memcpy %{{.+}}, %{{.+}}, %{{.+}} : memref<8xf32>, memref<?xf32, 1>
// SLABS:         loop_seam.candidate = "L2 slabs of 128 rows, band 4, backpressure 0, stream, in speculative bands of 8"
// SLABS-COUNT-3: gpu.dealloc

// GRAPH-LABEL: llvm.func @run_until
// Keep one initially null graph handle per possible entry buffer.
// GRAPH:         %[[NOGRAPH:.+]] = llvm.mlir.zero : !llvm.ptr{{$}}
// GRAPH:         scf.while (%{{[^,]+}}, %{{.+}} = %[[NOGRAPH]], %{{.+}} = %[[NOGRAPH]], %{{.+}} = %true
// GRAPH:           %[[GRAPH:.+]] = scf.if %{{.+}} -> (!llvm.ptr) {
// GRAPH:             %[[STREAM:.+]] = enzymexla.gpu_stream_create
// GRAPH:             enzymexla.gpu_graph_capture %[[STREAM]]
// With slab-order=0 only the last slab kernel keeps slab order, so the total
// waits on its last slab alone.
// GRAPH:               enzymexla.gpu_capture_dependencies %{{.+}}, %{{.+}}[%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}] :
// GRAPH:               enzymexla.gpu_capture_dependencies %{{.+}}, %{{.+}}[%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}] :
// GRAPH:               enzymexla.gpu_capture_dependencies %{{.+}}, %{{.+}}[%{{[^,]+}}] :
// GRAPH:             enzymexla.gpu_stream_destroy %[[STREAM]]
// Replay full bands on the default stream.
// GRAPH:           enzymexla.gpu_graph_launch %[[GRAPH]], %{{.+}} : !llvm.ptr, !llvm.ptr
// GRAPH:         enzymexla.gpu_graph_destroy
// GRAPH:         loop_seam.candidate = "L2 slabs of 128 rows, band 4, backpressure 2, graph without slab order, in speculative bands of 4"

// PLAIN-LABEL: llvm.func @run_until
// PLAIN:         enzymexla.gpu_graph_capture
// After a replay, the last step's row sums and residual are copied back.
// PLAIN:         %[[REPLAYED:.+]] = scf.if %{{.+}} -> (i1) {
// PLAIN:           enzymexla.gpu_graph_launch
// PLAIN:         scf.if %[[REPLAYED]] {
// PLAIN:           enzymexla.memcpy %{{.+}}, %{{.+}}, %c2048{{.*}} : memref<?xi8, 1>, memref<?xi8, 1>
// PLAIN:           enzymexla.memcpy %{{.+}}, %{{.+}}, %c4{{.*}} : memref<?xi8, 1>, memref<?xi8, 1>
// Band 0 runs its later iterations over the whole domain, then copies its last
// record to the residual. Other plain bands run slabs uncaptured and copy back
// as after a replay.
// PLAIN-NEXT:    } else {
// PLAIN-NEXT:      scf.if %{{.+}} {
// PLAIN:             "enzymexla.gpu_wrapper"(%c512, %c1, %c1, %c512
// PLAIN:             "enzymexla.gpu_wrapper"(%c512, %c1, %c1, %c32
// PLAIN:             enzymexla.memcpy %{{.+}}, %{{.+}}, %c4{{.*}} : memref<?xi8, 1>, memref<?xi8, 1>
// PLAIN-NEXT:      } else {
// PLAIN-NOT:         enzymexla.gpu_capture
// PLAIN:             "enzymexla.gpu_wrapper"(%c128{{.*}}, %c512
// PLAIN-NOT:         enzymexla.gpu_capture
// PLAIN:             "enzymexla.gpu_wrapper"(%c128{{.*}}, %c32
// PLAIN:             enzymexla.memcpy %{{.+}}, %{{.+}}, %c2048{{.*}} : memref<?xi8, 1>, memref<?xi8, 1>
// PLAIN:             enzymexla.memcpy %{{.+}}, %{{.+}}, %c4{{.*}} : memref<?xi8, 1>, memref<?xi8, 1>
// PLAIN:         loop_seam.candidate = "L2 slabs of 128 rows, band 4, backpressure 2, graph without slab order, in speculative bands of 4"

// SPEC-LABEL: llvm.func @run_until
// A failed record or checkpoint allocation selects the original loop.
// SPEC:         %[[TAKEN:[0-9]+]]:2 = scf.if %[[PRE:[0-9]+]] -> (!llvm.ptr<1>, !llvm.ptr<1>) {
// SPEC:           enzymexla.gpu_try_alloc %{{.+}} : <1>
// SPEC:           enzymexla.gpu_try_alloc %{{.+}} : <1>
// SPEC:         } else {
// SPEC-NEXT:      %[[NONE:.+]] = llvm.mlir.zero : !llvm.ptr<1>
// SPEC-NEXT:      scf.yield %[[NONE]], %[[NONE]]
// SPEC-NEXT:    }
// SPEC-NEXT:    %[[NULL:.+]] = llvm.mlir.zero : !llvm.ptr<1>
// SPEC-NEXT:    %[[HAVE_R:.+]] = llvm.icmp "ne" %[[TAKEN]]#0, %[[NULL]]
// SPEC-NEXT:    %[[HAVE_S:.+]] = llvm.icmp "ne" %[[TAKEN]]#1, %[[NULL]]
// SPEC-NEXT:    %[[HAVE:.+]] = arith.andi %[[HAVE_R]], %[[HAVE_S]]
// SPEC-NEXT:    %[[GUARD:.+]] = arith.andi %[[PRE]], %[[HAVE]]
// SPEC:         scf.if %[[GUARD]]
// SPEC:           %[[CKVIEW:.+]] = "enzymexla.pointer2memref"(%[[TAKEN]]#1)
// The checkpoint is filled from buffer 0 once. A band's later even versions go
// to whichever of the two it did not start from, so its entry version survives.
// SPEC:           enzymexla.memcpy %[[CKVIEW]], %{{.+}}, %{{.+}} : memref<?xi8, 1>, memref<?xi8, 1>
// SPEC:           scf.while
// SPEC:           } do {
// SPEC:             arith.minui
// SPEC-NOT:         enzymexla.memcpy %[[CKVIEW]]
// Each step writes its record directly, since the residual holds nothing else.
// SPEC:             scf.for
// SPEC:               llvm.getelementptr %[[TAKEN]]#0
// SPEC-COUNT-3:       "enzymexla.gpu_wrapper"
// SPEC-NOT:           enzymexla.memcpy
// Copy the final record to the residual, then read back the band decisions.
// SPEC:             llvm.getelementptr %[[TAKEN]]#0
// SPEC:             enzymexla.memcpy %{{.+}}, %{{.+}}, %c4{{.*}} : memref<?xi8, 1>, memref<?xi8, 1>
// SPEC:             enzymexla.memcpy %{{.+}}, %{{.+}}, %{{.+}} : memref<8xf32>, memref<?xf32, 1>
// The loop's host code then runs over the band on the recorded decisions.
// SPEC:             scf.for {{.+}} iter_args
// SPEC-NOT:           "enzymexla.gpu_wrapper"
// SPEC:               memref.load
// SPEC:               scf.yield
// On an early stop, restore the entry version to buffer 0 if the band started
// from the checkpoint memory, then replay through the stopping iteration.
// SPEC:             scf.if
// SPEC:               llvm.icmp "ne"
// SPEC:               scf.if
// SPEC:                 enzymexla.memcpy %{{.+}}, %[[CKVIEW]], %{{.+}}
// SPEC:               scf.for
// SPEC-COUNT-3:         "enzymexla.gpu_wrapper"
// After the bands, the last even version returns to buffer 0 if it is in the
// checkpoint memory, and the host reads the last decision.
// SPEC:           llvm.icmp "ne"
// SPEC:           scf.if
// SPEC:             enzymexla.memcpy %{{.+}}, %[[CKVIEW]], %{{.+}}
// SPEC:           enzymexla.memcpy %alloca, %{{.+}}, %{{.+}} : memref<1xf32>, memref<?xf32, 1>
// With the flag clear, the host-only tail computes the remaining loop results.
// SPEC:           %[[REST:.+]]:8 = scf.for %{{.+}} = %{{.+}}#0 to %{{.+}} step %{{.+}} iter_args
// SPEC-NOT:         "enzymexla.gpu_wrapper"
// SPEC-NOT:         enzymexla.memcpy
// SPEC:           scf.yield %[[REST]]#0,
// SPEC:         } else {
// SPEC:           affine.for
// SPEC:         } {loop_seam.candidate = "G whole domain in speculative bands of 8"}
// SPEC:         gpu.dealloc
// SPEC:         gpu.dealloc

// An odd horizon is rejected and the original loop is built.
// ODD:       rejected	run_until:0	construction=G horizon=3	the horizon is odd; the checkpoint is kept by rotation, which needs every band to start from the buffer of even versions | requirement unsupplied: L2.entry: T = 4: speculative band 1 [3, 4) (its first iteration) reads F^3 from the checkpoint memory, which holds F^2 | {{.*}}	G whole domain in speculative bands of 3
// ODD:       built	run_until:0	the original

// WHOLE-LABEL: llvm.func @run_until
// Capture an eight-step band in source order, each step writing its record.
// WHOLE:         %[[TAKEN:[0-9]+]]:2 = scf.if
// WHOLE:         scf.while
// WHOLE:           enzymexla.gpu_stream_create
// WHOLE:           enzymexla.gpu_graph_capture
// WHOLE-NEXT:        arith.constant
// WHOLE-NEXT:        arith.constant
// WHOLE-NEXT:        arith.constant
// WHOLE-NEXT:        scf.for %{{.+}} = %{{.+}} to %c8{{(_[0-9]+)?}} step
// WHOLE:               llvm.getelementptr %[[TAKEN]]#0
// WHOLE:               async.execute
// WHOLE:                 "enzymexla.gpu_wrapper"
// WHOLE:           enzymexla.gpu_stream_destroy
// A full band replays and copies its last record back. Others launch plainly.
// WHOLE:           enzymexla.gpu_graph_launch
// WHOLE:           scf.if
// WHOLE:             llvm.getelementptr %[[TAKEN]]#0
// WHOLE:             enzymexla.memcpy %{{.+}}, %{{.+}}, %c4{{.*}} : memref<?xi8, 1>, memref<?xi8, 1>
// WHOLE-NEXT:      } else {
// WHOLE:             scf.for
// WHOLE-COUNT-3:       "enzymexla.gpu_wrapper"
// WHOLE:           enzymexla.memcpy %{{.+}}, %{{.+}}, %{{.+}} : memref<8xf32>, memref<?xf32, 1>
// WHOLE:         enzymexla.gpu_graph_destroy
// WHOLE:         enzymexla.gpu_graph_destroy
// WHOLE:         loop_seam.candidate = "G whole domain in speculative bands of 8, graph"

// WHOLELEDGER:  verdict: accepted
// WHOLELEDGER:  obligation L5.edges discharged by template: the band's launches are captured in source order on one stream, so each waits for the one before it
// WHOLELEDGER:  obligation L5.capture discharged by template: each captured launch waits only for the launch captured before it

// The whole-domain graph is the cheapest G plan. With L2 competing it loses,
// since the estimates do not rank its chain of launches against slab bands.
// PICK:      remark: loop-seam: built G whole domain in speculative bands of 8, graph
// PICK-AUTO: remark: loop-seam: built L2 slabs of {{[0-9]+}} rows
