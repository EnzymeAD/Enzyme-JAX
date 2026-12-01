// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis -o /dev/null | FileCheck %s --check-prefix=FACTS
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=G horizon=2" steps=1,2' -o /dev/null | FileCheck %s --check-prefix=REAL
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=G horizon=2" near-miss=first-band-ahead' -o /dev/null | FileCheck %s --check-prefix=AHEAD
// RUN: enzymexlamlir-opt %s --loop-seam="construction=G horizon=2" | FileCheck %s --check-prefix=IR

// Unlike later bands, band 0 follows no source iteration of the other parity.
// In @reads_ahead iteration 0 touches only a[1] and b[0], so its decision is
// read before the checkpoint copy (a[0]) and iteration 1 (b[1]) can run.

module {
  llvm.func @reads_ahead(%a: !llvm.ptr, %b: !llvm.ptr,
                        %decision: !llvm.ptr) -> i32 {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %yes = arith.constant true
    %no = arith.constant false
    %record = memref.alloca() : memref<1xi32>
    %result:4 = affine.for %i = 0 to 8
        iter_args(%src = %a, %dst = %b, %prev = %c0_i32, %active = %yes)
        -> (!llvm.ptr, !llvm.ptr, i32, i1) {
      %s = arith.select %active, %dst, %src : !llvm.ptr
      %d = arith.select %active, %src, %dst : !llvm.ptr
      %ret:2 = scf.if %active -> (i32, i1) {
        %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
          affine.parallel (%j) = (0) to (1) {
            %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xi32>
            %old = affine.load %in[%j + 1] : memref<?xi32>
            %next = arith.subi %old, %c1_i32 : i32
            %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
            affine.store %next, %out[%j] : memref<?xi32>
            %dec = "enzymexla.pointer2memref"(%decision) : (!llvm.ptr) -> memref<?xi32>
            affine.store %next, %dec[0] : memref<?xi32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) : (index, index, index, index, index, index) -> index
        %from = "enzymexla.pointer2memref"(%decision) : (!llvm.ptr) -> memref<?xi32, 1>
        enzymexla.memcpy %record, %from, %c4 : memref<1xi32>, memref<?xi32, 1>
        %value = affine.load %record[0] : memref<1xi32>
        %more = arith.cmpi ne, %value, %c0_i32 : i32
        scf.yield %value, %more : i32, i1
      } else {
        scf.yield %prev, %no : i32, i1
      }
      affine.yield %s, %d, %ret#0, %ret#1 : !llvm.ptr, !llvm.ptr, i32, i1
    }
    llvm.return %result#2 : i32
  }
  llvm.func @pointwise(%a: !llvm.ptr, %b: !llvm.ptr,
                        %decision: !llvm.ptr) -> i32 {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %yes = arith.constant true
    %no = arith.constant false
    %record = memref.alloca() : memref<1xi32>
    %result:4 = affine.for %i = 0 to 8
        iter_args(%src = %a, %dst = %b, %prev = %c0_i32, %active = %yes)
        -> (!llvm.ptr, !llvm.ptr, i32, i1) {
      %s = arith.select %active, %dst, %src : !llvm.ptr
      %d = arith.select %active, %src, %dst : !llvm.ptr
      %ret:2 = scf.if %active -> (i32, i1) {
        %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
          affine.parallel (%j) = (0) to (1) {
            %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xi32>
            %old = affine.load %in[%j] : memref<?xi32>
            %next = arith.subi %old, %c1_i32 : i32
            %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
            affine.store %next, %out[%j] : memref<?xi32>
            %dec = "enzymexla.pointer2memref"(%decision) : (!llvm.ptr) -> memref<?xi32>
            affine.store %next, %dec[0] : memref<?xi32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) : (index, index, index, index, index, index) -> index
        %from = "enzymexla.pointer2memref"(%decision) : (!llvm.ptr) -> memref<?xi32, 1>
        enzymexla.memcpy %record, %from, %c4 : memref<1xi32>, memref<?xi32, 1>
        %value = affine.load %record[0] : memref<1xi32>
        %more = arith.cmpi ne, %value, %c0_i32 : i32
        scf.yield %value, %more : i32, i1
      } else {
        scf.yield %prev, %no : i32, i1
      }
      affine.yield %s, %d, %ret#0, %ret#1 : !llvm.ptr, !llvm.ptr, i32, i1
    }
    llvm.return %result#2 : i32
  }
}

// FACTS-LABEL: loop-seam: @reads_ahead
// FACTS:         an iteration past the exit touches only memory the source touches: yes
// FACTS-NEXT:    the first band touches only memory iteration 0 touches: no, it waits for the first decision
// FACTS-LABEL: loop-seam: @pointwise
// FACTS:         an iteration past the exit touches only memory the source touches: yes
// FACTS-NEXT:    the first band touches only memory iteration 0 touches: yes

// REAL-LABEL: loop-seam: @reads_ahead
// REAL:         T = 1, stops on the decision:
// REAL-NEXT:      the first iteration alone 0 {switch: whole run to its first iteration alone: its decision is read before the checkpoint and the rest of band 0}
// REAL-NEXT:    T = 2:
// REAL-NEXT:      the first iteration alone 0
// REAL-NEXT:      fill the checkpoint memory from buffer 0
// REAL-NEXT:      speculative band 0 after its first iteration [1, 2)
// REAL-LABEL: loop-seam: @pointwise
// REAL:         T = 1, stops on the decision:
// REAL-NEXT:      fill the checkpoint memory from buffer 0
// REAL-NEXT:      speculative band 0 [0, 2)

// AHEAD-LABEL: loop-seam: @reads_ahead
// AHEAD:         verdict: rejected
// AHEAD-NEXT:    failed L6.C6-extra-iterations legality failure (checkSpeculationPlan): iterations past the exit touch only memory the source touches: the first band runs past iteration 0 before its decision is read
// AHEAD-LABEL: loop-seam: @pointwise
// AHEAD:         near miss first-band-ahead: does not apply

// IR-LABEL: llvm.func @reads_ahead
// Iteration 0 writes its decision directly into record 0.
// IR:           %[[TAKEN:[0-9]+]]:2 = scf.if
// IR:           llvm.getelementptr %[[TAKEN]]#0
// IR:           "enzymexla.gpu_wrapper"
// IR-NOT:       enzymexla.memcpy {{.+}} : memref<?xi32, 1>, memref<?xi32, 1>
// IR:           enzymexla.memcpy %[[FIRST:.+]], %{{.+}}, %c4{{.*}} : memref<1xi32>, memref<?xi32, 1>
// IR:           memref.load %[[FIRST]]
// IR:           %[[GOES:.+]] = arith.andi
// IR-NEXT:      scf.if %[[GOES]] {
// IR-NEXT:        "enzymexla.pointer2memref"(%arg0)
// IR-NEXT:        arith.constant 8 : index
// IR-NEXT:        enzymexla.memcpy {{.+}} : memref<?xi8, 1>, memref<?xi8, 1>
// IR-NEXT:      }
// IR:           scf.while
// IR-LABEL: llvm.func @pointwise
// IR-NOT:       "enzymexla.gpu_wrapper"
// IR:           enzymexla.memcpy {{.+}} : memref<?xi8, 1>, memref<?xi8, 1>
// IR-NOT:       "enzymexla.gpu_wrapper"
// IR:           scf.while
