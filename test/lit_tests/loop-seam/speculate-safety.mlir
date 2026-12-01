// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis="candidates=true" -o /dev/null | FileCheck %s --check-prefix=FACTS
// RUN: enzymexlamlir-opt %s --loop-seam="construction=G" | FileCheck %s --check-prefix=IR
// RUN: enzymexlamlir-opt %s --loop-seam="backend=cpu construction=G" | FileCheck %s --check-prefix=CPU

// Each loop checks a device decision every iteration. The first three
// each violate one requirement for running ahead and replaying.

module {
  llvm.func @read_other_slot(%a: !llvm.ptr {llvm.noalias}, %b: !llvm.ptr {llvm.noalias},
                             %decision: !llvm.ptr {llvm.noalias}, %u: !llvm.ptr {llvm.noalias},
                             %pi: i64, %qi: i64) -> i32 {
    %p = arith.index_cast %pi : i64 to index
    %q = arith.index_cast %qi : i64 to index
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
        %first = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
          affine.parallel (%j) = (0) to (1) {
            %v = "enzymexla.pointer2memref"(%u) : (!llvm.ptr) -> memref<?xi32>
            affine.store %c1_i32, %v[symbol(%p) mod 2] : memref<?xi32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) : (index, index, index, index, index, index) -> index
        %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
          affine.parallel (%j) = (0) to (1) {
            %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xi32>
            %old = affine.load %in[%j] : memref<?xi32>
            %v = "enzymexla.pointer2memref"(%u) : (!llvm.ptr) -> memref<?xi32>
            %next = affine.load %v[symbol(%q) mod 2] : memref<?xi32>
            %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
            affine.store %next, %out[%j] : memref<?xi32>
            %dec = "enzymexla.pointer2memref"(%decision) : (!llvm.ptr) -> memref<?xi32>
            affine.store %next, %dec[0] : memref<?xi32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) : (index, index, index, index, index, index) -> index
        %last = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
          affine.parallel (%j) = (0) to (1) {
            %v = "enzymexla.pointer2memref"(%u) : (!llvm.ptr) -> memref<?xi32>
            affine.store %c1_i32, %v[symbol(%q) mod 2] : memref<?xi32>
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

  llvm.func @guarded_read(%a: !llvm.ptr, %b: !llvm.ptr, %decision: !llvm.ptr,
                          %aux: !llvm.ptr) -> i32 {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0_i32 = arith.constant 0 : i32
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
            %iszero = arith.cmpi eq, %old, %c0_i32 : i32
            %next = scf.if %iszero -> (i32) {
              %x = "enzymexla.pointer2memref"(%aux) : (!llvm.ptr) -> memref<?xi32>
              %loaded = affine.load %x[0] : memref<?xi32>
              scf.yield %loaded : i32
            } else {
              scf.yield %c0_i32 : i32
            }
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

  llvm.func @mapped_readback(%a: !llvm.ptr, %b: !llvm.ptr, %decision: !llvm.ptr,
                             %mapped: !llvm.ptr) -> i32 {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %yes = arith.constant true
    %no = arith.constant false
    %record = "enzymexla.pointer2memref"(%mapped) : (!llvm.ptr) -> memref<1xi32>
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
            %host = "enzymexla.pointer2memref"(%mapped) : (!llvm.ptr) -> memref<?xi32>
            %fromhost = affine.load %host[0] : memref<?xi32>
            %next = arith.subi %fromhost, %c1_i32 : i32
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

  llvm.func @far_checkpoint(%a: !llvm.ptr, %b: !llvm.ptr, %decision: !llvm.ptr) -> i32 {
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
            %old = affine.load %in[%j + 1073741824] : memref<?xi32>
            %next = arith.subi %old, %c1_i32 : i32
            %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
            affine.store %next, %out[%j + 1073741824] : memref<?xi32>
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

// Writing u[p mod 2] covers reading u[q mod 2] only when the parities match.
// FACTS:      loop-seam: @read_other_slot loop 0 (affine.for)
// FACTS:        replayable from a checkpoint of the buffer holding version t: no
// FACTS:        no legal speculative: G whole domain in speculative bands of 4: an iteration reads a value, outside the checkpointed buffer, that it did not write itself, so a replay could not reproduce it

// FACTS:      loop-seam: @guarded_read loop 0 (affine.for)
// FACTS:        an iteration past the exit touches only memory the source touches: no
// FACTS:        no legal speculative: G whole domain in speculative bands of 4: an access runs only under a condition on data, at bytes no unconditional access touches; an extra iteration could make it where the source never does

// A kernel reads the read-back destination, which bands write only at band end.
// FACTS:      loop-seam: @mapped_readback loop 0 (affine.for)
// FACTS:        read back into a private stack slot: no
// FACTS:        no legal speculative: G whole domain in speculative bands of 4: the value is read back into memory other than a private stack slot; a kernel could read it there, and the bands defer its writes

// The kernel touches its buffers 4 GiB in. Bands are legal, but at a trip count
// of 8 no band length beats the source loop.
// FACTS:      loop-seam: @far_checkpoint loop 0 (affine.for)
// FACTS:        an iteration past the exit touches only memory the source touches: yes
// FACTS-NEXT:   the first band touches only memory iteration 0 touches: yes
// FACTS-NEXT:   read back into a private stack slot: yes
// FACTS:        best speculative: G whole domain in speculative bands of
// FACTS:        chosen: the original
// FACTS-NEXT:   speculation: no band length beats the source loop on runs of up to the trip count 8 logical iterations

// Only the last loop is rewritten. Its checkpoint uses the full 64-bit offset.
// IR-LABEL: llvm.func @read_other_slot
// IR-NOT:     enzymexla.gpu_try_alloc
// IR-LABEL: llvm.func @guarded_read
// IR-NOT:     enzymexla.gpu_try_alloc
// IR-LABEL: llvm.func @mapped_readback
// IR-NOT:     enzymexla.gpu_try_alloc
// IR-LABEL: llvm.func @far_checkpoint
// IR:         enzymexla.gpu_try_alloc
// IR:         %[[SAVE:.+]] = llvm.mlir.constant(4294967296 : i64) : i64
// IR-NEXT:    llvm.getelementptr %{{.+}}[%[[SAVE]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// IR:         %[[RESTORE:.+]] = llvm.mlir.constant(4294967296 : i64) : i64
// IR-NEXT:    llvm.getelementptr %{{.+}}[%[[RESTORE]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8

// A backend without device allocation gets no speculation.
// CPU-NOT: enzymexla.gpu_try_alloc
