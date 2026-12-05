// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis -o /dev/null | FileCheck %s

module {
  llvm.func @first_exit(%a: !llvm.ptr, %b: !llvm.ptr,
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
            %quot = arith.divui %c1_i32, %old : i32
            %next = arith.subi %quot, %c1_i32 : i32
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

  llvm.func @other_element(%a: !llvm.ptr, %b: !llvm.ptr,
                        %decision: !llvm.ptr) -> i32 {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %yes = arith.constant true
    %no = arith.constant false
    %record = memref.alloca() : memref<2xi32>
    affine.store %c1_i32, %record[1] : memref<2xi32>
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
            %next = arith.addi %old, %c1_i32 : i32
            %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
            affine.store %next, %out[%j] : memref<?xi32>
            %dec = "enzymexla.pointer2memref"(%decision) : (!llvm.ptr) -> memref<?xi32>
            affine.store %next, %dec[0] : memref<?xi32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) : (index, index, index, index, index, index) -> index
        %from = "enzymexla.pointer2memref"(%decision) : (!llvm.ptr) -> memref<?xi32, 1>
        enzymexla.memcpy %record, %from, %c4 : memref<2xi32>, memref<?xi32, 1>
        %value = affine.load %record[1] : memref<2xi32>
        %more = arith.cmpi ne, %value, %c0_i32 : i32
        scf.yield %value, %more : i32, i1
      } else {
        scf.yield %prev, %no : i32, i1
      }
      affine.yield %s, %d, %ret#0, %ret#1 : !llvm.ptr, !llvm.ptr, i32, i1
    }
    llvm.return %result#2 : i32
  }

  llvm.func @early_readback(%a: !llvm.ptr, %b: !llvm.ptr,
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
        %from = "enzymexla.pointer2memref"(%decision) : (!llvm.ptr) -> memref<?xi32, 1>
        enzymexla.memcpy %record, %from, %c4 : memref<1xi32>, memref<?xi32, 1>
        %value = affine.load %record[0] : memref<1xi32>
        %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
          affine.parallel (%j) = (0) to (1) {
            %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xi32>
            %old = affine.load %in[%j] : memref<?xi32>
            %next = arith.addi %old, %c1_i32 : i32
            %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
            affine.store %next, %out[%j] : memref<?xi32>
            %dec = "enzymexla.pointer2memref"(%decision) : (!llvm.ptr) -> memref<?xi32>
            affine.store %next, %dec[0] : memref<?xi32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) : (index, index, index, index, index, index) -> index
        %more = arith.cmpi ne, %value, %c0_i32 : i32
        scf.yield %value, %more : i32, i1
      } else {
        scf.yield %prev, %no : i32, i1
      }
      affine.yield %s, %d, %ret#0, %ret#1 : !llvm.ptr, !llvm.ptr, i32, i1
    }
    llvm.return %result#2 : i32
  }

  llvm.func @conditional_launch(%a: !llvm.ptr, %b: !llvm.ptr,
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
        scf.if %yes {
          %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c1, %c1, %c1) ({
            affine.parallel (%j) = (0) to (1) {
              %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xi32>
              %old = affine.load %in[%j] : memref<?xi32>
              %next = arith.addi %old, %c1_i32 : i32
              %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
              affine.store %next, %out[%j] : memref<?xi32>
              %dec = "enzymexla.pointer2memref"(%decision) : (!llvm.ptr) -> memref<?xi32>
              affine.store %next, %dec[0] : memref<?xi32>
            }
            "enzymexla.polygeist_yield"() : () -> ()
          }) : (index, index, index, index, index, index) -> index
        }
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

// Input 1 exits after writing 0. An extra step would divide by zero.
// CHECK: loop-seam: @first_exit
// CHECK-NEXT: rejected: a kernel uses an operation that cannot run speculatively: arith.divui

// The read back fills element 0, but the loop loads element 1.
// CHECK: loop-seam: @other_element
// CHECK-NEXT: rejected: the guarded body loads host memory other than the value read back

// CHECK: loop-seam: @early_readback
// CHECK-NEXT: rejected: all launches must execute before the readback in the active block
// CHECK: loop-seam: @conditional_launch
// CHECK-NEXT: rejected: all launches must execute before the readback in the active block
