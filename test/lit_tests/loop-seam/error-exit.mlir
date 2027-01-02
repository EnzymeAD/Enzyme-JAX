// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis -o /dev/null | FileCheck %s --check-prefix=FACTS
// RUN: enzymexlamlir-opt %s --loop-seam="construction=G slab-rows=4" | FileCheck %s --check-prefix=IR

// Deferring launch-error checks is legal only when the failure path reports
// the error and exits without observing other loop results.

module {
  llvm.mlir.global internal constant @msg("launch failed: %s\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @steps_msg("failed after %d steps: %s\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global internal constant @warn("a launch failed\0A\00") {addr_space = 0 : i32}
  llvm.mlir.global external @stderr() {addr_space = 0 : i32} : !llvm.ptr
  llvm.mlir.global external @last() {addr_space = 0 : i32} : !llvm.array<8 x i32>
  llvm.func @fprintf(!llvm.ptr, !llvm.ptr, ...) -> i32
  llvm.func @cudaGetLastError() -> i32
  llvm.func @cudaGetErrorString(i32) -> !llvm.ptr
  llvm.func @printf(!llvm.ptr, ...) -> i32
  llvm.func @exit(i32)

  llvm.func @returns_count(%a: !llvm.ptr, %b: !llvm.ptr) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %i1 = arith.constant 1 : index
    %i8 = arith.constant 8 : index
    %r = scf.while (%counter = %c0) : (i32) -> i32 {
      %w0 = "enzymexla.gpu_wrapper"(%i8, %i1, %i1, %i1, %i1, %i1) ({
        affine.parallel (%i) = (0) to (8) {
          %x = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xi32>
          %y = "enzymexla.pointer2memref"(%b) : (!llvm.ptr) -> memref<?xi32>
          %v = affine.load %x[%i] : memref<?xi32>
          %d = arith.addi %v, %c1 : i32
          affine.store %d, %y[%i] : memref<?xi32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      %error = llvm.call @cudaGetLastError() : () -> i32
      %ok = arith.cmpi eq, %error, %c0 : i32
      scf.if %ok {
        %w1 = "enzymexla.gpu_wrapper"(%i8, %i1, %i1, %i1, %i1, %i1) ({
          affine.parallel (%i) = (0) to (8) {
            %y = "enzymexla.pointer2memref"(%b) : (!llvm.ptr) -> memref<?xi32>
            %x = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xi32>
            %v = affine.load %y[%i] : memref<?xi32>
            %d = arith.addi %v, %c1 : i32
            affine.store %d, %x[%i] : memref<?xi32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) : (index, index, index, index, index, index) -> index
      }
      %next = arith.addi %counter, %c1 : i32
      %more = arith.cmpi ult, %next, %c4 : i32
      %go = arith.andi %ok, %more : i1
      scf.condition(%go) %next : i32
    } do {
    ^bb0(%counter: i32):
      scf.yield %counter : i32
    }
    llvm.return %r : i32
  }

  llvm.func @prints_step(%a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %i1 = arith.constant 1 : index
    %i8 = arith.constant 8 : index
    %r:2 = scf.while (%counter = %c0) : (i32) -> (i32, i32) {
      %w0 = "enzymexla.gpu_wrapper"(%i8, %i1, %i1, %i1, %i1, %i1) ({
        affine.parallel (%i) = (0) to (8) {
          %x = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xi32>
          %y = "enzymexla.pointer2memref"(%b) : (!llvm.ptr) -> memref<?xi32>
          %v = affine.load %x[%i] : memref<?xi32>
          %d = arith.addi %v, %c1 : i32
          affine.store %d, %y[%i] : memref<?xi32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      %error = llvm.call @cudaGetLastError() : () -> i32
      %ok = arith.cmpi eq, %error, %c0 : i32
      scf.if %ok {
        %w1 = "enzymexla.gpu_wrapper"(%i8, %i1, %i1, %i1, %i1, %i1) ({
          affine.parallel (%i) = (0) to (8) {
            %y = "enzymexla.pointer2memref"(%b) : (!llvm.ptr) -> memref<?xi32>
            %x = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xi32>
            %v = affine.load %y[%i] : memref<?xi32>
            %d = arith.addi %v, %c1 : i32
            affine.store %d, %x[%i] : memref<?xi32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) : (index, index, index, index, index, index) -> index
      }
      %next = arith.addi %counter, %c1 : i32
      %more = arith.cmpi ult, %next, %c4 : i32
      %go = arith.andi %ok, %more : i1
      scf.condition(%go) %next, %error : i32, i32
    } do {
    ^bb0(%counter: i32, %e: i32):
      scf.yield %counter : i32
    }
    %failed = arith.cmpi ne, %r#1, %c0 : i32
    scf.if %failed {
      %fmt = llvm.mlir.addressof @steps_msg : !llvm.ptr
      %text = llvm.call @cudaGetErrorString(%r#1) : (i32) -> !llvm.ptr
      %p = llvm.call @printf(%fmt, %r#0, %text) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32, !llvm.ptr) -> i32
      llvm.call @exit(%c1) : (i32) -> ()
    }
    llvm.return
  }

  llvm.func @through_branch(%a: !llvm.ptr, %b: !llvm.ptr, %verbose: i1) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %i1 = arith.constant 1 : index
    %i8 = arith.constant 8 : index
    %r:2 = scf.while (%counter = %c0) : (i32) -> (i32, i32) {
      %w0 = "enzymexla.gpu_wrapper"(%i8, %i1, %i1, %i1, %i1, %i1) ({
        affine.parallel (%i) = (0) to (8) {
          %x = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xi32>
          %y = "enzymexla.pointer2memref"(%b) : (!llvm.ptr) -> memref<?xi32>
          %v = affine.load %x[%i] : memref<?xi32>
          %d = arith.addi %v, %c1 : i32
          affine.store %d, %y[%i] : memref<?xi32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      %error = llvm.call @cudaGetLastError() : () -> i32
      %ok = arith.cmpi eq, %error, %c0 : i32
      scf.if %ok {
        %w1 = "enzymexla.gpu_wrapper"(%i8, %i1, %i1, %i1, %i1, %i1) ({
          affine.parallel (%i) = (0) to (8) {
            %y = "enzymexla.pointer2memref"(%b) : (!llvm.ptr) -> memref<?xi32>
            %x = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xi32>
            %v = affine.load %y[%i] : memref<?xi32>
            %d = arith.addi %v, %c1 : i32
            affine.store %d, %x[%i] : memref<?xi32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) : (index, index, index, index, index, index) -> index
      }
      %next = arith.addi %counter, %c1 : i32
      %more = arith.cmpi ult, %next, %c4 : i32
      %go = arith.andi %ok, %more : i1
      scf.condition(%go) %next, %error : i32, i32
    } do {
    ^bb0(%counter: i32, %e: i32):
      scf.yield %counter : i32
    }
    %failed = arith.cmpi ne, %r#1, %c0 : i32
    scf.if %failed {
      %fmt = llvm.mlir.addressof @msg : !llvm.ptr
      %text = llvm.call @cudaGetErrorString(%r#1) : (i32) -> !llvm.ptr
      %n = scf.if %verbose -> (i32) {
        scf.yield %r#0 : i32
      } else {
        scf.yield %r#0 : i32
      }
      %fmt2 = llvm.mlir.addressof @steps_msg : !llvm.ptr
      %p = llvm.call @printf(%fmt2, %n, %text) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32, !llvm.ptr) -> i32
      llvm.call @exit(%c1) : (i32) -> ()
    }
    llvm.return
  }

  llvm.func @reports_and_exits(%a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %i1 = arith.constant 1 : index
    %i8 = arith.constant 8 : index
    %r:2 = scf.while (%counter = %c0) : (i32) -> (i32, i32) {
      %w0 = "enzymexla.gpu_wrapper"(%i8, %i1, %i1, %i1, %i1, %i1) ({
        affine.parallel (%i) = (0) to (8) {
          %x = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xi32>
          %y = "enzymexla.pointer2memref"(%b) : (!llvm.ptr) -> memref<?xi32>
          %v = affine.load %x[%i] : memref<?xi32>
          %d = arith.addi %v, %c1 : i32
          affine.store %d, %y[%i] : memref<?xi32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      %error = llvm.call @cudaGetLastError() : () -> i32
      %ok = arith.cmpi eq, %error, %c0 : i32
      scf.if %ok {
        %w1 = "enzymexla.gpu_wrapper"(%i8, %i1, %i1, %i1, %i1, %i1) ({
          affine.parallel (%i) = (0) to (8) {
            %y = "enzymexla.pointer2memref"(%b) : (!llvm.ptr) -> memref<?xi32>
            %x = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xi32>
            %v = affine.load %y[%i] : memref<?xi32>
            %d = arith.addi %v, %c1 : i32
            affine.store %d, %x[%i] : memref<?xi32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) : (index, index, index, index, index, index) -> index
      }
      %next = arith.addi %counter, %c1 : i32
      %more = arith.cmpi ult, %next, %c4 : i32
      %go = arith.andi %ok, %more : i1
      scf.condition(%go) %next, %error : i32, i32
    } do {
    ^bb0(%counter: i32, %e: i32):
      scf.yield %counter : i32
    }
    %failed = arith.cmpi ne, %r#1, %c0 : i32
    scf.if %failed {
      %fmt = llvm.mlir.addressof @msg : !llvm.ptr
      %text = llvm.call @cudaGetErrorString(%r#1) : (i32) -> !llvm.ptr
      %p = llvm.call @printf(%fmt, %text) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, !llvm.ptr) -> i32
      llvm.call @exit(%c1) : (i32) -> ()
    }
    llvm.return
  }

  llvm.func @nested_report(%a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    %c4 = arith.constant 4 : i32
    %cm1 = arith.constant -1 : i32
    %poison = ub.poison : i32
    %false = arith.constant false
    %i1 = arith.constant 1 : index
    %i2 = arith.constant 2 : index
    %i8 = arith.constant 8 : index
    %stream = llvm.mlir.addressof @stderr : !llvm.ptr
    %fmt = llvm.mlir.addressof @msg : !llvm.ptr
    %r:4 = scf.while (%counter = %c0) : (i32) -> (i32, i32, i32, i32) {
      %w0 = "enzymexla.gpu_wrapper"(%i8, %i1, %i1, %i1, %i1, %i1) ({
        affine.parallel (%i) = (0) to (8) {
          %x = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xi32>
          %y = "enzymexla.pointer2memref"(%b) : (!llvm.ptr) -> memref<?xi32>
          %v = affine.load %x[%i] : memref<?xi32>
          %d = arith.addi %v, %c1 : i32
          affine.store %d, %y[%i] : memref<?xi32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      %e1 = llvm.call @cudaGetLastError() : () -> i32
      %ok1 = arith.cmpi eq, %e1, %c0 : i32
      %next = arith.addi %counter, %c1 : i32
      %res:3 = scf.if %ok1 -> (i32, i32, i1) {
        %w1 = "enzymexla.gpu_wrapper"(%i8, %i1, %i1, %i1, %i1, %i1) ({
          affine.parallel (%i) = (0) to (8) {
            %y = "enzymexla.pointer2memref"(%b) : (!llvm.ptr) -> memref<?xi32>
            %x = "enzymexla.pointer2memref"(%a) : (!llvm.ptr) -> memref<?xi32>
            %v = affine.load %y[%i] : memref<?xi32>
            %d = arith.addi %v, %c1 : i32
            affine.store %d, %x[%i] : memref<?xi32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) : (index, index, index, index, index, index) -> index
        %e2 = llvm.call @cudaGetLastError() : () -> i32
        %ok2 = arith.cmpi eq, %e2, %c0 : i32
        %last = arith.cmpi eq, %next, %c4 : i32
        %done = arith.extui %last : i1 to i32
        %why = arith.select %ok2, %done, %c2 : i32
        %more = arith.cmpi ne, %next, %c4 : i32
        %go = arith.andi %ok2, %more : i1
        scf.yield %why, %e2, %go : i32, i32, i1
      } else {
        scf.yield %c3, %poison, %false : i32, i32, i1
      }
      scf.condition(%res#2) %next, %res#1, %e1, %res#0 : i32, i32, i32, i32
    } do {
    ^bb0(%p0: i32, %p1: i32, %p2: i32, %p3: i32):
      scf.yield %p0 : i32
    }
    %why = arith.index_castui %r#3 : i32 to index
    %failed = arith.cmpi ne, %why, %i1 : index
    scf.if %failed {
      %second = arith.cmpi eq, %why, %i2 : index
      scf.if %second {
        %sv = "enzymexla.pointer2memref"(%stream) : (!llvm.ptr) -> memref<?x!llvm.ptr>
        %s = affine.load %sv[0] : memref<?x!llvm.ptr>
        %t = llvm.call @cudaGetErrorString(%r#1) : (i32) -> !llvm.ptr
        %q = llvm.call @fprintf(%s, %fmt, %t) vararg(!llvm.func<i32 (ptr, ptr, ...)>) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
        llvm.call @exit(%cm1) : (i32) -> ()
      } else {
        %sv = "enzymexla.pointer2memref"(%stream) : (!llvm.ptr) -> memref<?x!llvm.ptr>
        %s = affine.load %sv[0] : memref<?x!llvm.ptr>
        %t = llvm.call @cudaGetErrorString(%r#2) : (i32) -> !llvm.ptr
        %q = llvm.call @fprintf(%s, %fmt, %t) vararg(!llvm.func<i32 (ptr, ptr, ...)>) : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> i32
        llvm.call @exit(%cm1) : (i32) -> ()
      }
    }
    llvm.return
  }

  llvm.func @warns_and_continues(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c8, %c1, %c1, %c1, %c1, %c1) ({
        affine.parallel (%i) = (0) to (8) {
          %x = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xi32>
          %y = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
          %v = affine.load %x[%i] : memref<?xi32>
          %d = arith.addi %v, %c1_i32 : i32
          affine.store %d, %y[%i] : memref<?xi32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      %error = llvm.call @cudaGetLastError() : () -> i32
      %failed = arith.cmpi ne, %error, %c0_i32 : i32
      scf.if %failed {
        %fmt = llvm.mlir.addressof @warn : !llvm.ptr
        %p = llvm.call @printf(%fmt) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr) -> i32
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  llvm.func @prints_buffer(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c8, %c1, %c1, %c1, %c1, %c1) ({
        affine.parallel (%i) = (0) to (8) {
          %x = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xi32>
          %y = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
          %v = affine.load %x[%i] : memref<?xi32>
          %d = arith.addi %v, %c1_i32 : i32
          affine.store %d, %y[%i] : memref<?xi32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      %error = llvm.call @cudaGetLastError() : () -> i32
      %failed = arith.cmpi ne, %error, %c0_i32 : i32
      scf.if %failed {
        %fmt = llvm.mlir.addressof @msg : !llvm.ptr
        %p = llvm.call @printf(%fmt, %a) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, !llvm.ptr) -> i32
        llvm.call @exit(%c1_i32) : (i32) -> ()
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  llvm.func @prints_global(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %steps = arith.index_cast %n : i64 to index
    %gp = llvm.mlir.addressof @last : !llvm.ptr
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c8, %c1, %c1, %c1, %c1, %c1) ({
        affine.parallel (%i) = (0) to (8) {
          %x = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xi32>
          %y = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
          %v = affine.load %x[%i] : memref<?xi32>
          %d = arith.addi %v, %c1_i32 : i32
          affine.store %d, %y[%i] : memref<?xi32>
          %gv = "enzymexla.pointer2memref"(%gp) : (!llvm.ptr) -> memref<?xi32>
          affine.store %d, %gv[%i] : memref<?xi32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      %error = llvm.call @cudaGetLastError() : () -> i32
      %failed = arith.cmpi ne, %error, %c0_i32 : i32
      scf.if %failed {
        %fmt = llvm.mlir.addressof @msg : !llvm.ptr
        %lv = "enzymexla.pointer2memref"(%gp) : (!llvm.ptr) -> memref<?xi32>
        %seen = affine.load %lv[0] : memref<?xi32>
        %p = llvm.call @printf(%fmt, %seen) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, i32) -> i32
        llvm.call @exit(%c1_i32) : (i32) -> ()
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  llvm.func @for_exits(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c8, %c1, %c1, %c1, %c1, %c1) ({
        affine.parallel (%i) = (0) to (8) {
          %x = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xi32>
          %y = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xi32>
          %v = affine.load %x[%i] : memref<?xi32>
          %d = arith.addi %v, %c1_i32 : i32
          affine.store %d, %y[%i] : memref<?xi32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) : (index, index, index, index, index, index) -> index
      %error = llvm.call @cudaGetLastError() : () -> i32
      %failed = arith.cmpi ne, %error, %c0_i32 : i32
      scf.if %failed {
        %fmt = llvm.mlir.addressof @msg : !llvm.ptr
        %text = llvm.call @cudaGetErrorString(%error) : (i32) -> !llvm.ptr
        %p = llvm.call @printf(%fmt, %text) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, !llvm.ptr) -> i32
        llvm.call @exit(%c1_i32) : (i32) -> ()
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// FACTS:      loop-seam: @returns_count loop 0 (scf.while)
// FACTS-NEXT:   rejected: after a failed launch the program does more than report the error and exit, so the error check cannot move after the loop

// FACTS:      loop-seam: @prints_step loop 0 (scf.while)
// FACTS-NEXT:   rejected: after a failed launch the program does more than report the error and exit, so the error check cannot move after the loop

// The error report reads a step count passed through a branch.
// FACTS:      loop-seam: @through_branch loop 0 (scf.while)
// FACTS-NEXT:   rejected: after a failed launch the program does more than report the error and exit, so the error check cannot move after the loop

// FACTS:      loop-seam: @reports_and_exits loop 0 (scf.while)
// FACTS-NEXT:   form: do-while

// The loop checks two launches; the code after it prints the error and exits.
// FACTS:      loop-seam: @nested_report loop 0 (scf.while)
// FACTS-NEXT:   form: do-while

// FACTS:      loop-seam: @warns_and_continues loop 0 (scf.for)
// FACTS-NEXT:   rejected: after a failed launch the loop body does more than report the error and exit

// The error report passes a kernel-written buffer to printf.
// FACTS:      loop-seam: @prints_buffer loop 0 (scf.for)
// FACTS-NEXT:   rejected: after a failed launch the loop body does more than report the error and exit

// The error report reads a kernel-written global.
// FACTS:      loop-seam: @prints_global loop 0 (scf.for)
// FACTS-NEXT:   rejected: after a failed launch the loop body does more than report the error and exit

// FACTS:      loop-seam: @for_exits loop 0 (scf.for)
// FACTS-NEXT:   form: for

// Forcing G still requires legality.
// IR-LABEL: llvm.func @returns_count
// IR-NOT:     loop_seam.candidate
// IR-LABEL: llvm.func @prints_step
// IR-NOT:     loop_seam.candidate
// IR-LABEL: llvm.func @through_branch
// IR-NOT:     loop_seam.candidate
// IR-LABEL: llvm.func @reports_and_exits
// IR:         loop_seam.candidate = "G slabs of 4 rows"
// IR-LABEL: llvm.func @nested_report
// IR:         loop_seam.candidate = "G slabs of 4 rows"
// IR-LABEL: llvm.func @warns_and_continues
// IR-NOT:     loop_seam.candidate
// IR-LABEL: llvm.func @prints_buffer
// IR-NOT:     loop_seam.candidate
// IR-LABEL: llvm.func @prints_global
// IR-NOT:     loop_seam.candidate
// IR-LABEL: llvm.func @for_exits
// IR:         loop_seam.candidate = "G slabs of 4 rows"
