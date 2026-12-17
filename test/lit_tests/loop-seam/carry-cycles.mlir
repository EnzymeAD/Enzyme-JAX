// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=2 tile=8 threads=8" steps=11' -o /dev/null | FileCheck %s --check-prefix=K2
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=3 tile=8 threads=8" steps=7' -o /dev/null | FileCheck %s --check-prefix=K3
// RUN: enzymexlamlir-opt %s --loop-seam='construction=R k=2 tile=8 threads=8' | FileCheck %s --check-prefix=IR
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=2 tile=8 threads=8" near-miss=cycle-odd-bands' -o /dev/null | FileCheck %s --check-prefix=ODD

// A temporal node under a host read back every p iterations, k not dividing p.
// A cycle of p iterations runs as many bands of k as fit, even in number when k
// is even, then source iterations, the last writing the buffer read back.

module {
  llvm.func @every5(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %cp = arith.constant 5 : index
    %cq = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %half = arith.constant 5.000000e-01 : f32
    %zero = arith.constant 0.000000e+00 : f32
    %host = memref.alloca() : memref<1xf32>
    memref.store %zero, %host[%c0] : memref<1xf32>
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i) = (0) to (32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %l = affine.load %in[%i] : memref<?xf32>
          %h = affine.load %in[%i + 1] : memref<?xf32>
          %s = arith.addf %l, %h : f32
          %v = arith.mulf %s, %half : f32
          affine.store %v, %out[%i] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      %phase = arith.remui %t, %cp : index
      %observe = arith.cmpi eq, %phase, %cq : index
      scf.if %observe {
        %from = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32, 1>
        enzymexla.memcpy %host, %from, %c4 : memref<1xf32>, memref<?xf32, 1>
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    %seen = memref.load %host[%c0] : memref<1xf32>
    llvm.return %seen : f32
  }

  llvm.func @every3(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %cp = arith.constant 3 : index
    %cq = arith.constant 2 : index
    %c32 = arith.constant 32 : index
    %half = arith.constant 5.000000e-01 : f32
    %zero = arith.constant 0.000000e+00 : f32
    %host = memref.alloca() : memref<1xf32>
    memref.store %zero, %host[%c0] : memref<1xf32>
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i) = (0) to (32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %l = affine.load %in[%i] : memref<?xf32>
          %h = affine.load %in[%i + 1] : memref<?xf32>
          %s = arith.addf %l, %h : f32
          %v = arith.mulf %s, %half : f32
          affine.store %v, %out[%i] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      %phase = arith.remui %t, %cp : index
      %observe = arith.cmpi eq, %phase, %cq : index
      scf.if %observe {
        %from = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32, 1>
        enzymexla.memcpy %host, %from, %c4 : memref<1xf32>, memref<?xf32, 1>
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    %seen = memref.load %host[%c0] : memref<1xf32>
    llvm.return %seen : f32
  }

  llvm.func @every7(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %cp = arith.constant 7 : index
    %cq = arith.constant 6 : index
    %c32 = arith.constant 32 : index
    %half = arith.constant 5.000000e-01 : f32
    %zero = arith.constant 0.000000e+00 : f32
    %host = memref.alloca() : memref<1xf32>
    memref.store %zero, %host[%c0] : memref<1xf32>
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i) = (0) to (32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %l = affine.load %in[%i] : memref<?xf32>
          %h = affine.load %in[%i + 1] : memref<?xf32>
          %s = arith.addf %l, %h : f32
          %v = arith.mulf %s, %half : f32
          affine.store %v, %out[%i] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      %phase = arith.remui %t, %cp : index
      %observe = arith.cmpi eq, %phase, %cq : index
      scf.if %observe {
        %from = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32, 1>
        enzymexla.memcpy %host, %from, %c4 : memref<1xf32>, memref<?xf32, 1>
      }
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    %seen = memref.load %host[%c0] : memref<1xf32>
    llvm.return %seen : f32
  }
}

// For p = 5 and k = 2, a cycle runs 2 + 2 + 1 iterations.
// K2-LABEL: loop-seam: @every5
// K2:         verdict: accepted
// K2:         T = 11:
// K2-NEXT:      R band [0, 2); needs buffer 0 = F^0 (u0)
// K2-SAME:      writes buffer 1 = F^2
// K2-NEXT:      R band [2, 4); needs buffer 1 = F^2 (u0)
// K2-SAME:      writes buffer 0 = F^4
// K2-NEXT:      source iteration 4 {switch: bands to the source iterations of the cycle}; needs buffer 0 = F^4 (u0)
// K2-SAME:      writes buffer 1 = F^5; publishes F^5 from buffer 1 to e0
// K2-NEXT:      R band [5, 7); needs buffer 1 = F^5 (u0)
// K2-NEXT:      R band [7, 9); needs buffer 0 = F^7 (u0)
// K2-NEXT:      source iteration 9 {{.*}}publishes F^10 from buffer 0 to e0
// K2-NEXT:      source iteration 10; needs buffer 0 = F^10 (u0){{.*}}writes buffer 1 = F^11{{$}}
// For p = 3 and k = 2, no nonzero even band count fits a cycle, so there are
// no cycles and plain bands pass over F^3, which never reaches the host.
// K2-LABEL: loop-seam: @every3
// K2:         verdict: rejected
// K2-NEXT:    failed L6.observe#u2 requirement unsupplied (bindCarryReadback): {{.*}}cannot be supplied by temporal bands of 2 iterations
// K2:         T = 11:
// K2-NEXT:      R band [0, 2)
// K2:         loop-seam: @every7
// For p = 7 and k = 2, parity allows two bands, not three.
// K2:         verdict: accepted
// K2:         T = 11:
// K2-NEXT:      R band [0, 2)
// K2-NEXT:      R band [2, 4)
// K2-NEXT:      source iteration 4 {switch: bands to the source iterations of the cycle}
// K2-NEXT:      source iteration 5
// K2-NEXT:      source iteration 6{{.*}}publishes F^7 from buffer 1 to e0

// For p = 7 and k = 3, a cycle runs 3 + 3 + 1. Odd k has no parity rule.
// K3-LABEL: loop-seam: @every7
// K3:         verdict: accepted
// K3:         T = 7:
// K3-NEXT:      R band [0, 3); needs buffer 0 = F^0 (u0)
// K3-SAME:      needs initial contents of F^2 in buffer 0 (u1); writes buffer 1 = F^3
// K3-NEXT:      R band [3, 6); needs buffer 1 = F^3 (u0)
// K3-NEXT:      source iteration 6 {{.*}}publishes F^7 from buffer 1 to e0

// A p = 5 cycle runs two band kernels and a source iteration, then a read back.
// IR-LABEL: llvm.func @every5
// IR:         %[[CYCLES:.+]] = arith.divui %{{.+}}, %c5{{(_[0-9]+)?}} : index
// IR:         scf.for %{{.+}} = %{{.+}} to %[[CYCLES]] step
// IR:         scf.for %{{.+}} = %{{.+}} to %c2{{(_[0-9]+)?}} step
// IR:         "enzymexla.barrier"
// IR-NOT:     "enzymexla.barrier"
// IR:         "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1)
// IR:         enzymexla.memcpy
// The iterations after the last whole cycle run as bands and source iterations.
// IR:         arith.divui %{{.+}}, %c2 : index
// IR:         "enzymexla.barrier"
// IR:         "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1)
// IR:         loop_seam.candidate = "R k=2 tile 8 threads 8"

// ODD-LABEL: loop-seam: @every5
// ODD:         near miss cycle-odd-bands: applied
// ODD-NEXT:    verdict: accepted
// ODD-LABEL: loop-seam: @every3
// ODD:         near miss cycle-odd-bands: applied
// ODD-NEXT:    verdict: rejected
// ODD-NEXT:    failed L2.entry requirement unsupplied (simulation): {{.*}}: T = 3: source iteration 2 (its reads) reads F^2 from buffer 0, which holds F^0 (at the switch: bands to the source iterations of the cycle)
// ODD-NEXT:    failed L6.bind#u4 requirement unsupplied (simulation): {{.*}}: T = 3: after the loop buffer 0 must hold F^2 (the other buffer), it holds F^0
