// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=3 tile=8 threads=8" steps=2003' -o /dev/null | FileCheck %s --check-prefix=K3
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=G slab-rows=8"' -o /dev/null | FileCheck %s --check-prefix=G
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=G slab-rows=8" near-miss=host-every-plus-one' -o /dev/null | FileCheck %s --check-prefix=LATE
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=R k=4 tile=8 threads=8" near-miss=late-publish' -o /dev/null | FileCheck %s --check-prefix=DELAY
// RUN: enzymexlamlir-opt %s --loop-seam="verbose=true" -o /dev/null 2>&1 | FileCheck %s --check-prefix=AUTO

// Readback periods are 1000, 1024 (a mask) and 10^9 + 7. Checked trip counts do
// not grow with the period, and the simulation compresses repeated launches.

module {
  llvm.func @every1000(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %cp = arith.constant 1000 : index
    %cq = arith.constant 999 : index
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

  llvm.func @every1000000007(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %cp = arith.constant 1000000007 : index
    %cq = arith.constant 1000000006 : index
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

  llvm.func @mask1024(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %cmask = arith.constant 1023 : i32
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
      %ti = arith.index_cast %t : index to i32
      %phase = arith.andi %ti, %cmask : i32
      %observe = arith.cmpi eq, %phase, %cmask : i32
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

// At k = 3 a 1000-step cycle is 333 bands and one source iteration.
// K3-LABEL: loop-seam: @every1000
// K3:         verdict: accepted
// K3:         T = 2003:
// K3-NEXT:      R band [0, 3); needs buffer 0 = F^0 (u0)
// K3-NEXT:      R band [3, 6)
// K3-NEXT:      R band [6, 9)
// K3-NEXT:      ... 327 more like these
// K3-NEXT:      R band [990, 993)
// K3-NEXT:      R band [993, 996)
// K3-NEXT:      R band [996, 999)
// K3-NEXT:      source iteration 999 {switch: bands to the source iterations of the cycle}{{.*}}writes buffer 0 = F^1000; publishes F^1000 from buffer 0 to e0
// K3:           source iteration 1999 {{.*}}publishes F^2000 from buffer 0 to e0
// K3-NEXT:      source iteration 2000;
// K3-NEXT:      source iteration 2001;
// K3-NEXT:      source iteration 2002;
// K3-LABEL: loop-seam: @every1000000007
// K3:         verdict: accepted
// K3-LABEL: loop-seam: @mask1024
// K3:         carry use: host readback of the updated state (4 bytes), every 1024 logical iterations
// K3:         verdict: accepted

// G-LABEL: loop-seam: @every1000
// G:         verdict: accepted
// G-LABEL: loop-seam: @every1000000007
// G:         verdict: accepted
// G-LABEL: loop-seam: @mask1024
// G:         verdict: accepted

// Host points every p + 1 iterations are rejected at the first observation.
// LATE-LABEL: loop-seam: @every1000000007
// LATE:         near miss host-every-plus-one: applied
// LATE-NEXT:    verdict: rejected
// LATE-NEXT:    failed L6.observe#u2 requirement unsupplied (simulation): {{.*}}: T = 1000000007: F^1000000007 never reaches the host

// Publishing two bands late fails at the first observation. The near miss does
// not apply where a cycle's source-ordered tail publishes the observed version.
// DELAY-LABEL: loop-seam: @every1000
// DELAY:         near miss late-publish: applied
// DELAY-NEXT:    verdict: rejected
// DELAY-NEXT:    failed L3.published legality failure (simulation): {{.*}}: T = 1002: the host point after source iteration 1001 reads F^1000 from buffer
// DELAY-LABEL: loop-seam: @every1000000007
// DELAY:         near miss late-publish: does not apply
// DELAY-LABEL: loop-seam: @mask1024
// DELAY:         near miss late-publish: applied
// DELAY-NEXT:    verdict: rejected

// AUTO-COUNT-3: remark: loop-seam: built R k=
// AUTO-NOT:     remark
