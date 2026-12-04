// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=G slab-rows=8"' -o /dev/null | FileCheck %s --check-prefix=PLAN
// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis='plan="construction=G slab-rows=8" near-miss=host-every-plus-one' -o /dev/null | FileCheck %s --check-prefix=PLAN
// RUN: enzymexlamlir-opt %s --loop-seam="verbose=true" -o /dev/null 2>&1 | FileCheck %s --check-prefix=AUTO

// Readbacks every 2^61 + 1 steps push the plan check's trip counts past int64.

module {
  llvm.func @huge_period(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) -> f32 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %period = arith.constant 2305843009213693953 : index
    %last = arith.constant 2305843009213693952 : index
    %c4 = arith.constant 4 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %half = arith.constant 5.0e-1 : f32
    %zero = arith.constant 0.0e+0 : f32
    %host = memref.alloca() : memref<1xf32>
    memref.store %zero, %host[%c0] : memref<1xf32>
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c16, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i, %j) = (0, 0) to (16, 32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %x = affine.load %in[%i * 32 + %j] : memref<?xf32>
          %y = arith.mulf %x, %half : f32
          affine.store %y, %out[%i * 32 + %j] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      %phase = arith.remui %t, %period : index
      %observe = arith.cmpi eq, %phase, %last : index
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

// PLAN:      loop-seam: @huge_period loop 0 (scf.for)
// PLAN:        carry use: host readback of the updated state (4 bytes), every 2305843009213693953 logical iterations
// PLAN:        verdict: rejected
// PLAN-NEXT:   failed L4.template construction unsupported (simulation): {{.*}}: the iteration counts a check of the plan needs are past int64

// AUTO:      remark: loop-seam: no candidate beats the original; {{.*}}: L4.template: the iteration counts a check of the plan needs are past int64
