// RUN: rm -f %t.auto %t.w0 %t.odd
// RUN: enzymexlamlir-opt %s --loop-seam="report=%t.auto" -o /dev/null
// RUN: FileCheck %s --check-prefix=AUTO --input-file=%t.auto
// RUN: FileCheck %s --check-prefix=ROLE --input-file=%t.auto
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=256 band=4 backpressure=-1 protocol=graph report=%t.w0" | FileCheck %s --check-prefix=IR
// RUN: FileCheck %s --check-prefix=W0 --input-file=%t.w0
// RUN: FileCheck %s --check-prefix=BUILT --input-file=%t.w0
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=256 band=3 backpressure=2 protocol=graph report=%t.odd" -o /dev/null
// RUN: FileCheck %s --check-prefix=ODD --input-file=%t.odd
// RUN: enzymexlamlir-opt %s --loop-seam="backend=rocm verbose=true" 2>&1 | FileCheck %s --check-prefix=ROCM

module {
  // Four-point average over a 4096 x 4096 interior with an unwritten border.
  // Every iteration writes a third buffer, which rules out R.
  llvm.func @steps(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr, %d: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    %c4096 = arith.constant 4096 : index
    %quarter = arith.constant 2.500000e-01 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c4096, %c1, %c1, %c256, %c1, %c1) ({
        affine.parallel (%i, %j) = (0, 0) to (4096, 4096) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %up = affine.load %in[%i * 4098 + %j + 1] : memref<?xf32>
          %down = affine.load %in[%i * 4098 + %j + 8197] : memref<?xf32>
          %left = affine.load %in[%i * 4098 + %j + 4098] : memref<?xf32>
          %right = affine.load %in[%i * 4098 + %j + 4100] : memref<?xf32>
          %s0 = arith.addf %up, %down : f32
          %s1 = arith.addf %left, %right : f32
          %s2 = arith.addf %s0, %s1 : f32
          %v = arith.mulf %s2, %quarter : f32
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          affine.store %v, %out[%i * 4098 + %j + 4099] : memref<?xf32>
          %rec = "enzymexla.pointer2memref"(%d) : (!llvm.ptr) -> memref<?xf32>
          affine.store %v, %rec[%i * 4096 + %j] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// Each legal plan is listed with its role, the options that rebuild it, its
// estimates (cost per logical iteration first) and its working set.
// AUTO:      loop	steps:0	target=sm_120	iterations=?	guarded=0
// AUTO:      plan	steps:0	-	construction=none	{{[0-9.]+}}	0.00	0.00	0	1	{{[0-9.]+}}	{{[0-9.]+}}	0	G whole domain (the original)
// L2 graph plans keep slab-order=1 even where the unordered window fits in L2.
// AUTO:      plan	steps:0	-	construction=L2 slab-rows=16 band=2 backpressure=2 protocol=graph slab-order=1	{{.+}}	L2 slabs of 16 rows, band 2, backpressure 2, graph{{$}}
// AUTO:      plan	steps:0	-	construction=L2 slab-rows=256 band=4 backpressure=-1 protocol=graph slab-order=1	{{[0-9.]+}}	200.00	{{[0-9.]+}}	0	4	{{[0-9.]+}}	{{[0-9.]+}}	{{[0-9]+}}	L2 slabs of 256 rows, band 4, backpressure 0, graph
// The instead plan runs when its estimate at the run-time trip count is lower.
// ROLE-DAG:  plan	steps:0	chosen	construction=L2 {{.+}} protocol=graph slab-order={{[01]}}	{{.+}}, graph
// ROLE-DAG:  plan	steps:0	instead	construction=L2 {{.+}} protocol=stream	{{.+}}, stream

// backpressure=-1 disables capacity edges, since 0 means automatic.
// W0:        plan	steps:0	chosen	construction=L2 slab-rows=256 band=4 backpressure=-1 protocol=graph
// W0-NOT:    {{^}}plan	
// IR:        {loop_seam.candidate = "L2 slabs of 256 rows, band 4, backpressure 0, graph"}

// After the plans come what was built and the time each pass part took.
// BUILT:     built	steps:0	L2 slabs of 256 rows, band 4, backpressure 0, graph	{{.*}}skewed bands, graph{{.*}}
// BUILT-NEXT: time	steps:0	recover_ms={{[0-9.]+}}	candidates={{[0-9]+}}	legal=1	plan_ms={{[0-9.]+}}	select_ms={{[0-9.]+}}	emit_ms={{[0-9.]+}}

// A rejected plan lists its violations. With no legal plan, the original stays.
// ODD:       rejected	steps:0	construction=L2 slab-rows=256 band=3 backpressure=2 protocol=graph slab-order=1	a graph band must hold an even number of logical iterations | requirement unsupplied: L2.entry: T = 6: L2 replay 1 [3, 6) (the captured first iteration) reads F^3 from buffer 0, which holds F^2 | {{.*}}	L2 slabs of 256 rows, band 3, backpressure 2, graph
// ODD:       built	steps:0	the original
// ODD-NEXT:  time	steps:0	recover_ms={{[0-9.]+}}	candidates=1	legal=0

// ROCM:      remark: loop-seam: not transformed: the automatic choice is calibrated on CUDA GPUs only; name a construction
// ROCM-NOT:  loop_seam.candidate
