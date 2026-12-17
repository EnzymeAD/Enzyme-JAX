// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis="candidates=true" -o /dev/null | FileCheck %s --check-prefix=FACTS
// RUN: enzymexlamlir-opt %s --loop-seam | FileCheck %s --check-prefix=AUTO
// RUN: rm -f %t.report
// RUN: enzymexlamlir-opt %s --loop-seam="report=%t.report" -o /dev/null
// RUN: FileCheck %s --check-prefix=ORDER --input-file=%t.report

// The automatic choice between R and RL2 (R over slabs) uses the memory model.

module {
  // Seven-point average on 256 x 256 x 256 cells. Two 65 MiB buffers exceed L2.
  llvm.func @large(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c256 = arith.constant 256 : index
    %w7 = arith.constant 0.142857149 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c256, %c256, %c1, %c256, %c1, %c1) ({
        affine.parallel (%y, %x) = (0, 0) to (65536, 256) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %c = affine.load %in[%y * 258 + %x + 66307] : memref<?xf32>
          %xm = affine.load %in[%y * 258 + %x + 66306] : memref<?xf32>
          %xp = affine.load %in[%y * 258 + %x + 66308] : memref<?xf32>
          %ym = affine.load %in[%y * 258 + %x + 66049] : memref<?xf32>
          %yp = affine.load %in[%y * 258 + %x + 66565] : memref<?xf32>
          %zm = affine.load %in[%y * 258 + %x + 259] : memref<?xf32>
          %zp = affine.load %in[%y * 258 + %x + 132355] : memref<?xf32>
          %s0 = arith.addf %c, %xm : f32
          %s1 = arith.addf %s0, %xp : f32
          %s2 = arith.addf %s1, %ym : f32
          %s3 = arith.addf %s2, %yp : f32
          %s4 = arith.addf %s3, %zm : f32
          %s5 = arith.addf %s4, %zp : f32
          %v = arith.mulf %s5, %w7 : f32
          affine.store %v, %out[%y * 258 + %x + 66307] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  // Four planes of six rows of 32 cells. Both buffers fit in L2.
  llvm.func @small(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c6 = arith.constant 6 : index
    %c32 = arith.constant 32 : index
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c6, %c4, %c1, %c32, %c1, %c1) ({
        %q = arith.constant 2.500000e-01 : f32
        affine.parallel (%y, %x) = (0, 0) to (24, 32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %n0 = affine.load %in[%y * 34 + %x + 1] : memref<?xf32>
          %s0 = affine.load %in[%y * 34 + %x + 69] : memref<?xf32>
          %w0 = affine.load %in[%y * 34 + %x + 34] : memref<?xf32>
          %e0 = affine.load %in[%y * 34 + %x + 36] : memref<?xf32>
          %a0 = arith.addf %n0, %s0 : f32
          %a1 = arith.addf %a0, %w0 : f32
          %a2 = arith.addf %a1, %e0 : f32
          %v = arith.mulf %a2, %q : f32
          affine.store %v, %out[%y * 34 + %x + 35] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  // Each cell writes one local field and scatters three to distinct
  // neighbours on a 256 x 128 x 128 grid.
  llvm.func @fields(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c128 = arith.constant 128 : index
    %c256 = arith.constant 256 : index
    %w = arith.constant 2.500000e-01 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %k = "enzymexla.gpu_wrapper"(%c128, %c128, %c1, %c256, %c1, %c1) ({
        affine.parallel (%y, %x) = (0, 0) to (16384, 256) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          %f0 = affine.load %in[%y * 260 + %x + 66560] : memref<?xf32>
          %f1 = affine.load %in[%y * 260 + %x + 4459520] : memref<?xf32>
          %f2 = affine.load %in[%y * 260 + %x + 8852480] : memref<?xf32>
          %f3 = affine.load %in[%y * 260 + %x + 13245440] : memref<?xf32>
          %s0 = arith.addf %f0, %f1 : f32
          %s1 = arith.addf %f2, %f3 : f32
          %s2 = arith.addf %s0, %s1 : f32
          %m = arith.mulf %s2, %w : f32
          %g0 = arith.subf %m, %f0 : f32
          affine.store %g0, %out[%y * 260 + %x + 66560] : memref<?xf32>
          %g1 = arith.subf %m, %f1 : f32
          affine.store %g1, %out[%y * 260 + %x + 4459521] : memref<?xf32>
          %g2 = arith.subf %m, %f2 : f32
          affine.store %g2, %out[%y * 260 + %x + 8852740] : memref<?xf32>
          %g3 = arith.subf %m, %f3 : f32
          affine.store %g3, %out[%y * 260 + %x + 13278720] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// A plan that keeps values on chip beats the source loop.
// FACTS:      loop-seam: @large loop 0 (scf.for)
// FACTS:        best RL2: RL2 R k={{[0-9]}} tile {{[0-9x]+}} threads {{[0-9]+}} in L2 slabs of {{[0-9]+}} rows
// FACTS:        chosen: {{(RL2 )?}}R k={{[0-9]}} tile
// The working set fits in L2, so the model charges no DRAM traffic.
// FACTS:      loop-seam: @small loop 0 (scf.for)
// FACTS:        chosen: {{(RL2 )?}}R k={{[0-9]}} tile
// Band kernels run in a graph, or in stream order when the run is too short.
// FACTS:      loop-seam: @fields loop 0 (scf.for)
// FACTS:        chosen: RL2 R k={{[0-9]}} tile {{[0-9x]+}} threads {{[0-9]+}} in L2 slabs of {{[0-9]+}} rows, band {{[0-9]+}} band kernels, backpressure {{[1-9]}}, graph
// FACTS-NEXT:   one-time cost: {{[0-9]+}} us; per iteration {{[0-9.]+}} us in full bands of {{[0-9]+}}, {{[0-9.]+}} us outside
// FACTS-NEXT:   instead: {{(RL2 )?}}R k={{[0-9]}} tile {{[0-9x]+}} threads {{[0-9]+}}{{( in L2 slabs of [0-9]+ rows, band [0-9]+ band kernels, backpressure 0, stream)?}} when its estimated run is shorter

// AUTO-LABEL: llvm.func @large
// AUTO:         {loop_seam.candidate = "{{(RL2 )?}}R k={{[0-9]}} tile
// AUTO-LABEL: llvm.func @small
// AUTO:         {loop_seam.candidate = "{{(RL2 )?}}R k={{[0-9]}} tile
// The estimates at the run-time trip count pick the graph or the stream path.
// AUTO-LABEL: llvm.func @fields
// AUTO:         %[[WINS:.+]] = arith.cmpf olt, %{{.+}}, %{{.+}} : f64
// AUTO-NEXT:    scf.if %[[WINS]] {
// AUTO:           enzymexla.gpu_stream_create
// AUTO:           enzymexla.gpu_graph_capture
// AUTO:             "enzymexla.barrier"
// AUTO:           enzymexla.gpu_graph_launch
// AUTO-NOT:       enzymexla.gpu_graph_capture
// AUTO:             "enzymexla.barrier"
// AUTO-NOT:       enzymexla.gpu_graph_capture
// AUTO:         } {loop_seam.candidate = "RL2 R k={{[0-9]}} {{.+}}, graph", loop_seam.instead = "{{(RL2 )?}}R k={{[0-9]}} tile {{[^"]+}}"}

// L2 graphs keep the slab order, and so does RL2 when the working set fits in
// L2. Otherwise RL2 drops it if the slab window is predicted to stay in L2.
// ORDER-LABEL: {{^}}loop	large:0
// ORDER-NOT:   {{^}}plan	large:0	{{.*}}construction=L2 {{.*}}slab-order=0
// ORDER:       {{^}}plan	large:0	-	construction=RL2 {{.+}} protocol=graph slab-order=0	{{.+}}, graph without slab order
// ORDER:       {{^}}plan	large:0	-	construction=RL2 {{.+}} protocol=graph slab-order=1	{{.+}}, graph{{$}}
// ORDER-LABEL: {{^}}loop	small:0
// ORDER-NOT:   slab-order=0
// ORDER-LABEL: {{^}}loop	fields:0
