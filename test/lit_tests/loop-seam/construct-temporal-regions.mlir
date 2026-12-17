// RUN: enzymexlamlir-opt %s --loop-seam="construction=RL2 k=2 tile=8,4,1 threads=32 slab-rows=6 band=2 backpressure=2 protocol=graph slab-order=1" | FileCheck %s
// RUN: enzymexlamlir-opt %s --loop-seam="construction=RL2 k=2 tile=8,4,1 threads=32 slab-rows=6 band=2 backpressure=2 protocol=graph slab-order=0" | FileCheck %s --check-prefix=UNORDERED
// RUN: enzymexlamlir-opt %s --loop-seam="construction=RL2 k=2 tile=8,4,1 threads=32 slab-rows=18 band=2 protocol=stream" | FileCheck %s --check-prefix=TAIL
// RUN: enzymexlamlir-opt %s --loop-seam="construction=RL2 k=2 tile=8,4,1 threads=32 slab-rows=4 band=2 protocol=stream verbose=true" -o /dev/null 2>&1 | FileCheck %s --check-prefix=LAYERS
// RUN: enzymexlamlir-opt %s --loop-seam="construction=RL2 k=8 tile=8,4,1 threads=32 slab-rows=6 band=2 protocol=stream verbose=true" -o /dev/null 2>&1 | FileCheck %s --check-prefix=REACH
// RUN: enzymexlamlir-opt %s --loop-seam="construction=RL2 k=2 tile=8,4,1 threads=32 slab-rows=6 band=3 backpressure=2 protocol=graph verbose=true" -o /dev/null 2>&1 | FileCheck %s --check-prefix=ODD
// RUN: enzymexlamlir-opt %s --loop-seam="construction=RL2 k=2 tile=8,4,1 threads=32 slab-rows=6 band=2 backpressure=1 protocol=graph verbose=true" -o /dev/null 2>&1 | FileCheck %s --check-prefix=W1

// The outer IV flattens four six-row planes. An RL2 slab spans whole six-row
// tile layers. At k = 2, a band kernel reaches two rows beyond its output.

module {
  llvm.func @planes(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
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
}

// Each launch waits for the preceding kernel on its slab and both neighbors,
// the previous slab of the same kernel, and the next kernel two slabs back.
// CHECK-LABEL: llvm.func @planes
// CHECK:         enzymexla.gpu_stream_create
// CHECK:         enzymexla.gpu_graph_capture
// CHECK:           enzymexla.gpu_capture_dependencies %{{.+}}, %{{.+}}[%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}] :
// CHECK:           %[[FIRST:.+]] = arith.muli %{{.+}}, %c1{{.*}} : index
// CHECK-NEXT:      "enzymexla.stream2token"
// CHECK:           async.execute
// CHECK:             "enzymexla.gpu_wrapper"(%c4{{.*}}, %c2{{.*}}, %c1{{.*}}, %c32{{.*}}, %c1{{.*}}, %c1{{.*}})
// CHECK:               affine.parallel (%{{.+}}, %{{.+}}, %[[LAYER:.+]]) = (0, 0, 0) to (4, 2, 1) {
// CHECK:                 %[[L:.+]] = arith.index_cast %[[LAYER]] : index to i32
// CHECK-NEXT:            %[[F:.+]] = arith.index_cast %[[FIRST]] : index to i32
// CHECK-NEXT:            arith.addi %[[L]], %[[F]] : i32
// CHECK:                 "enzymexla.barrier"
// CHECK:           enzymexla.gpu_capture_record
// CHECK:         enzymexla.gpu_graph_launch
// CHECK:         enzymexla.gpu_stream_synchronize
// Leftover source iterations run as in the source.
// CHECK:         scf.for
// CHECK:           "enzymexla.gpu_wrapper"(%c6, %c4, %c1, %c32, %c1, %c1)
// CHECK:       {loop_seam.candidate = "RL2 R k=2 tile 8x4x1 threads 32 in L2 slabs of 6 rows, band 2 band kernels, backpressure 2, graph"}

// slab-order=0 drops the edge from the previous slab of the same kernel.
// UNORDERED-LABEL: llvm.func @planes
// UNORDERED:         enzymexla.gpu_graph_capture
// UNORDERED:           enzymexla.gpu_capture_dependencies %{{.+}}, %{{.+}}[%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}] :

// Three-layer slabs leave a one-layer last slab with its own band kernel.
// TAIL-LABEL: llvm.func @planes
// TAIL-NOT:     enzymexla.gpu_stream_create
// TAIL:         %[[LAST:.+]] = arith.cmpi eq, %{{.+}}, %c1{{.*}} : index
// TAIL-NEXT:    scf.if %[[LAST]] {
// TAIL:           "enzymexla.gpu_wrapper"(%c4{{.*}}, %c2{{.*}}, %c1{{.*}}, %c32
// TAIL:             affine.parallel (%{{.+}}, %{{.+}}, %{{.+}}) = (0, 0, 0) to (4, 2, 1) {
// TAIL:           "enzymexla.gpu_wrapper"(%c4{{.*}}, %c2{{.*}}, %c3{{.*}}, %c32
// TAIL:             affine.parallel (%{{.+}}, %{{.+}}, %{{.+}}) = (0, 0, 0) to (4, 2, 3) {
// TAIL:       {loop_seam.candidate = "RL2 R k=2 tile 8x4x1 threads 32 in L2 slabs of 18 rows, band 2 band kernels, backpressure 0, stream"}

// LAYERS: remark: loop-seam: no candidate beats the original; RL2 {{.+}}: slabs of 4 rows are not whole layers of tiles (6 rows each)

// REACH: remark: loop-seam: no candidate beats the original; RL2 {{.+}}: slabs of 6 rows are thinner than the 8 rows a band kernel reaches: it would depend on slabs beyond its neighbours

// ODD: remark: loop-seam: no candidate beats the original; RL2 {{.+}}: a graph band must hold an even number of band kernels, each of which moves the state to the other buffer

// W1: remark: loop-seam: no candidate beats the original; RL2 {{.+}}: backpressure 1 would make a launch wait for one captured after it
