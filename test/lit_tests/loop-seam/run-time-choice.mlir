// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis="candidates=true" -o /dev/null | FileCheck %s --check-prefix=FACTS
// RUN: enzymexlamlir-opt %s --loop-seam | FileCheck %s --check-prefix=AUTO
// RUN: enzymexlamlir-opt %s --loop-seam="protocol=graph" | FileCheck %s --check-prefix=ORIG

// A graph has a one-time cost, so auto picks it only for enough iterations.
// For a run-time count, its estimate and the best plan's without one-time costs
// are compared at that count, before the stream is created.

module {
  // Four-point average over a 4096 x 4096 interior with an unwritten border.
  // Every iteration writes a third buffer, which rules out R.
  llvm.func @steps_at_run_time(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr, %d: !llvm.ptr) {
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

  llvm.func @few_steps(%a: !llvm.ptr, %b: !llvm.ptr, %d: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c7 = arith.constant 7 : index
    %c256 = arith.constant 256 : index
    %c4096 = arith.constant 4096 : index
    %quarter = arith.constant 2.500000e-01 : f32
    %r:2 = scf.for %t = %c0 to %c7 step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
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

  llvm.func @many_steps(%a: !llvm.ptr, %b: !llvm.ptr, %d: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c100000 = arith.constant 100000 : index
    %c256 = arith.constant 256 : index
    %c4096 = arith.constant 4096 : index
    %quarter = arith.constant 2.500000e-01 : f32
    %r:2 = scf.for %t = %c0 to %c100000 step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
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

// FACTS:      loop-seam: @steps_at_run_time loop 0 (scf.for)
// FACTS:        chosen: L2 slabs of {{[0-9]+}} rows, band {{[0-9]+}}, backpressure {{[1-9]}}, graph
// FACTS-NEXT:   one-time cost: {{[0-9]+}} us; per iteration {{[0-9.]+}} us in full bands of {{[0-9]+}}, {{[0-9.]+}} us outside
// FACTS-NEXT:   instead: L2 slabs of {{[0-9]+}} rows, band {{[0-9]+}}, backpressure 0, stream when its estimated run is shorter (the chosen plan first at T = {{[0-9]+}}, at every T from {{[0-9]+}} on)
// A constant trip count lets the pass rank plans by total cost.
// FACTS:      loop-seam: @few_steps loop 0 (scf.for)
// FACTS:        logical iterations: 7, known at compile time
// FACTS-NEXT:   chosen: L2 slabs of {{[0-9]+}} rows, band {{[0-9]+}}, backpressure 0, stream
// FACTS-NOT:    one-time cost
// FACTS:      loop-seam: @many_steps loop 0 (scf.for)
// FACTS:        logical iterations: 100000, known at compile time
// FACTS-NEXT:   chosen: L2 slabs of {{[0-9]+}} rows, band {{[0-9]+}}, backpressure {{[1-9]}}, graph
// FACTS-NOT:    one-time cost

// Inside the guard, the estimates decide between the graph and plain launches.
// AUTO-LABEL: llvm.func @steps_at_run_time
// AUTO:         scf.if %{{.+}} -> (!llvm.ptr, !llvm.ptr) {
// AUTO:           arith.uitofp %{{.+}} : i64 to f64
// AUTO:           %[[WINS:.+]] = arith.cmpf olt, %{{.+}}, %{{.+}} : f64
// AUTO-NEXT:      scf.if %[[WINS]] {
// AUTO-NOT:         "enzymexla.gpu_wrapper"
// AUTO:             enzymexla.gpu_stream_create
// AUTO:             enzymexla.gpu_graph_capture
// AUTO:             enzymexla.gpu_graph_launch
// AUTO:             enzymexla.gpu_stream_synchronize
// AUTO-NEXT:        enzymexla.gpu_stream_destroy
// AUTO:           } else {
// AUTO-NOT:         enzymexla.gpu_stream_create
// AUTO-NOT:         async.execute
// AUTO:             "enzymexla.gpu_wrapper"
// AUTO-NOT:         enzymexla.gpu_graph_capture
// AUTO:           scf.yield
// AUTO:         } else {
// AUTO:           scf.for {{.+}} iter_args(%{{.+}} = %arg1, %{{.+}} = %arg2)
// AUTO:         } {loop_seam.candidate = "L2 slabs of {{[0-9]+}} rows, band {{[0-9]+}}, backpressure {{[1-9]}}, graph", loop_seam.instead = "L2 slabs of {{[0-9]+}} rows, band {{[0-9]+}}, backpressure 0, stream"}
// AUTO-LABEL: llvm.func @few_steps
// AUTO-NOT:     arith.cmpf
// AUTO-NOT:     enzymexla.gpu_graph_capture
// AUTO:         {loop_seam.candidate = "L2 slabs of {{[0-9]+}} rows, band {{[0-9]+}}, backpressure 0, stream"}
// AUTO-LABEL: llvm.func @many_steps
// AUTO-NOT:     arith.cmpf
// AUTO:         enzymexla.gpu_graph_capture
// AUTO:         {loop_seam.candidate = "L2 slabs of {{[0-9]+}} rows, band {{[0-9]+}}, backpressure {{[1-9]}}, graph{{( without slab order)?}}"}

// With protocol=graph the comparison joins the guard. A constant count below a
// band never captures, and for 7 steps plain launches beat the source loop.
// ORIG-LABEL: llvm.func @steps_at_run_time
// ORIG:         %[[WINS:.+]] = arith.cmpf olt, %{{.+}}, %{{.+}} : f64
// ORIG-NEXT:    %[[GUARD:.+]] = arith.andi %{{.+}}, %[[WINS]] : i1
// ORIG-NEXT:    scf.if %[[GUARD]] -> (!llvm.ptr, !llvm.ptr) {
// ORIG-NOT:       arith.cmpf
// ORIG:           enzymexla.gpu_stream_create
// ORIG:           enzymexla.gpu_graph_capture
// ORIG:           enzymexla.gpu_stream_synchronize
// ORIG-NEXT:      enzymexla.gpu_stream_destroy
// ORIG:         } else {
// ORIG-NEXT:      scf.for {{.+}} iter_args(%{{.+}} = %arg1, %{{.+}} = %arg2)
// ORIG:         } {loop_seam.candidate = "L2 slabs of {{[0-9]+}} rows, band {{[0-9]+}}, backpressure {{[1-9]}}, graph", loop_seam.instead = "the original"}
// ORIG-LABEL: llvm.func @few_steps
// ORIG-NOT:     arith.cmpf
// ORIG:         {loop_seam.candidate = "L2 slabs of {{[0-9]+}} rows, band {{8|12}}, backpressure {{[1-9]}}, graph"}
// ORIG-LABEL: llvm.func @many_steps
// ORIG-NOT:     arith.cmpf
// ORIG:         enzymexla.gpu_graph_capture
// ORIG-NOT:     loop_seam.instead
