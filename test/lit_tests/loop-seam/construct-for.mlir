// RUN: enzymexlamlir-opt %s --loop-seam="construction=G slab-rows=4" | FileCheck %s --check-prefix=SLABS
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=4 band=2 protocol=stream" | FileCheck %s --check-prefix=SKEW
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=4 band=2 backpressure=2 protocol=graph slab-order=1" | FileCheck %s --check-prefix=CAPTURE
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=4 band=2 backpressure=2 protocol=graph slab-order=0" | FileCheck %s --check-prefix=UNORDERED
// RUN: enzymexlamlir-opt %s --loop-seam="construction=G slab-rows=5" | FileCheck %s --check-prefix=TAIL

// The scf.for swaps its state buffers through iter_args. Each rewrite runs
// only if the loop runs and the buffers do not overlap, else the source loop.

module {
  // Four-point average over the 16 x 32 interior of an 18 x 34 grid.
  llvm.func @gather_steps(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %quarter = arith.constant 2.500000e-01 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c16, %c1, %c1, %c32, %c1, %c1) ({
        affine.parallel (%i, %j) = (0, 0) to (16, 32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %up = affine.load %in[%i * 34 + %j + 1] : memref<?xf32>
          %down = affine.load %in[%i * 34 + %j + 69] : memref<?xf32>
          %left = affine.load %in[%i * 34 + %j + 34] : memref<?xf32>
          %right = affine.load %in[%i * 34 + %j + 36] : memref<?xf32>
          %s0 = arith.addf %up, %down : f32
          %s1 = arith.addf %left, %right : f32
          %s2 = arith.addf %s0, %s1 : f32
          %v = arith.mulf %s2, %quarter : f32
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          affine.store %v, %out[%i * 34 + %j + 35] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }

  // The same stencil maps rows to grid Y with two 16-thread blocks per row.
  llvm.func @rows_in_grid_y(%n: i64, %a: !llvm.ptr, %b: !llvm.ptr) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c16 = arith.constant 16 : index
    %c32 = arith.constant 32 : index
    %quarter = arith.constant 2.500000e-01 : f32
    %steps = arith.index_cast %n : i64 to index
    %r:2 = scf.for %t = %c0 to %steps step %c1 iter_args(%src = %a, %dst = %b) -> (!llvm.ptr, !llvm.ptr) {
      %w = "enzymexla.gpu_wrapper"(%c2, %c16, %c1, %c16, %c1, %c1) ({
        affine.parallel (%i, %j) = (0, 0) to (16, 32) {
          %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
          %up = affine.load %in[%i * 34 + %j + 1] : memref<?xf32>
          %down = affine.load %in[%i * 34 + %j + 69] : memref<?xf32>
          %left = affine.load %in[%i * 34 + %j + 34] : memref<?xf32>
          %right = affine.load %in[%i * 34 + %j + 36] : memref<?xf32>
          %s0 = arith.addf %up, %down : f32
          %s1 = arith.addf %left, %right : f32
          %s2 = arith.addf %s0, %s1 : f32
          %v = arith.mulf %s2, %quarter : f32
          %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
          affine.store %v, %out[%i * 34 + %j + 35] : memref<?xf32>
        }
        "enzymexla.polygeist_yield"() : () -> ()
      }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
      scf.yield %dst, %src : !llvm.ptr, !llvm.ptr
    }
    llvm.return
  }
}

// G runs each iteration as slab launches that keep the source's block shape.
// SLABS-LABEL: llvm.func @gather_steps
// SLABS:         llvm.ptrtoint %arg1
// SLABS:         llvm.ptrtoint %arg2
// SLABS:         %[[OK:.+]] = arith.andi
// SLABS:         scf.if %[[OK]] -> (!llvm.ptr, !llvm.ptr) {
// SLABS:           scf.for %[[T:.+]] = %{{.+}} to %{{.+}} step
// SLABS:             scf.for %[[S:.+]] = %{{.+}} to %c4{{.*}} step
// SLABS:               %[[OFF:.+]] = arith.muli %[[S]], %c4
// SLABS:               %[[EVEN:.+]] = arith.cmpi eq
// SLABS:               %[[SRC:.+]] = llvm.select %[[EVEN]], %arg1, %arg2
// SLABS:               "enzymexla.gpu_wrapper"(%c4{{.*}}, %c1{{.*}}, %c1{{.*}}, %c32
// SLABS:                 affine.parallel (%[[R:.+]]) = (0) to (4)
// SLABS-NEXT:              affine.parallel (%[[X:.+]]) = (0) to (32)
// SLABS-NEXT:                %[[ROW:.+]] = affine.apply #{{.+}}(%[[R]])[%[[OFF]]]
// SLABS:                   "enzymexla.pointer2memref"(%[[SRC]])
// SLABS:                   affine.load %{{.+}}[%[[ROW]] * 34 + %[[X]] + 1]
// The loop's results are the pointers its last iteration yields.
// SLABS:           scf.yield
// SLABS:         } else {
// SLABS:           scf.for {{.+}} iter_args
// SLABS:         } {loop_seam.candidate = "G slabs of 4 rows"}

// A slab launch keeps grid x and block x and puts the slab's rows in grid y.
// SLABS-LABEL: llvm.func @rows_in_grid_y
// SLABS:             scf.for %[[S:.+]] = %{{.+}} to %c4{{.*}} step
// SLABS:               %[[OFF:.+]] = arith.muli %[[S]], %c4
// SLABS:               "enzymexla.gpu_wrapper"(%c2{{.*}}, %c4{{.*}}, %c1{{.*}}, %c16{{.*}}, %c1{{.*}}, %c1{{.*}})
// SLABS-NEXT:            affine.parallel (%[[BX:.+]], %[[R:.+]]) = (0, 0) to (2, 4)
// SLABS-NEXT:              affine.parallel (%[[TX:.+]]) = (0) to (16)
// SLABS-NEXT:                %[[X:.+]] = affine.apply #{{.+}}(%[[BX]], %[[TX]])
// SLABS-NEXT:                %[[ROW:.+]] = affine.apply #{{.+}}(%[[R]])[%[[OFF]]]
// SLABS:                     affine.load %{{.+}}[%[[ROW]] * 34 + %[[X]] + 1]
// SLABS:         } {loop_seam.candidate = "G slabs of 4 rows"}

// Wave w runs iteration j of a band on slab w - j when that slab exists.
// SKEW-LABEL: llvm.func @gather_steps
// SKEW:         arith.divui
// SKEW:         arith.remui
// SKEW:         scf.for %[[B:.+]] = %{{.+}} to %{{.+}} step
// SKEW:           scf.for %[[W:.+]] = %{{.+}} to %{{.+}} step
// SKEW:             scf.for %[[I:.+]] = %{{.+}} to %{{.+}} step
// SKEW:               %[[S:.+]] = arith.subi %[[W]],
// SKEW:               arith.cmpi sge, %[[S]]
// SKEW:               arith.cmpi slt, %[[S]]
// SKEW:               scf.if
// SKEW:                 "enzymexla.gpu_wrapper"
// SKEW:         {loop_seam.candidate = "L2 slabs of 4 rows, band 2, backpressure 0, stream"}

// The band graph has iteration, slab-order and capacity edges. The new stream
// is used only if created and the device synchronizes, else the default stream.
// CAPTURE-LABEL: llvm.func @gather_steps
// CAPTURE:         %[[NULL:.+]] = llvm.mlir.zero : !llvm.ptr
// CAPTURE:         %[[MADE:.+]] = enzymexla.gpu_stream_create : !llvm.ptr
// CAPTURE:         %[[CREATED:.+]] = llvm.icmp "ne" %[[MADE]], %[[NULL]]
// CAPTURE:         %[[HAVE:.+]] = scf.if %[[CREATED]] -> (i1) {
// CAPTURE-NEXT:      %[[SYNCED:.+]] = enzymexla.gpu_device_synchronize
// CAPTURE-NEXT:      scf.yield %[[SYNCED]] : i1
// CAPTURE-NEXT:    } else {
// CAPTURE:           scf.yield %false : i1
// CAPTURE:         scf.if %{{.+}} {
// CAPTURE-NEXT:      enzymexla.gpu_stream_destroy %[[MADE]]
// CAPTURE:         %[[STRM:.+]] = arith.select %[[HAVE]], %[[MADE]], %[[NULL]] : !llvm.ptr
// CAPTURE:         %[[GRAPH:.+]] = scf.if %[[HAVE]] -> (!llvm.ptr) {
// CAPTURE:           %[[NODES:.+]] = llvm.alloca %{{.+}} x !llvm.ptr
// Clear the node table before recording captured launches.
// CAPTURE:           scf.for
// CAPTURE:             llvm.store %{{.+}}, %{{.+}} : !llvm.ptr, !llvm.ptr
// CAPTURE:           %[[CAPTURED:.+]] = enzymexla.gpu_graph_capture %[[STRM]] : !llvm.ptr -> !llvm.ptr {
// CAPTURE:             enzymexla.gpu_capture_dependencies %[[STRM]], %[[NODES]][%{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}, %{{.+}}]
// CAPTURE:             enzymexla.stream2token
// CAPTURE:             async.execute
// CAPTURE:               "enzymexla.gpu_wrapper"
// CAPTURE:             enzymexla.gpu_capture_record %[[STRM]], %[[NODES]][
// CAPTURE:           }
// CAPTURE:           scf.yield %[[CAPTURED]] : !llvm.ptr
// CAPTURE:         } else {
// CAPTURE:           scf.yield %[[NULL]] : !llvm.ptr
// CAPTURE:         }
// Full bands replay until a replay fails. From then on, or without a graph,
// bands run as plain launches in stream order, which every graph edge allows.
// CAPTURE:         %[[REPLAY:.+]] = llvm.icmp "ne" %[[GRAPH]], %[[NULL]]
// CAPTURE:         scf.for %{{.+}} = %{{.+}} to %{{.+}} step %{{.+}} iter_args(%[[USE:.+]] = %[[REPLAY]]) -> (i1) {
// CAPTURE-NEXT:      %[[LAUNCHED:.+]] = scf.if %[[USE]] -> (i1) {
// CAPTURE-NEXT:        %[[OK:.+]] = enzymexla.gpu_graph_launch %[[GRAPH]], %[[STRM]]
// CAPTURE-NEXT:        scf.yield %[[OK]] : i1
// CAPTURE-NEXT:      } else {
// CAPTURE-NEXT:        scf.yield %[[USE]] : i1
// CAPTURE-NEXT:      }
// CAPTURE:           %[[PLAIN:.+]] = arith.xori %[[LAUNCHED]], %{{.+}} : i1
// CAPTURE-NEXT:      scf.if %[[PLAIN]] {
// CAPTURE-NOT:         enzymexla.gpu_capture
// CAPTURE:             async.execute
// CAPTURE:           scf.yield %[[LAUNCHED]] : i1
// CAPTURE:         scf.if %[[REPLAY]] {
// CAPTURE-NEXT:      enzymexla.gpu_graph_destroy %[[GRAPH]]
// Run the tail band before synchronizing and destroying any dedicated stream.
// CAPTURE:         async.execute
// CAPTURE:         scf.if %[[HAVE]] {
// CAPTURE-NEXT:      enzymexla.gpu_stream_synchronize %[[STRM]]
// CAPTURE-NEXT:      enzymexla.gpu_stream_destroy %[[STRM]]

// slab-order=0 drops the dependence on the previous slab of the same step.
// UNORDERED-LABEL: llvm.func @gather_steps
// UNORDERED:         enzymexla.gpu_graph_capture
// UNORDERED:           enzymexla.gpu_capture_dependencies %{{.+}}, %{{.+}}[%{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}, %{{[^,]+}}] :

// Slabs of 5 cover 16 rows as 5, 5, 5, 1, the last with its own launch shape.
// TAIL-LABEL: llvm.func @gather_steps
// TAIL:         scf.for %[[S:.+]] = %{{.+}} to %c4{{.*}} step
// TAIL:           %[[LAST:.+]] = arith.cmpi eq, %[[S]], %c3
// TAIL:           scf.if %[[LAST]] {
// TAIL:             affine.parallel (%{{.+}}) = (0) to (1)
// TAIL-NEXT:          affine.parallel (%{{.+}}) = (0) to (32)
// TAIL:           } else {
// TAIL:             affine.parallel (%{{.+}}) = (0) to (5)
// TAIL-NEXT:          affine.parallel (%{{.+}}) = (0) to (32)
// TAIL:         {loop_seam.candidate = "G slabs of 5 rows"}
