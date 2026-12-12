// RUN: enzymexlamlir-opt %s --loop-seam="construction=R k=2 tile=4,2,2 threads=32" | FileCheck %s --check-prefix=R2
// RUN: enzymexlamlir-opt %s --loop-seam="construction=R k=3 tile=8,4,3 threads=96" | FileCheck %s --check-prefix=R3
// RUN: enzymexlamlir-opt %s --loop-seam="construction=L2 slab-rows=4 band=2 backpressure=2 protocol=graph" | FileCheck %s --check-prefix=L2

// The original loop results are rebuilt from one check after the new launches.

#scope_dom = #llvm.alias_scope_domain<id = distinct[0]<>, description = "k">
#scope_a = #llvm.alias_scope<id = distinct[1]<>, domain = #scope_dom, description = "k: a">
#scope_b = #llvm.alias_scope<id = distinct[2]<>, domain = #scope_dom, description = "k: b">
module {
  llvm.mlir.global internal constant @msg("launch failed: %s\0A\00") {addr_space = 0 : i32}
  llvm.func @cudaGetLastError() -> i32
  llvm.func @cudaGetErrorString(i32) -> !llvm.ptr
  llvm.func @printf(!llvm.ptr, ...) -> i32
  llvm.func @exit(i32)
  llvm.func @scatter_steps(%arg0: i32, %arg1: !llvm.ptr, %arg2: !llvm.ptr) {
    %c-1_i32 = arith.constant -1 : i32
    %false = arith.constant false
    %c2 = arith.constant 2 : index
    %c3_i32 = arith.constant 3 : i32
    %c2_i32 = arith.constant 2 : i32
    %poison = ub.poison : i32
    %c1_i32 = arith.constant 1 : i32
    %c0_i32 = arith.constant 0 : i32
    %chalf = arith.constant 5.000000e-01 : f32
    %cfifth = arith.constant 2.000000e-01 : f32
    %c1 = arith.constant 1 : index
    %c3 = arith.constant 3 : index
    %c4 = arith.constant 4 : index
    %c8 = arith.constant 8 : index
    %3 = arith.addi %arg0, %c1_i32 : i32
    %4 = arith.cmpi ult, %3, %c3_i32 : i32
    %5 = scf.if %4 -> (i32) {
      scf.yield %c0_i32 : i32
    } else {
      %6 = arith.divsi %arg0, %c2_i32 : i32
      %7 = arith.maxui %6, %c1_i32 : i32
      %8:4 = scf.while (%arg3 = %c0_i32) : (i32) -> (i32, i32, i32, i32) {
        %12 = "enzymexla.gpu_wrapper"(%c4, %c3, %c1, %c8, %c1, %c1) ({
          affine.parallel (%r, %x) = (0, 0) to (12, 8) {
            llvm.intr.experimental.noalias.scope.decl #scope_a
            %v = "enzymexla.pointer2memref"(%arg1) : (!llvm.ptr) -> memref<?xf32>
            %f0 = affine.load %v[%x + %r * 10 + 40] : memref<?xf32>
            %f1 = affine.load %v[%x + %r * 10 + 240] : memref<?xf32>
            %f2 = affine.load %v[%x + %r * 10 + 440] : memref<?xf32>
            %f3 = affine.load %v[%x + %r * 10 + 640] : memref<?xf32>
            %f4 = affine.load %v[%x + %r * 10 + 840] : memref<?xf32>
            %fv = "enzymexla.pointer2memref"(%arg1) : (!llvm.ptr) -> memref<?xi8>
            %flag = affine.load %fv[%x * 4 + %r * 40 + 4160] : memref<?xi8>
            %fe = arith.extui %flag : i8 to i32
            %fb = arith.andi %fe, %c1_i32 : i32
            %fluid = arith.cmpi eq, %fb, %c0_i32 : i32
            %n:5 = scf.if %fluid -> (f32, f32, f32, f32, f32) {
              %s1 = arith.addf %f0, %f1 : f32
              %s2 = arith.addf %s1, %f2 : f32
              %s3 = arith.addf %s2, %f3 : f32
              %s4 = arith.addf %s3, %f4 : f32
              %avg = arith.mulf %s4, %cfifth : f32
              %d0 = arith.subf %avg, %f0 : f32
              %o0 = arith.mulf %d0, %chalf : f32
              %g0 = arith.addf %f0, %o0 : f32
              %d1 = arith.subf %avg, %f1 : f32
              %o1 = arith.mulf %d1, %chalf : f32
              %g1 = arith.addf %f1, %o1 : f32
              %d2 = arith.subf %avg, %f2 : f32
              %o2 = arith.mulf %d2, %chalf : f32
              %g2 = arith.addf %f2, %o2 : f32
              %d3 = arith.subf %avg, %f3 : f32
              %o3 = arith.mulf %d3, %chalf : f32
              %g3 = arith.addf %f3, %o3 : f32
              %d4 = arith.subf %avg, %f4 : f32
              %o4 = arith.mulf %d4, %chalf : f32
              %g4 = arith.addf %f4, %o4 : f32
              scf.yield %g0, %g1, %g2, %g3, %g4 : f32, f32, f32, f32, f32
            } else {
              scf.yield %f0, %f2, %f1, %f3, %f4 : f32, f32, f32, f32, f32
            }
            %w = "enzymexla.pointer2memref"(%arg2) : (!llvm.ptr) -> memref<?xf32>
            affine.store %n#0, %w[%x + %r * 10 + 40] : memref<?xf32>
            affine.store %n#1, %w[%x + %r * 10 + 241] : memref<?xf32>
            affine.store %n#2, %w[%x + %r * 10 + 439] : memref<?xf32>
            affine.store %n#3, %w[%x + %r * 10 + 650] : memref<?xf32>
            affine.store %n#4, %w[%x + %r * 10 + 880] : memref<?xf32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %13 = llvm.call @cudaGetLastError() : () -> i32
        %14 = arith.cmpi eq, %13, %c0_i32 : i32
        %15 = arith.addi %arg3, %c1_i32 overflow<nuw> : i32
        %16:3 = scf.if %14 -> (i32, i32, i1) {
          %17 = "enzymexla.gpu_wrapper"(%c4, %c3, %c1, %c8, %c1, %c1) ({
          affine.parallel (%r, %x) = (0, 0) to (12, 8) {
            llvm.intr.experimental.noalias.scope.decl #scope_b
            %v = "enzymexla.pointer2memref"(%arg2) : (!llvm.ptr) -> memref<?xf32>
            %f0 = affine.load %v[%x + %r * 10 + 40] : memref<?xf32>
            %f1 = affine.load %v[%x + %r * 10 + 240] : memref<?xf32>
            %f2 = affine.load %v[%x + %r * 10 + 440] : memref<?xf32>
            %f3 = affine.load %v[%x + %r * 10 + 640] : memref<?xf32>
            %f4 = affine.load %v[%x + %r * 10 + 840] : memref<?xf32>
            %fv = "enzymexla.pointer2memref"(%arg2) : (!llvm.ptr) -> memref<?xi8>
            %flag = affine.load %fv[%x * 4 + %r * 40 + 4160] : memref<?xi8>
            %fe = arith.extui %flag : i8 to i32
            %fb = arith.andi %fe, %c1_i32 : i32
            %fluid = arith.cmpi eq, %fb, %c0_i32 : i32
            %n:5 = scf.if %fluid -> (f32, f32, f32, f32, f32) {
              %s1 = arith.addf %f0, %f1 : f32
              %s2 = arith.addf %s1, %f2 : f32
              %s3 = arith.addf %s2, %f3 : f32
              %s4 = arith.addf %s3, %f4 : f32
              %avg = arith.mulf %s4, %cfifth : f32
              %d0 = arith.subf %avg, %f0 : f32
              %o0 = arith.mulf %d0, %chalf : f32
              %g0 = arith.addf %f0, %o0 : f32
              %d1 = arith.subf %avg, %f1 : f32
              %o1 = arith.mulf %d1, %chalf : f32
              %g1 = arith.addf %f1, %o1 : f32
              %d2 = arith.subf %avg, %f2 : f32
              %o2 = arith.mulf %d2, %chalf : f32
              %g2 = arith.addf %f2, %o2 : f32
              %d3 = arith.subf %avg, %f3 : f32
              %o3 = arith.mulf %d3, %chalf : f32
              %g3 = arith.addf %f3, %o3 : f32
              %d4 = arith.subf %avg, %f4 : f32
              %o4 = arith.mulf %d4, %chalf : f32
              %g4 = arith.addf %f4, %o4 : f32
              scf.yield %g0, %g1, %g2, %g3, %g4 : f32, f32, f32, f32, f32
            } else {
              scf.yield %f0, %f2, %f1, %f3, %f4 : f32, f32, f32, f32, f32
            }
            %w = "enzymexla.pointer2memref"(%arg1) : (!llvm.ptr) -> memref<?xf32>
            affine.store %n#0, %w[%x + %r * 10 + 40] : memref<?xf32>
            affine.store %n#1, %w[%x + %r * 10 + 241] : memref<?xf32>
            affine.store %n#2, %w[%x + %r * 10 + 439] : memref<?xf32>
            affine.store %n#3, %w[%x + %r * 10 + 650] : memref<?xf32>
            affine.store %n#4, %w[%x + %r * 10 + 880] : memref<?xf32>
          }
            "enzymexla.polygeist_yield"() : () -> ()
          }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
          %18 = llvm.call @cudaGetLastError() : () -> i32
          %19 = arith.cmpi eq, %18, %c0_i32 : i32
          %20 = arith.cmpi eq, %15, %7 : i32
          %21 = arith.extui %20 : i1 to i32
          %22 = arith.select %19, %21, %c2_i32 : i32
          %23 = arith.cmpi ne, %15, %7 : i32
          %24 = arith.andi %19, %23 : i1
          scf.yield %22, %18, %24 : i32, i32, i1
        } else {
          scf.yield %c3_i32, %poison, %false : i32, i32, i1
        }
        scf.condition(%16#2) %15, %16#1, %13, %16#0 : i32, i32, i32, i32
      } do {
      ^bb0(%arg3: i32, %arg4: i32, %arg5: i32, %arg6: i32):
        scf.yield %arg3 : i32
      }
      %9 = arith.index_castui %8#3 : i32 to index
      %10 = arith.cmpi ne, %9, %c1 : index
      %11 = arith.extui %10 : i1 to i32
      scf.if %10 {
        %12 = arith.cmpi eq, %9, %c2 : index
        %err = arith.select %12, %8#1, %8#2 : i32
        %msg = llvm.mlir.addressof @msg : !llvm.ptr
        %str = llvm.call @cudaGetErrorString(%err) : (i32) -> !llvm.ptr
        %p = llvm.call @printf(%msg, %str) vararg(!llvm.func<i32 (ptr, ...)>) : (!llvm.ptr, !llvm.ptr) -> i32
        llvm.call @exit(%c-1_i32) : (i32) -> ()
      }
      scf.yield %11 : i32
    }
    llvm.return
  }
}

// Each R block advances a tile k steps, with a barrier between levels.
// R2-LABEL: llvm.func @scatter_steps
// R2:         scf.if %{{.+}} -> (i32, i32, i32, i32) {
// R2:           scf.for
// R2:             "enzymexla.gpu_wrapper"(%c2{{.*}}, %c2{{.*}}, %c2{{.*}}, %c32
// R2:               affine.parallel (%{{.+}}, %{{.+}}, %{{.+}}) = (0, 0, 0) to (2, 2, 2) {
// R2-COUNT-5:         memref.alloca() {{.*}}: memref<16xf32>
// R2:                 affine.parallel (%[[TID:.+]]) = (0) to (32) {
// R2:                   scf.for %{{.+}} = %[[TID]] to %c96
// R2:                   "enzymexla.barrier"(%[[TID]],
// R2:                   scf.for %{{.+}} = %[[TID]] to %c16
// R2-NOT:               "enzymexla.barrier"
// R2:             }) {passthrough = {{.*}}"nvvm.maxntid", "32"{{.*}}target_cpu = "sm_120"}
// At least one source iteration follows the final band.
// R2:           scf.for
// R2:             "enzymexla.gpu_wrapper"(%c4
// R2:           %[[ERR:.+]] = llvm.call @cudaGetLastError()
// R2:           scf.yield
// R2:         } else {
// R2:           scf.while
// R2:         } {loop_seam.candidate = "R k=2 tile 4x2x2 threads 32"}

// At k = 3, two sets of shared arrays alternate, with two barriers.
// R3-LABEL: llvm.func @scatter_steps
// R3:             "enzymexla.gpu_wrapper"(%c1{{.*}}, %c1{{.*}}, %c1{{.*}}, %c96
// R3-COUNT-10:        memref.alloca()
// R3:                 affine.parallel
// R3-COUNT-2:           "enzymexla.barrier"
// R3:         {loop_seam.candidate = "R k=3 tile 8x4x3 threads 96"}

// L2-LABEL: llvm.func @scatter_steps
// L2:         enzymexla.gpu_graph_capture
// L2:         enzymexla.gpu_stream_synchronize
// L2:         enzymexla.gpu_stream_destroy
// L2:         llvm.call @cudaGetLastError()
// L2:         scf.yield
