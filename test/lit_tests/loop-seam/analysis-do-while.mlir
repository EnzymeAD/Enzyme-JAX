// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis -o /dev/null | FileCheck %s

// Each iteration runs two checked launches; the host reports errors at the end.
// Each cell scatters four of its five fields; the outer IV flattens 3 planes.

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

// CHECK:      loop-seam: @scatter_steps loop 0 (scf.while)
// CHECK-NEXT:   form: do-while, logical iterations per host iteration: 2
// CHECK-NEXT:   trip count: result of arith.maxui
// CHECK-NEXT:   error checks: 2 (cudaGetLastError), deferred to the end
// CHECK-NEXT:   state: buffer 0 = argument 1, buffer 1 = argument 2
// CHECK-NEXT:   kernel 0: domain [12, 8], launch (4, 3, 1) x (8, 1, 1), plane rows 4, pointwise
// CHECK-NEXT:     read state[t] f32 bytes = 40*i0 + 4*i1 + 160
// CHECK-NEXT:     read state[t] f32 bytes = 40*i0 + 4*i1 + 960
// CHECK-NEXT:     read state[t] f32 bytes = 40*i0 + 4*i1 + 1760
// CHECK-NEXT:     read state[t] f32 bytes = 40*i0 + 4*i1 + 2560
// CHECK-NEXT:     read state[t] f32 bytes = 40*i0 + 4*i1 + 3360
// CHECK-NEXT:     read state[t] i8 bytes = 40*i0 + 4*i1 + 4160
// CHECK-NEXT:     write state[t+1] f32 bytes = 40*i0 + 4*i1 + 160
// CHECK-NEXT:     write state[t+1] f32 bytes = 40*i0 + 4*i1 + 964
// CHECK-NEXT:     write state[t+1] f32 bytes = 40*i0 + 4*i1 + 1756
// CHECK-NEXT:     write state[t+1] f32 bytes = 40*i0 + 4*i1 + 2600
// CHECK-NEXT:     write state[t+1] f32 bytes = 40*i0 + 4*i1 + 3520
// CHECK-NEXT:   flow kernel 0 -> kernel 0, distance 1, outer offsets [-4, 0], 5 translations
// CHECK-NEXT:   anti kernel 0 -> kernel 0, distance 1, outer offsets [0, 4], 5 translations
// CHECK-NEXT:   output kernel 0 -> kernel 0, distance 2, outer offsets [0, 0], 1 translations
// CHECK-NEXT:   state reads: 5 from a write one iteration back, 1 of slots no iteration writes, 0 not forwardable
// CHECK-NEXT:   radius: [4, 1], in cells [1, 1, 1]
// CHECK-NEXT:   state writes injective and unconditional: yes
// CHECK-NEXT:   replayable from a checkpoint of the buffer holding version t: yes
// CHECK-NEXT:   writes the same bytes every iteration: yes
// CHECK-NEXT:   bytes of base 0: [160, 4629)
// CHECK-NEXT:   bytes of base 1: [160, 4629)
// CHECK-NEXT:   bases disjoint: checked at run time
// CHECK-NEXT:   observation: version T after the loop
// CHECK-NEXT:   observation: version T - 1 after the loop
