// RUN: enzymexlamlir-opt %s --test-loop-seam-analysis="candidates=true" -o /dev/null | FileCheck %s

// Each two-kernel loop violates a different requirement for safe speculation.

#first = affine_set<(d0) : (d0 == 0)>
module {
  llvm.func @idle_store(%tmax: i32, %tol: f32, %a: !llvm.ptr, %b: !llvm.ptr, %res: !llvm.ptr, %mark: !llvm.ptr) -> i32 {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %half = arith.constant 5.000000e-01 : f32
    %true = arith.constant true
    %false = arith.constant false
    %host = memref.alloca() : memref<1xf32>
    %n = arith.index_cast %tmax : i32 to index
    %r:5 = affine.for %t = 0 to %n iter_args(%src = %a, %dst = %b, %steps = %c0_i32, %all = %c0_i32, %go = %true) -> (!llvm.ptr, !llvm.ptr, i32, i32, i1) {
      %s2 = arith.select %go, %dst, %src : !llvm.ptr
      %d2 = arith.select %go, %src, %dst : !llvm.ptr
      %inc = arith.addi %steps, %c1_i32 : i32
      %k = arith.select %go, %inc, %steps : i32
      %every = arith.addi %all, %c1_i32 : i32
      %next = scf.if %go -> (i1) {
        %w0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
          affine.parallel (%i) = (0) to (32) {
            %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
            %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
            %l = affine.load %in[%i] : memref<?xf32>
            %h = affine.load %in[%i + 2] : memref<?xf32>
            %s = arith.addf %l, %h : f32
            %v = arith.mulf %s, %half : f32
            affine.store %v, %out[%i + 1] : memref<?xf32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %w1 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
          affine.parallel (%i) = (0) to (32) {
            affine.if #first(%i) {
              %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
              %x = affine.load %out[1] : memref<?xf32>
              %rv = "enzymexla.pointer2memref"(%res) : (!llvm.ptr) -> memref<?xf32>
              affine.store %x, %rv[0] : memref<?xf32>
            }
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %dv = "enzymexla.pointer2memref"(%res) : (!llvm.ptr) -> memref<?xf32, 1>
        enzymexla.memcpy  %host, %dv, %c4 : memref<1xf32>, memref<?xf32, 1>
        %got = affine.load %host[0] : memref<1xf32>
        %more = arith.cmpf ogt, %got, %tol : f32
        scf.yield %more : i1
      } else {
        affine.store %half, %host[0] : memref<1xf32>
        scf.yield %false : i1
      }
      affine.yield %s2, %d2, %k, %every, %next : !llvm.ptr, !llvm.ptr, i32, i32, i1
    }
    llvm.return %r#2 : i32
  }

  llvm.func @marks(%tmax: i32, %tol: f32, %a: !llvm.ptr, %b: !llvm.ptr, %res: !llvm.ptr, %mark: !llvm.ptr) -> i32 {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %half = arith.constant 5.000000e-01 : f32
    %true = arith.constant true
    %false = arith.constant false
    %host = memref.alloca() : memref<1xf32>
    %n = arith.index_cast %tmax : i32 to index
    %r:5 = affine.for %t = 0 to %n iter_args(%src = %a, %dst = %b, %steps = %c0_i32, %all = %c0_i32, %go = %true) -> (!llvm.ptr, !llvm.ptr, i32, i32, i1) {
      %s2 = arith.select %go, %dst, %src : !llvm.ptr
      %d2 = arith.select %go, %src, %dst : !llvm.ptr
      %inc = arith.addi %steps, %c1_i32 : i32
      %k = arith.select %go, %inc, %steps : i32
      %every = arith.addi %all, %c1_i32 : i32
      %next = scf.if %go -> (i1) {
        %w0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
          affine.parallel (%i) = (0) to (32) {
            %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
            %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
            %l = affine.load %in[%i] : memref<?xf32>
            %h = affine.load %in[%i + 2] : memref<?xf32>
            %s = arith.addf %l, %h : f32
            %v = arith.mulf %s, %half : f32
            affine.store %v, %out[%i + 1] : memref<?xf32>
            %hot = arith.cmpf ogt, %v, %tol : f32
            scf.if %hot {
              %mv = "enzymexla.pointer2memref"(%mark) : (!llvm.ptr) -> memref<?xi8>
              %one = arith.constant 1 : i8
              affine.store %one, %mv[%i] : memref<?xi8>
            }
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %w1 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
          affine.parallel (%i) = (0) to (32) {
            affine.if #first(%i) {
              %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
              %x = affine.load %out[1] : memref<?xf32>
              %rv = "enzymexla.pointer2memref"(%res) : (!llvm.ptr) -> memref<?xf32>
              affine.store %x, %rv[0] : memref<?xf32>
            }
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %dv = "enzymexla.pointer2memref"(%res) : (!llvm.ptr) -> memref<?xf32, 1>
        enzymexla.memcpy  %host, %dv, %c4 : memref<1xf32>, memref<?xf32, 1>
        %got = affine.load %host[0] : memref<1xf32>
        %more = arith.cmpf ogt, %got, %tol : f32
        scf.yield %more : i1
      } else {
        scf.yield %false : i1
      }
      affine.yield %s2, %d2, %k, %every, %next : !llvm.ptr, !llvm.ptr, i32, i32, i1
    }
    llvm.return %r#2 : i32
  }

  llvm.func @in_place(%tmax: i32, %tol: f32, %a: !llvm.ptr, %b: !llvm.ptr, %res: !llvm.ptr, %mark: !llvm.ptr) -> i32 {
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %c32 = arith.constant 32 : index
    %c0_i32 = arith.constant 0 : i32
    %c1_i32 = arith.constant 1 : i32
    %half = arith.constant 5.000000e-01 : f32
    %true = arith.constant true
    %false = arith.constant false
    %host = memref.alloca() : memref<1xf32>
    %n = arith.index_cast %tmax : i32 to index
    %r:5 = affine.for %t = 0 to %n iter_args(%src = %a, %dst = %b, %steps = %c0_i32, %all = %c0_i32, %go = %true) -> (!llvm.ptr, !llvm.ptr, i32, i32, i1) {
      %s2 = arith.select %go, %dst, %src : !llvm.ptr
      %d2 = arith.select %go, %src, %dst : !llvm.ptr
      %inc = arith.addi %steps, %c1_i32 : i32
      %k = arith.select %go, %inc, %steps : i32
      %every = arith.addi %all, %c1_i32 : i32
      %next = scf.if %go -> (i1) {
        %w0 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
          affine.parallel (%i) = (0) to (32) {
            %in = "enzymexla.pointer2memref"(%src) : (!llvm.ptr) -> memref<?xf32>
            %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
            %l = affine.load %in[%i] : memref<?xf32>
            %h = affine.load %in[%i + 2] : memref<?xf32>
            %s = arith.addf %l, %h : f32
            %v = arith.mulf %s, %half : f32
            affine.store %v, %out[%i + 1] : memref<?xf32>
            affine.store %v, %in[%i + 64] : memref<?xf32>
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %w1 = "enzymexla.gpu_wrapper"(%c1, %c1, %c1, %c32, %c1, %c1) ({
          affine.parallel (%i) = (0) to (32) {
            affine.if #first(%i) {
              %out = "enzymexla.pointer2memref"(%dst) : (!llvm.ptr) -> memref<?xf32>
              %x = affine.load %out[1] : memref<?xf32>
              %rv = "enzymexla.pointer2memref"(%res) : (!llvm.ptr) -> memref<?xf32>
              affine.store %x, %rv[0] : memref<?xf32>
            }
          }
          "enzymexla.polygeist_yield"() : () -> ()
        }) {target_cpu = "sm_120"} : (index, index, index, index, index, index) -> index
        %dv = "enzymexla.pointer2memref"(%res) : (!llvm.ptr) -> memref<?xf32, 1>
        enzymexla.memcpy  %host, %dv, %c4 : memref<1xf32>, memref<?xf32, 1>
        %got = affine.load %host[0] : memref<1xf32>
        %more = arith.cmpf ogt, %got, %tol : f32
        scf.yield %more : i1
      } else {
        scf.yield %false : i1
      }
      affine.yield %s2, %d2, %k, %every, %next : !llvm.ptr, !llvm.ptr, i32, i32, i1
    }
    llvm.return %r#2 : i32
  }
}

// Flag-down iterations may only compute, since a rewrite runs host code late.
// CHECK:      loop-seam: @idle_store loop 0 (affine.for)
// CHECK-NEXT:   rejected: host work in an iteration that runs with the flag down: affine.store

// CHECK:      loop-seam: @marks loop 0 (affine.for)
// CHECK:        writes the same bytes every iteration: no
// CHECK:        no legal speculative: G whole domain in speculative bands of 4: an iteration may write bytes chosen by data; a replay would not overwrite what an extra iteration wrote there

// CHECK:      loop-seam: @in_place loop 0 (affine.for)
// CHECK:        writes the same bytes every iteration: yes
// CHECK:        no legal speculative: G whole domain in speculative bands of 4: an iteration writes the buffer holding its version; an extra iteration would write the buffer the checkpoint does not restore at bytes the replay does not write again
