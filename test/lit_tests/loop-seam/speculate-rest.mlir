// RUN: enzymexlamlir-opt %s --loop-seam="construction=G horizon=4 protocol=stream" | FileCheck %s

// After its flag clears, the loop still counts iterations to the trip count.

#first = affine_set<(d0) : (d0 == 0)>
module {
  llvm.func @counter(%tmax: i32, %tol: f32, %a: !llvm.ptr, %b: !llvm.ptr, %res: !llvm.ptr, %mark: !llvm.ptr) -> i32 {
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
        scf.yield %false : i1
      }
      affine.yield %s2, %d2, %k, %every, %next : !llvm.ptr, !llvm.ptr, i32, i32, i1
    }
    llvm.return %r#3 : i32
  }
}

// CHECK-LABEL: llvm.func @counter
// CHECK:         scf.if
// The band loop carries its start iteration, graph handles and availability,
// the entry-version buffer, and original iterator arguments.
// CHECK:           %[[BANDS:.+]]:10 = scf.while
// CHECK:           enzymexla.memcpy %{{.+}}, %{{.+}}, %{{.+}} : memref<1xf32>, memref<?xf32, 1>
// The host-only tail resumes from the band results and runs to the trip count.
// CHECK:           %[[REST:.+]]:5 = scf.for %[[T:.+]] = %[[BANDS]]#0 to %{{.+}} step %{{.+}} iter_args(%{{.+}} = %[[BANDS]]#5, %{{.+}} = %[[BANDS]]#6, %{{.+}} = %[[BANDS]]#7, %[[ALL:.+]] = %[[BANDS]]#8, %{{.+}} = %[[BANDS]]#9)
// CHECK-NOT:         "enzymexla.gpu_wrapper"
// CHECK-NOT:         enzymexla.memcpy
// CHECK:             %[[EVERY:.+]] = arith.addi %[[ALL]], %{{.+}} : i32
// CHECK:             affine.load
// CHECK:             scf.yield %{{.+}}, %{{.+}}, %{{.+}}, %[[EVERY]], %{{.+}} :
// CHECK:           scf.yield %[[REST]]#0, %[[REST]]#1, %[[REST]]#2, %[[REST]]#3, %[[REST]]#4 :
// CHECK:         {loop_seam.candidate = "G whole domain in speculative bands of 4"}
// CHECK:         llvm.return %{{.+}}#3 : i32
