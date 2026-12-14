// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-polygeist-to-llvm{backend=cuda})" | FileCheck %s

// Each GPU module lowers `index` with the bitwidth of its own data layout, so
// the kernel below uses i32 while the host keeps i64. An index argument passed
// to the kernel is truncated to the width the kernel reads.
module attributes {gpu.container_module} {
  func.func @host(%n: index, %ptr: !llvm.ptr) {
    %c1 = arith.constant 1 : index
    %mem = "enzymexla.pointer2memref"(%ptr) : (!llvm.ptr) -> memref<?xf32>
    gpu.launch_func @narrow::@kernel blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) args(%mem : memref<?xf32>, %n : index)
    gpu.launch_func @wide::@kernel blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) args(%mem : memref<?xf32>, %n : index)
    return
  }

  gpu.module @narrow [#nvvm.target<chip = "sm_80">] attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>} {
    gpu.func @kernel(%arg0: memref<?xf32>, %n: index) kernel {
      %tid = gpu.thread_id x
      %bid = gpu.block_id x
      %bdim = gpu.block_dim x
      %off = arith.muli %bid, %bdim : index
      %i = arith.addi %off, %tid : index
      %in = arith.cmpi slt, %i, %n : index
      scf.if %in {
        %v = memref.load %arg0[%i] : memref<?xf32>
        memref.store %v, %arg0[%i] : memref<?xf32>
      }
      gpu.return
    }
  }

  gpu.module @wide [#nvvm.target<chip = "sm_80">] {
    gpu.func @kernel(%arg0: memref<?xf32>, %n: index) kernel {
      %tid = gpu.thread_id x
      %in = arith.cmpi slt, %tid, %n : index
      scf.if %in {
        %v = memref.load %arg0[%tid] : memref<?xf32>
        memref.store %v, %arg0[%tid] : memref<?xf32>
      }
      gpu.return
    }
  }
}

// CHECK-LABEL: llvm.func @host(
// CHECK-SAME:      %[[N:.*]]: i64,
// CHECK:         %[[N32:.*]] = llvm.trunc %[[N]] : i64 to i32
// CHECK:         llvm.store %[[N32]], %{{.*}} : i32, !llvm.ptr
// CHECK:         llvm.call @cudaLaunchKernel
// CHECK-NOT:     llvm.trunc %[[N]]
// CHECK:         llvm.store %[[N]], %{{.*}} : i64, !llvm.ptr
// CHECK:         llvm.call @cudaLaunchKernel

// CHECK-LABEL: gpu.module @narrow
// CHECK:         llvm.func @kernel(%{{.*}}: !llvm.ptr, %[[KN:.*]]: i32)
// CHECK:           %[[TID:.*]] = nvvm.read.ptx.sreg.tid.x : i32
// CHECK-NOT:       llvm.sext
// CHECK:           %[[BID:.*]] = nvvm.read.ptx.sreg.ctaid.x : i32
// CHECK:           %[[BDIM:.*]] = nvvm.read.ptx.sreg.ntid.x : i32
// CHECK:           %[[OFF:.*]] = llvm.mul %[[BID]], %[[BDIM]] : i32
// CHECK:           %[[I:.*]] = llvm.add %[[OFF]], %[[TID]] : i32
// CHECK:           llvm.icmp "slt" %[[I]], %[[KN]] : i32
// CHECK:           llvm.getelementptr %{{.*}}[%[[I]]] : (!llvm.ptr, i32) -> !llvm.ptr, f32

// CHECK-LABEL: gpu.module @wide
// CHECK:         llvm.func @kernel(%{{.*}}: !llvm.ptr, %[[WN:.*]]: i64)
// CHECK:           %[[WTID:.*]] = nvvm.read.ptx.sreg.tid.x : i32
// CHECK:           %[[WTID64:.*]] = llvm.sext %[[WTID]] : i32 to i64
// CHECK:           llvm.icmp "slt" %[[WTID64]], %[[WN]] : i64
