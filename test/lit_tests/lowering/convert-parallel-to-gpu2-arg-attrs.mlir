// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-parallel-to-gpu2)" | FileCheck %s

module attributes {dlti.dl_spec = #dlti.dl_spec<"dlti.endianness" = "little">, gpu.container_module} {
  // The kernel gets back the attributes of the host arguments it is passed.
  // CHECK-LABEL: gpu.func @copy
  // CHECK-SAME: (%{{.*}}: !llvm.ptr<1> {llvm.align = 16 : i64, llvm.noalias, llvm.readonly}, %{{.*}}: !llvm.ptr<1> {llvm.noalias, llvm.writeonly}, %{{.*}}: i64)
  llvm.func @copy_host(%src: !llvm.ptr<1> {llvm.noalias, llvm.readonly, llvm.align = 16 : i64, llvm.byval = i64}, %dst: !llvm.ptr<1> {llvm.noalias, llvm.writeonly}, %n: i64) {
    %c1 = arith.constant 1 : index
    %0 = "enzymexla.gpu_error"() ({
      gpu.launch_func @copy_kernel::@copy blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) args(%src : !llvm.ptr<1>, %dst : !llvm.ptr<1>, %n : i64)
      "enzymexla.polygeist_yield"() : () -> ()
    }) : () -> index
    llvm.return
  }
  gpu.module @copy_kernel {
    gpu.func @copy(%a: !llvm.ptr<1>, %b: !llvm.ptr<1>, %n: i64) kernel {
      gpu.return
    }
  }

  // noalias does not hold when the kernel also gets a pointer based on the
  // argument.
  // CHECK-LABEL: gpu.func @offset
  // CHECK-SAME: (%{{.*}}: !llvm.ptr<1> {llvm.nonnull}, %{{.*}}: !llvm.ptr<1>)
  llvm.func @offset_host(%p: !llvm.ptr<1> {llvm.noalias, llvm.nonnull}) {
    %c1 = arith.constant 1 : index
    %q = llvm.getelementptr %p[1] : (!llvm.ptr<1>) -> !llvm.ptr<1>, f32
    %0 = "enzymexla.gpu_error"() ({
      gpu.launch_func @offset_kernel::@offset blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) args(%p : !llvm.ptr<1>, %q : !llvm.ptr<1>)
      "enzymexla.polygeist_yield"() : () -> ()
    }) : () -> index
    llvm.return
  }
  gpu.module @offset_kernel {
    gpu.func @offset(%a: !llvm.ptr<1>, %b: !llvm.ptr<1>) kernel {
      gpu.return
    }
  }

  // Nor when the kernel gets the same buffer twice; readonly still holds.
  // CHECK-LABEL: gpu.func @twice
  // CHECK-SAME: (%{{.*}}: !llvm.ptr<1> {llvm.readonly}, %{{.*}}: !llvm.ptr<1> {llvm.readonly}, %{{.*}}: !llvm.ptr<1> {llvm.noalias, llvm.readonly})
  llvm.func @twice_host(%p: !llvm.ptr<1> {llvm.noalias, llvm.readonly}, %q: !llvm.ptr<1> {llvm.noalias, llvm.readonly}) {
    %c1 = arith.constant 1 : index
    %0 = "enzymexla.gpu_error"() ({
      gpu.launch_func @twice_kernel::@twice blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) args(%p : !llvm.ptr<1>, %p : !llvm.ptr<1>, %q : !llvm.ptr<1>)
      "enzymexla.polygeist_yield"() : () -> ()
    }) : () -> index
    llvm.return
  }
  gpu.module @twice_kernel {
    gpu.func @twice(%a: !llvm.ptr<1>, %b: !llvm.ptr<1>, %c: !llvm.ptr<1>) kernel {
      gpu.return
    }
  }

  // Only the attributes every launch agrees on are kept.
  // CHECK-LABEL: gpu.func @shared
  // CHECK-SAME: (%{{.*}}: !llvm.ptr<1> {llvm.readonly})
  llvm.func @shared_host1(%p: !llvm.ptr<1> {llvm.noalias, llvm.readonly}) {
    %c1 = arith.constant 1 : index
    %0 = "enzymexla.gpu_error"() ({
      gpu.launch_func @shared_kernel::@shared blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) args(%p : !llvm.ptr<1>)
      "enzymexla.polygeist_yield"() : () -> ()
    }) : () -> index
    llvm.return
  }
  llvm.func @shared_host2(%p: !llvm.ptr<1> {llvm.readonly}) {
    %c1 = arith.constant 1 : index
    %0 = "enzymexla.gpu_error"() ({
      gpu.launch_func @shared_kernel::@shared blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) args(%p : !llvm.ptr<1>)
      "enzymexla.polygeist_yield"() : () -> ()
    }) : () -> index
    llvm.return
  }
  gpu.module @shared_kernel {
    gpu.func @shared(%a: !llvm.ptr<1>) kernel {
      gpu.return
    }
  }
}
