// RUN: enzymexlamlir-opt %s --split-input-file --pass-pipeline="builtin.module(convert-polygeist-to-llvm{backend=rocm})" | FileCheck %s --check-prefix=IR
// RUN: enzymexlamlir-opt %s --split-input-file --pass-pipeline="builtin.module(convert-polygeist-to-llvm{backend=rocm},strip-gpu-info,rocdl-attach-target{chip=gfx1201 O=3},enzymexla-gpu-module-to-binary{format=isa})" | FileCheck %s --check-prefix=ISA

module attributes {gpu.container_module} {
  gpu.module @mod {
    gpu.func @bounded_1d(%arg0: !llvm.ptr<1>) kernel attributes {known_block_size = array<i32: 1000, 1, 1>} {
      gpu.return
    }
  }
}

// IR-LABEL: gpu.module @mod
// IR: llvm.func @bounded_1d({{.*}}known_block_size = array<i32: 1000, 1, 1>, rocdl.flat_work_group_size = "1000,1000", rocdl.kernel
// ISA-LABEL: gpu.binary @mod
// ISA-SAME: .max_flat_workgroup_size: 1000
// ISA-SAME: .name:           bounded_1d

// -----

module attributes {gpu.container_module} {
  gpu.module @mod {
    gpu.func @bounded_3d(%arg0: !llvm.ptr<1>) kernel attributes {known_block_size = array<i32: 8, 8, 8>} {
      gpu.return
    }
  }
}

// IR-LABEL: gpu.module @mod
// IR: llvm.func @bounded_3d({{.*}}known_block_size = array<i32: 8, 8, 8>, rocdl.flat_work_group_size = "512,512", rocdl.kernel
// ISA-LABEL: gpu.binary @mod
// ISA-SAME: .max_flat_workgroup_size: 512
// ISA-SAME: .name:           bounded_3d

// -----

module attributes {gpu.container_module} {
  gpu.module @mod {
    gpu.func @from_maxntid(%arg0: !llvm.ptr<1>) kernel attributes {nvvm.maxntid = array<i32: 512, 1, 1>} {
      gpu.return
    }
  }
}

// IR-LABEL: gpu.module @mod
// IR: llvm.func @from_maxntid({{.*}}nvvm.maxntid = array<i32: 512, 1, 1>, rocdl.flat_work_group_size = "1,512", rocdl.kernel
// ISA-LABEL: gpu.binary @mod
// ISA-SAME: .max_flat_workgroup_size: 512
// ISA-SAME: .name:           from_maxntid

// -----

module attributes {gpu.container_module} {
  gpu.module @mod {
    gpu.func @unbounded(%arg0: !llvm.ptr<1>) kernel {
      gpu.return
    }
  }
}

// IR-LABEL: gpu.module @mod
// IR: llvm.func @unbounded({{.*}}rocdl.flat_work_group_size = "1,1024", rocdl.kernel
// ISA-LABEL: gpu.binary @mod
// ISA-SAME: .max_flat_workgroup_size: 1024
// ISA-SAME: .name:           unbounded

// -----

module attributes {gpu.container_module} {
  gpu.module @mod {
    gpu.func @explicit_flat(%arg0: !llvm.ptr<1>) kernel attributes {rocdl.flat_work_group_size = "64,128"} {
      gpu.return
    }
  }
}

// IR-LABEL: gpu.module @mod
// IR: llvm.func @explicit_flat({{.*}}rocdl.flat_work_group_size = "64,128", rocdl.kernel
// ISA-LABEL: gpu.binary @mod
// ISA-SAME: .max_flat_workgroup_size: 128
// ISA-SAME: .name:           explicit_flat

// -----

module attributes {gpu.container_module} {
  gpu.module @mod {
    gpu.func @explicit_max_flat(%arg0: !llvm.ptr<1>) kernel attributes {rocdl.max_flat_work_group_size = 512 : index} {
      gpu.return
    }
  }
}

// IR-LABEL: gpu.module @mod
// IR-NOT: rocdl.flat_work_group_size
// IR: llvm.func @explicit_max_flat({{.*}}rocdl.kernel, rocdl.max_flat_work_group_size = 512 : index
// IR-NOT: rocdl.flat_work_group_size
// ISA-LABEL: gpu.binary @mod
// ISA-SAME: .max_flat_workgroup_size: 512
// ISA-SAME: .name:           explicit_max_flat

// -----

module attributes {gpu.container_module} {
  gpu.module @mod {
    gpu.func @explicit_reqd(%arg0: !llvm.ptr<1>) kernel attributes {rocdl.reqd_work_group_size = array<i32: 16, 16, 1>} {
      gpu.return
    }
  }
}

// IR-LABEL: gpu.module @mod
// IR-NOT: rocdl.flat_work_group_size
// IR: llvm.func @explicit_reqd({{.*}}rocdl.kernel, rocdl.reqd_work_group_size = array<i32: 16, 16, 1>
// IR-NOT: rocdl.flat_work_group_size
// ISA-LABEL: gpu.binary @mod
// ISA-SAME: .max_flat_workgroup_size: 256
// ISA-SAME: .name:           explicit_reqd
