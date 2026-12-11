// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(gpu.module(demote-gpu-index-bitwidth{emit-remarks=true}))" --verify-diagnostics | FileCheck %s

module attributes {gpu.container_module} {
  // The global thread index is below 128 * 256.
  // CHECK-LABEL: gpu.module @known_sizes attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>}
  gpu.module @known_sizes attributes {dlti.dl_spec = #dlti.dl_spec<index = 64 : i64>} {
    gpu.func @kernel(%mem: memref<?xf32>) kernel attributes {known_block_size = array<i32: 256, 1, 1>, known_grid_size = array<i32: 128, 1, 1>} {
      %n = arith.constant 1000 : index
      %tid = gpu.thread_id x
      %bid = gpu.block_id x
      %bdim = gpu.block_dim x
      %off = arith.muli %bid, %bdim : index
      %i = arith.addi %off, %tid : index
      %in = arith.cmpi slt, %i, %n : index
      scf.if %in {
        %v = memref.load %mem[%i] : memref<?xf32>
        memref.store %v, %mem[%i] : memref<?xf32>
      }
      gpu.return
    }
  }

  // The index the kernel passes to its private helper is bounded by the kernel,
  // and other data layout entries are kept.
  // CHECK-LABEL: gpu.module @helper attributes {dlti.dl_spec = #dlti.dl_spec<"dlti.endianness" = "little", index = 32 : i64>}
  gpu.module @helper attributes {dlti.dl_spec = #dlti.dl_spec<"dlti.endianness" = "little", index = 64 : i64>} {
    func.func private @helper(%i: index, %mem: memref<?xf32>) {
      %c1 = arith.constant 1 : index
      %j = arith.addi %i, %c1 : index
      %v = memref.load %mem[%j] : memref<?xf32>
      memref.store %v, %mem[%i] : memref<?xf32>
      return
    }
    gpu.func @kernel(%mem: memref<?xf32>) kernel attributes {known_block_size = array<i32: 32, 1, 1>, known_grid_size = array<i32: 4, 1, 1>} {
      %i = gpu.global_id x
      func.call @helper(%i, %mem) : (index, memref<?xf32>) -> ()
      gpu.return
    }
  }

  // A module without a data layout is demoted too.
  // CHECK-LABEL: gpu.module @no_layout attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>}
  gpu.module @no_layout {
    gpu.func @kernel(%mem: memref<?xf32>) kernel attributes {known_block_size = array<i32: 32, 1, 1>} {
      %tid = gpu.thread_id x
      %v = memref.load %mem[%tid] : memref<?xf32>
      memref.store %v, %mem[%tid] : memref<?xf32>
      gpu.return
    }
  }

  // Without a known grid size, the block index can reach 2^32 - 2.
  // CHECK-LABEL: gpu.module @unknown_grid {
  gpu.module @unknown_grid {
    gpu.func @kernel(%mem: memref<?xf32>) kernel attributes {known_block_size = array<i32: 32, 1, 1>} {
      // expected-remark @below {{GPU module 'unknown_grid' keeps its index bitwidth: index value in [0, 4294967294] may not fit in i32}}
      %bid = gpu.block_id x
      %v = memref.load %mem[%bid] : memref<?xf32>
      memref.store %v, %mem[%bid] : memref<?xf32>
      gpu.return
    }
  }

  // CHECK-LABEL: gpu.module @atomic attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>}
  gpu.module @atomic {
    gpu.func @kernel(%mem: memref<?xf32>, %v: f32) kernel attributes {known_block_size = array<i32: 32, 1, 1>, known_grid_size = array<i32: 1, 1, 1>} {
      %tid = gpu.thread_id x
      %r = enzyme.atomic_rmw addf %v, %mem[%tid] monotonic : (f32, memref<?xf32>) -> f32
      gpu.return
    }
  }

  // The accesses through a subview are offset by the offset of the subview.
  // CHECK-LABEL: gpu.module @subview attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>}
  gpu.module @subview {
    gpu.func @kernel(%mem: memref<32x128x9xf32>) kernel attributes {known_block_size = array<i32: 128, 1, 1>, known_grid_size = array<i32: 32, 1, 1>} {
      %c0 = arith.constant 0 : index
      %c8 = arith.constant 8 : index
      %bid = gpu.block_id x
      %tid = gpu.thread_id x
      %sub = memref.subview %mem[%bid, %tid, 0] [1, 1, 9] [1, 1, 1] : memref<32x128x9xf32> to memref<1x1x9xf32, strided<[1152, 9, 1], offset: ?>>
      %v = memref.load %sub[%c0, %c0, %c8] : memref<1x1x9xf32, strided<[1152, 9, 1], offset: ?>>
      memref.store %v, %sub[%c0, %c0, %c0] : memref<1x1x9xf32, strided<[1152, 9, 1], offset: ?>>
      gpu.return
    }
  }

  // Each offset of the subview fits, but the element offset of its result does
  // not.
  // CHECK-LABEL: gpu.module @subview_offset {
  gpu.module @subview_offset {
    gpu.func @kernel(%mem: memref<65536x65536xf32>) kernel attributes {known_block_size = array<i32: 64, 1, 1>, known_grid_size = array<i32: 65536, 1, 1>} {
      %c0 = arith.constant 0 : index
      %bid = gpu.block_id x
      %tid = gpu.thread_id x
      // expected-remark @below {{GPU module 'subview_offset' keeps its index bitwidth: subview offset may not fit in i32}}
      %sub = memref.subview %mem[%bid, %tid] [1, 1] [1, 1] : memref<65536x65536xf32> to memref<1x1xf32, strided<[65536, 1], offset: ?>>
      %v = memref.load %sub[%c0, %c0] : memref<1x1xf32, strided<[65536, 1], offset: ?>>
      memref.store %v, %mem[%c0, %c0] : memref<65536x65536xf32>
      gpu.return
    }
  }

  // CHECK-LABEL: gpu.module @unknown_arg {
  gpu.module @unknown_arg {
    // expected-remark @below {{GPU module 'unknown_arg' keeps its index bitwidth: index value in [-9223372036854775808, 9223372036854775807] may not fit in i32}}
    gpu.func @kernel(%mem: memref<?xf32>, %n: index) kernel attributes {known_block_size = array<i32: 32, 1, 1>, known_grid_size = array<i32: 1, 1, 1>} {
      %tid = gpu.thread_id x
      %in = arith.cmpi slt, %tid, %n : index
      scf.if %in {
        %v = memref.load %mem[%tid] : memref<?xf32>
        memref.store %v, %mem[%tid] : memref<?xf32>
      }
      gpu.return
    }
  }

  // An unused argument of unknown range does not matter.
  // CHECK-LABEL: gpu.module @unused_arg attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>}
  gpu.module @unused_arg {
    gpu.func @kernel(%mem: memref<?xf32>, %n: index) kernel attributes {known_block_size = array<i32: 32, 1, 1>, known_grid_size = array<i32: 1, 1, 1>} {
      %tid = gpu.thread_id x
      %v = memref.load %mem[%tid] : memref<?xf32>
      memref.store %v, %mem[%tid] : memref<?xf32>
      gpu.return
    }
  }

  // CHECK-LABEL: gpu.module @big_grid {
  gpu.module @big_grid {
    gpu.func @kernel(%mem: memref<?xf32>) kernel attributes {known_block_size = array<i32: 1024, 1, 1>, known_grid_size = array<i32: 16777216, 1, 1>} {
      %tid = gpu.thread_id x
      %bid = gpu.block_id x
      %bdim = gpu.block_dim x
      // expected-remark-re @below {{GPU module 'big_grid' keeps its index bitwidth: index value in {{.*}} may not fit in i32}}
      %off = arith.muli %bid, %bdim : index
      %i = arith.addi %off, %tid : index
      %v = memref.load %mem[%i] : memref<?xf32>
      memref.store %v, %mem[%i] : memref<?xf32>
      gpu.return
    }
  }

  // The induction variable fits, but its increment past the last iteration
  // does not.
  // CHECK-LABEL: gpu.module @loop {
  gpu.module @loop {
    gpu.func @kernel(%mem: memref<?xf32>) kernel {
      %c0 = arith.constant 0 : index
      %c2 = arith.constant 2 : index
      %max = arith.constant 2147483647 : index
      // expected-remark @below {{GPU module 'loop' keeps its index bitwidth: loop induction variable increment may not fit in i32}}
      scf.for %i = %c0 to %max step %c2 {
        %v = memref.load %mem[%i] : memref<?xf32>
        memref.store %v, %mem[%c0] : memref<?xf32>
      }
      gpu.return
    }
  }

  // CHECK-LABEL: gpu.module @unsigned {
  gpu.module @unsigned {
    gpu.func @kernel(%mem: memref<?xf32>) kernel attributes {known_block_size = array<i32: 256, 1, 1>} {
      %c5 = arith.constant 5 : index
      %c7 = arith.constant 7 : index
      %tid = gpu.thread_id x
      %d = arith.subi %tid, %c5 : index
      // expected-remark @below {{GPU module 'unsigned' keeps its index bitwidth: unsigned operation on a possibly negative index}}
      %r = arith.remui %d, %c7 : index
      %v = memref.load %mem[%r] : memref<?xf32>
      memref.store %v, %mem[%r] : memref<?xf32>
      gpu.return
    }
  }

  // Each index fits, but the element offset of the access does not.
  // CHECK-LABEL: gpu.module @linearized {
  gpu.module @linearized {
    gpu.func @kernel(%mem: memref<?x65536xf32>) kernel attributes {known_block_size = array<i32: 64, 1, 1>, known_grid_size = array<i32: 65536, 1, 1>} {
      %c0 = arith.constant 0 : index
      %bid = gpu.block_id x
      %tid = gpu.thread_id x
      // expected-remark @below {{GPU module 'linearized' keeps its index bitwidth: linearized memory access offset may not fit in i32}}
      %v = memref.load %mem[%bid, %tid] : memref<?x65536xf32>
      memref.store %v, %mem[%c0, %c0] : memref<?x65536xf32>
      gpu.return
    }
  }

  // A module that already uses a 32-bit index is left alone.
  // CHECK-LABEL: gpu.module @narrow attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>}
  gpu.module @narrow attributes {dlti.dl_spec = #dlti.dl_spec<index = 32 : i64>} {
    gpu.func @kernel(%mem: memref<?xf32>, %n: index) kernel {
      %v = memref.load %mem[%n] : memref<?xf32>
      memref.store %v, %mem[%n] : memref<?xf32>
      gpu.return
    }
  }
}
