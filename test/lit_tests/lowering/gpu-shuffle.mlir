// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(convert-polygeist-to-llvm{backend=cuda})" | FileCheck %s

// nvvm.shfl.sync takes 32 bits: wider values are shuffled in two words, and
// narrower ones extended.

module attributes {gpu.container_module} {
  gpu.module @mod [#nvvm.target] {
    // CHECK-LABEL: llvm.func @shuffle_f64(
    // CHECK-SAME:      %[[V:.+]]: f64, %[[OFFSET:.+]]: i32
    // CHECK:         %[[WORDS:.+]] = llvm.bitcast %[[V]] : f64 to vector<2xi32>
    // CHECK-DAG:     %[[LO:.+]] = llvm.extractelement %[[WORDS]][%{{.+}} : i32]
    // CHECK-DAG:     %[[HI:.+]] = llvm.extractelement %[[WORDS]][%{{.+}} : i32]
    // CHECK:         nvvm.shfl.sync bfly %[[MASK:.+]], %[[LO]], %[[OFFSET]], %{{.+}} return_value_and_is_valid : i32 -> !llvm.struct<(i32, i1)>
    // CHECK:         nvvm.shfl.sync bfly %[[MASK]], %[[HI]], %[[OFFSET]], %{{.+}} return_value_and_is_valid : i32 -> !llvm.struct<(i32, i1)>
    // CHECK:         llvm.bitcast %{{.+}} : vector<2xi32> to f64
    gpu.func @shuffle_f64(%v: f64, %offset: i32, %out: memref<f64>, %valid: memref<i1>) kernel {
      %width = arith.constant 32 : i32
      %r, %p = gpu.shuffle xor %v, %offset, %width : f64
      memref.store %r, %out[] : memref<f64>
      memref.store %p, %valid[] : memref<i1>
      gpu.return
    }

    // CHECK-LABEL: llvm.func @shuffle_f16(
    // CHECK-SAME:      %[[V:.+]]: f16, %[[OFFSET:.+]]: i32
    // CHECK:         %[[BITS:.+]] = llvm.bitcast %[[V]] : f16 to i16
    // CHECK:         %[[WORD:.+]] = llvm.zext %[[BITS]] : i16 to i32
    // CHECK:         %[[R:.+]] = nvvm.shfl.sync bfly %{{.+}}, %[[WORD]], %[[OFFSET]], %{{.+}} : i32 -> i32
    // CHECK:         %[[LOW:.+]] = llvm.trunc %[[R]] : i32 to i16
    // CHECK:         llvm.bitcast %[[LOW]] : i16 to f16
    gpu.func @shuffle_f16(%v: f16, %offset: i32, %out: memref<f16>) kernel {
      %width = arith.constant 32 : i32
      %r, %p = gpu.shuffle xor %v, %offset, %width : f16
      memref.store %r, %out[] : memref<f16>
      gpu.return
    }
  }
}
