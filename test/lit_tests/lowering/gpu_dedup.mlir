// RUN: enzymexlamlir-opt %s --split-input-file --pass-pipeline="builtin.module(lower-kernel{backend=cuda},canonicalize)" | FileCheck %s --implicit-check-not=ptx_kernelcc

// Repeated GPU calls with identical callee, launch dims, shmem, and cluster
// dims reuse a single lowered `$call$` wrapper (even across differing call-site
// tensor shapes/element types or explicit unit clusters), while calls differing
// in block dims, grid dims, shmem, or non-unit cluster dims emit distinct
// wrappers sharing the same `gpu.module`.
module {
  llvm.func internal ptx_kernelcc @kern(%ptr: !llvm.ptr<1>) {
    %tid = nvvm.read.ptx.sreg.tid.x : i32
    %idx = llvm.zext %tid : i32 to i64
    %gep = llvm.getelementptr inbounds %ptr[%idx] : (!llvm.ptr<1>, i64) -> !llvm.ptr<1>, i64
    %val = llvm.load %gep <alignment = 1> : !llvm.ptr<1> -> i64
    %sq = llvm.mul %val, %val : i64
    llvm.store %sq, %gep <alignment = 1> : i64, !llvm.ptr<1>
    llvm.return
  }

  func.func @dedup_dims_shmem_clusters_and_types(
      %in0: tensor<64xi64>, %in1: tensor<64xi64>,
      %in_2d: tensor<8x8xi64>, %in_f64: tensor<64xf64>)
      -> (tensor<64xi64>, tensor<64xi64>, tensor<64xi64>, tensor<8x8xi64>,
          tensor<64xf64>, tensor<64xi64>, tensor<64xi64>, tensor<64xi64>,
          tensor<64xi64>, tensor<64xi64>) {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c2 = stablehlo.constant dense<2> : tensor<i64>
    %c40 = stablehlo.constant dense<40> : tensor<i64>
    %c42 = stablehlo.constant dense<42> : tensor<i64>
    %c128 = stablehlo.constant dense<128> : tensor<i64>
    // Identical launch config shares @kern$call$1.
    %r0 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c0 (%in0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    %r1 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c0 (%in1) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    // Explicit unit clusters match omitted clusters and share @kern$call$1.
    %r2 = enzymexla.kernel_call @kern clusters in (%c1, %c1, %c1) blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c0 (%r0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    // Differing tensor shape and element type still share @kern$call$1 on GPU.
    %r3 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c0 (%in_2d) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<8x8xi64>) -> tensor<8x8xi64>
    %r4 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c0 (%in_f64) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xf64>) -> tensor<64xf64>
    // Different block dim emits @kern$call$2.
    %r5 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c42) shmem=%c0 (%r1) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    // Different grid dim emits @kern$call$3.
    %r6 = enzymexla.kernel_call @kern blocks in (%c2, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c0 (%r2) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    // Different dynamic shared memory size emits @kern$call$4.
    %r7 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c128 (%r5) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    // Non-unit cluster dims emit @kern$call$5, reused by identical cluster call.
    %r8 = enzymexla.kernel_call @kern clusters in (%c2, %c1, %c1) blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c0 (%r6) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    %r9 = enzymexla.kernel_call @kern clusters in (%c2, %c1, %c1) blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c0 (%r7) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    return %r0, %r1, %r2, %r3, %r4, %r5, %r6, %r7, %r8, %r9 : tensor<64xi64>, tensor<64xi64>, tensor<64xi64>, tensor<8x8xi64>, tensor<64xf64>, tensor<64xi64>, tensor<64xi64>, tensor<64xi64>, tensor<64xi64>, tensor<64xi64>
  }
}

// CHECK-LABEL: module attributes {gpu.container_module} {
// CHECK:         gpu.module @gpumod_kern {
// CHECK:           gpu.func @kern(%{{.+}}: !llvm.ptr<1>) kernel
// CHECK:         }
// CHECK-NOT:     gpu.module @gpumod_kern
// CHECK:         func.func private @kern$call$1(%{{.+}}: !llvm.ptr<1>) {
// CHECK-DAG:       %[[C1_1:.+]] = arith.constant 1 : i64
// CHECK-DAG:       %[[C40_1:.+]] = arith.constant 40 : i64
// CHECK-DAG:       %[[C0_1:.+]] = arith.constant 0 : i32
// CHECK:           gpu.launch_func async [%{{.+}}] @gpumod_kern::@kern blocks in (%[[C1_1]], %[[C1_1]], %[[C1_1]]) threads in (%[[C1_1]], %[[C1_1]], %[[C40_1]]) : i64 dynamic_shared_memory_size %[[C0_1]]
// CHECK:         func.func private @kern$call$2(%{{.+}}: !llvm.ptr<1>) {
// CHECK-DAG:       %[[C1_2:.+]] = arith.constant 1 : i64
// CHECK-DAG:       %[[C42_2:.+]] = arith.constant 42 : i64
// CHECK-DAG:       %[[C0_2:.+]] = arith.constant 0 : i32
// CHECK:           gpu.launch_func async [%{{.+}}] @gpumod_kern::@kern blocks in (%[[C1_2]], %[[C1_2]], %[[C1_2]]) threads in (%[[C1_2]], %[[C1_2]], %[[C42_2]]) : i64 dynamic_shared_memory_size %[[C0_2]]
// CHECK:         func.func private @kern$call$3(%{{.+}}: !llvm.ptr<1>) {
// CHECK-DAG:       %[[C2_3:.+]] = arith.constant 2 : i64
// CHECK-DAG:       %[[C1_3:.+]] = arith.constant 1 : i64
// CHECK-DAG:       %[[C40_3:.+]] = arith.constant 40 : i64
// CHECK-DAG:       %[[C0_3:.+]] = arith.constant 0 : i32
// CHECK:           gpu.launch_func async [%{{.+}}] @gpumod_kern::@kern blocks in (%[[C2_3]], %[[C1_3]], %[[C1_3]]) threads in (%[[C1_3]], %[[C1_3]], %[[C40_3]]) : i64 dynamic_shared_memory_size %[[C0_3]]
// CHECK:         func.func private @kern$call$4(%{{.+}}: !llvm.ptr<1>) {
// CHECK-DAG:       %[[C1_4:.+]] = arith.constant 1 : i64
// CHECK-DAG:       %[[C40_4:.+]] = arith.constant 40 : i64
// CHECK-DAG:       %[[C128_4:.+]] = arith.constant 128 : i32
// CHECK:           gpu.launch_func async [%{{.+}}] @gpumod_kern::@kern blocks in (%[[C1_4]], %[[C1_4]], %[[C1_4]]) threads in (%[[C1_4]], %[[C1_4]], %[[C40_4]]) : i64 dynamic_shared_memory_size %[[C128_4]]
// CHECK:         func.func private @kern$call$5(%{{.+}}: !llvm.ptr<1>) {
// CHECK-DAG:       %[[C2_5:.+]] = arith.constant 2 : i64
// CHECK-DAG:       %[[C1_5:.+]] = arith.constant 1 : i64
// CHECK-DAG:       %[[C40_5:.+]] = arith.constant 40 : i64
// CHECK-DAG:       %[[C0_5:.+]] = arith.constant 0 : i32
// CHECK:           gpu.launch_func async [%{{.+}}] @gpumod_kern::@kern clusters in (%[[C2_5]], %[[C1_5]], %[[C1_5]]) blocks in (%[[C1_5]], %[[C1_5]], %[[C1_5]]) threads in (%[[C1_5]], %[[C1_5]], %[[C40_5]]) : i64 dynamic_shared_memory_size %[[C0_5]]
// CHECK-NOT:     func.func private @kern$call$
// CHECK-LABEL:   func.func @dedup_dims_shmem_clusters_and_types(
// CHECK-SAME:        %[[IN0:.+]]: tensor<64xi64>, %[[IN1:.+]]: tensor<64xi64>,
// CHECK-SAME:        %[[IN_2D:.+]]: tensor<8x8xi64>, %[[IN_F64:.+]]: tensor<64xf64>)
// CHECK-NEXT:      %[[R0:.+]] = enzymexla.jit_call @kern$call$1 (%[[IN0]])
// CHECK-NEXT:      %[[R1:.+]] = enzymexla.jit_call @kern$call$1 (%[[IN1]])
// CHECK-NEXT:      %[[R2:.+]] = enzymexla.jit_call @kern$call$1 (%[[R0]])
// CHECK-NEXT:      %[[R3:.+]] = enzymexla.jit_call @kern$call$1 (%[[IN_2D]])
// CHECK-NEXT:      %[[R4:.+]] = enzymexla.jit_call @kern$call$1 (%[[IN_F64]])
// CHECK-NEXT:      %[[R5:.+]] = enzymexla.jit_call @kern$call$2 (%[[R1]])
// CHECK-NEXT:      %[[R6:.+]] = enzymexla.jit_call @kern$call$3 (%[[R2]])
// CHECK-NEXT:      %[[R7:.+]] = enzymexla.jit_call @kern$call$4 (%[[R5]])
// CHECK-NEXT:      %[[R8:.+]] = enzymexla.jit_call @kern$call$5 (%[[R6]])
// CHECK-NEXT:      %[[R9:.+]] = enzymexla.jit_call @kern$call$5 (%[[R7]])
// CHECK-NEXT:      return %[[R0]], %[[R1]], %[[R2]], %[[R3]], %[[R4]], %[[R5]], %[[R6]], %[[R7]], %[[R8]], %[[R9]]

// -----

// Distinct callees with identical launch dims, shmem, and clusters are not
// merged.
module {
  llvm.func internal ptx_kernelcc @kern_a(%ptr: !llvm.ptr<1>) {
    %one = llvm.mlir.constant(1 : i64) : i64
    llvm.store %one, %ptr <alignment = 1> : i64, !llvm.ptr<1>
    llvm.return
  }

  llvm.func internal ptx_kernelcc @kern_b(%ptr: !llvm.ptr<1>) {
    %two = llvm.mlir.constant(2 : i64) : i64
    llvm.store %two, %ptr <alignment = 1> : i64, !llvm.ptr<1>
    llvm.return
  }

  func.func @distinct_callees(%a: tensor<16xi64>, %b: tensor<16xi64>)
      -> (tensor<16xi64>, tensor<16xi64>) {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %r0 = enzymexla.kernel_call @kern_a blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%a) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>) -> tensor<16xi64>
    %r1 = enzymexla.kernel_call @kern_b blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%b) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>) -> tensor<16xi64>
    return %r0, %r1 : tensor<16xi64>, tensor<16xi64>
  }
}

// CHECK-LABEL: module attributes {gpu.container_module} {
// CHECK:         gpu.module @gpumod_kern_a
// CHECK:         func.func private @kern_a$call$1(%{{.+}}: !llvm.ptr<1>)
// CHECK:         gpu.module @gpumod_kern_b
// CHECK:         func.func private @kern_b$call$2(%{{.+}}: !llvm.ptr<1>)
// CHECK-LABEL:   func.func @distinct_callees(
// CHECK-SAME:        %[[A:.+]]: tensor<16xi64>, %[[B:.+]]: tensor<16xi64>)
// CHECK-NEXT:      %[[R0:.+]] = enzymexla.jit_call @kern_a$call$1 (%[[A]])
// CHECK-NEXT:      %[[R1:.+]] = enzymexla.jit_call @kern_b$call$2 (%[[B]])
// CHECK-NEXT:      return %[[R0]], %[[R1]]

// -----

// Symbol collision avoidance combined with GPU deduplication: a pre-existing
// `@kern$call$1` is skipped and both identical calls share `@kern$call$2`.
module {
  func.func private @kern$call$1() {
    return
  }

  llvm.func internal ptx_kernelcc @kern(%ptr: !llvm.ptr<1>) {
    %one = llvm.mlir.constant(1 : i64) : i64
    llvm.store %one, %ptr <alignment = 1> : i64, !llvm.ptr<1>
    llvm.return
  }

  func.func @skip_colliding_symbol_and_dedup(
      %in0: tensor<64xi64>, %in1: tensor<64xi64>)
      -> (tensor<64xi64>, tensor<64xi64>) {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r0 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c8) shmem=%c0 (%in0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    %r1 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c8) shmem=%c0 (%in1) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    return %r0, %r1 : tensor<64xi64>, tensor<64xi64>
  }
}

// CHECK-LABEL: module attributes {gpu.container_module} {
// CHECK:         func.func private @kern$call$1()
// CHECK:         gpu.module @gpumod_kern
// CHECK:         func.func private @kern$call$2(%{{.+}}: !llvm.ptr<1>)
// CHECK-NOT:     func.func private @kern$call$
// CHECK-LABEL:   func.func @skip_colliding_symbol_and_dedup(
// CHECK-SAME:        %[[IN0:.+]]: tensor<64xi64>, %[[IN1:.+]]: tensor<64xi64>)
// CHECK-NEXT:      %[[R0:.+]] = enzymexla.jit_call @kern$call$2 (%[[IN0]])
// CHECK-NEXT:      %[[R1:.+]] = enzymexla.jit_call @kern$call$2 (%[[IN1]])
// CHECK-NEXT:      return %[[R0]], %[[R1]]

// -----

// Nested symbol table deduplication and visibility: a kernel inside `@inner`
// called locally (`@kern`) and then via nested ref (`@inner::@kern`) shares
// one `nested` wrapper widened from `private` (`@kern$call$1`), while a
// nested-only specialization (`@kern$call$2`) is emitted directly with
// `nested` visibility.
module {
  module @inner {
    llvm.func @kern(%ptr: !llvm.ptr<1>) {
      %one = llvm.mlir.constant(1 : i64) : i64
      llvm.store %one, %ptr <alignment = 1> : i64, !llvm.ptr<1>
      llvm.return
    }

    func.func @local_caller(%in: tensor<16xi64>) -> tensor<16xi64> {
      %c0 = stablehlo.constant dense<0> : tensor<i64>
      %c1 = stablehlo.constant dense<1> : tensor<i64>
      %res = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>) -> tensor<16xi64>
      return %res : tensor<16xi64>
    }
  }

  func.func @outer_caller(%in0: tensor<16xi64>, %in1: tensor<16xi64>)
      -> (tensor<16xi64>, tensor<16xi64>) {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c2 = stablehlo.constant dense<2> : tensor<i64>
    %r0 = enzymexla.kernel_call @inner::@kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%in0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>) -> tensor<16xi64>
    %r1 = enzymexla.kernel_call @inner::@kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c2) shmem=%c0 (%in1) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>) -> tensor<16xi64>
    return %r0, %r1 : tensor<16xi64>, tensor<16xi64>
  }
}

// CHECK-LABEL: module {
// CHECK:         module @inner attributes {gpu.container_module} {
// CHECK:           gpu.module @gpumod_kern
// CHECK:           func.func nested @kern$call$1(%{{.+}}: !llvm.ptr<1>)
// CHECK:           func.func nested @kern$call$2(%{{.+}}: !llvm.ptr<1>)
// CHECK-NOT:       @kern$call$
// CHECK-LABEL:     func.func @local_caller(
// CHECK-SAME:          %[[LIN:.+]]: tensor<16xi64>)
// CHECK-NEXT:        %[[LRES:.+]] = enzymexla.jit_call @kern$call$1 (%[[LIN]])
// CHECK-NEXT:        return %[[LRES]]
// CHECK-LABEL:   func.func @outer_caller(
// CHECK-SAME:        %[[OIN0:.+]]: tensor<16xi64>, %[[OIN1:.+]]: tensor<16xi64>)
// CHECK-NEXT:      %[[OR0:.+]] = enzymexla.jit_call @inner::@kern$call$1 (%[[OIN0]])
// CHECK-NEXT:      %[[OR1:.+]] = enzymexla.jit_call @inner::@kern$call$2 (%[[OIN1]])
// CHECK-NEXT:      return %[[OR0]], %[[OR1]]
