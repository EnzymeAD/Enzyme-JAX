// RUN: enzymexlamlir-opt %s --split-input-file --pass-pipeline="builtin.module(lower-kernel{backend=cpu},canonicalize)" | FileCheck %s --implicit-check-not=ptx_kernelcc
// RUN: enzymexlamlir-opt %s --split-input-file --pass-pipeline="builtin.module(lower-kernel{backend=cpu},canonicalize,llvm-to-memref-access)" | FileCheck %s --check-prefix=MEMREF

// Repeated calls with identical callee, launch dims, and input types reuse a
// single lowered `$par` function; calls differing in block dims, grid dims,
// tensor shapes, or element types emit distinct wrappers so
// `llvm-to-memref-access` preserves exact static memref types for each.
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

  func.func @dedup_dims_shapes_and_dtypes(
      %in0: tensor<64xi64>, %in1: tensor<64xi64>,
      %in_2d: tensor<8x8xi64>, %in_f64: tensor<64xf64>)
      -> (tensor<64xi64>, tensor<64xi64>, tensor<64xi64>,
          tensor<64xi64>, tensor<8x8xi64>, tensor<64xf64>) {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c2 = stablehlo.constant dense<2> : tensor<i64>
    %c40 = stablehlo.constant dense<40> : tensor<i64>
    %c42 = stablehlo.constant dense<42> : tensor<i64>
    // Identical launch dims and input type share @kern$par0.
    %r0 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c0 (%in0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    %r1 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c0 (%in1) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    // Different block dim emits distinct @kern$par1.
    %r2 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c42) shmem=%c0 (%r0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    // Different grid dim emits distinct @kern$par2.
    %r3 = enzymexla.kernel_call @kern blocks in (%c2, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c0 (%r1) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    // Same launch dims as @kern$par0, different tensor shape emits @kern$par3.
    %r4 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c0 (%in_2d) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<8x8xi64>) -> tensor<8x8xi64>
    // Same launch dims as @kern$par0, different element type emits @kern$par4.
    %r5 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c40) shmem=%c0 (%in_f64) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xf64>) -> tensor<64xf64>
    return %r0, %r1, %r2, %r3, %r4, %r5 : tensor<64xi64>, tensor<64xi64>, tensor<64xi64>, tensor<64xi64>, tensor<8x8xi64>, tensor<64xf64>
  }
}

// CHECK-LABEL: module {
// CHECK:         func.func private @kern$par0(%{{.+}}: !llvm.ptr<1>) {
// CHECK:           affine.parallel ({{.+}}) = (0, 0, 0, 0, 0, 0) to (1, 1, 1, 1, 1, 40) {
// CHECK:         func.func private @kern$par1(%{{.+}}: !llvm.ptr<1>) {
// CHECK:           affine.parallel ({{.+}}) = (0, 0, 0, 0, 0, 0) to (1, 1, 1, 1, 1, 42) {
// CHECK:         func.func private @kern$par2(%{{.+}}: !llvm.ptr<1>) {
// CHECK:           affine.parallel ({{.+}}) = (0, 0, 0, 0, 0, 0) to (2, 1, 1, 1, 1, 40) {
// CHECK:         func.func private @kern$par3(%{{.+}}: !llvm.ptr<1>) {
// CHECK:           affine.parallel ({{.+}}) = (0, 0, 0, 0, 0, 0) to (1, 1, 1, 1, 1, 40) {
// CHECK:         func.func private @kern$par4(%{{.+}}: !llvm.ptr<1>) {
// CHECK:           affine.parallel ({{.+}}) = (0, 0, 0, 0, 0, 0) to (1, 1, 1, 1, 1, 40) {
// Exactly five wrappers are emitted because the first two calls share @kern$par0.
// CHECK-NOT:     func.func private @kern$par
// CHECK-LABEL:   func.func @dedup_dims_shapes_and_dtypes(
// CHECK-SAME:        %[[IN0:.+]]: tensor<64xi64>, %[[IN1:.+]]: tensor<64xi64>,
// CHECK-SAME:        %[[IN_2D:.+]]: tensor<8x8xi64>, %[[IN_F64:.+]]: tensor<64xf64>)
// CHECK-NEXT:      %[[R0:.+]] = enzymexla.jit_call @kern$par0 (%[[IN0]])
// CHECK-NEXT:      %[[R1:.+]] = enzymexla.jit_call @kern$par0 (%[[IN1]])
// CHECK-NEXT:      %[[R2:.+]] = enzymexla.jit_call @kern$par1 (%[[R0]])
// CHECK-NEXT:      %[[R3:.+]] = enzymexla.jit_call @kern$par2 (%[[R1]])
// CHECK-NEXT:      %[[R4:.+]] = enzymexla.jit_call @kern$par3 (%[[IN_2D]])
// CHECK-NEXT:      %[[R5:.+]] = enzymexla.jit_call @kern$par4 (%[[IN_F64]])
// CHECK-NEXT:      return %[[R0]], %[[R1]], %[[R2]], %[[R3]], %[[R4]], %[[R5]]

// MEMREF-LABEL: module {
// MEMREF:         func.func private @kern$par0(%{{.+}}: memref<64xi64, 1>)
// MEMREF:         func.func private @kern$par1(%{{.+}}: memref<64xi64, 1>)
// MEMREF:         func.func private @kern$par2(%{{.+}}: memref<64xi64, 1>)
// MEMREF:         func.func private @kern$par3(%{{.+}}: memref<8x8xi64, 1>)
// MEMREF:         func.func private @kern$par4(%{{.+}}: memref<64xf64, 1>)
// MEMREF-NOT:     func.func private @kern$par
// MEMREF-LABEL:   func.func @dedup_dims_shapes_and_dtypes

// -----

// Distinct callees with identical dims/input types are not merged, and
// multi-operand calls differing only in a trailing operand type emit distinct
// wrappers.
module {
  llvm.func internal ptx_kernelcc @kern_a(%dst: !llvm.ptr<1>, %src: !llvm.ptr<1>) {
    %val = llvm.load %src <alignment = 1> : !llvm.ptr<1> -> i64
    llvm.store %val, %dst <alignment = 1> : i64, !llvm.ptr<1>
    llvm.return
  }

  llvm.func internal ptx_kernelcc @kern_b(%dst: !llvm.ptr<1>, %src: !llvm.ptr<1>) {
    %val = llvm.load %src <alignment = 1> : !llvm.ptr<1> -> i64
    %inc = llvm.add %val, %val : i64
    llvm.store %inc, %dst <alignment = 1> : i64, !llvm.ptr<1>
    llvm.return
  }

  func.func @distinct_callees_and_multi_operands(
      %a: tensor<16xi64>, %b: tensor<16xi64>, %c: tensor<4x4xi64>)
      -> (tensor<16xi64>, tensor<16xi64>, tensor<16xi64>) {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %r0 = enzymexla.kernel_call @kern_a blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%a, %b) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>, tensor<16xi64>) -> tensor<16xi64>
    // Different trailing operand shape emits a distinct wrapper for @kern_a.
    %r1 = enzymexla.kernel_call @kern_a blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%a, %c) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>, tensor<4x4xi64>) -> tensor<16xi64>
    // Different callee with same dims and operand types emits a distinct wrapper.
    %r2 = enzymexla.kernel_call @kern_b blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%r0, %b) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>, tensor<16xi64>) -> tensor<16xi64>
    return %r0, %r1, %r2 : tensor<16xi64>, tensor<16xi64>, tensor<16xi64>
  }
}

// CHECK-LABEL: module {
// CHECK:         func.func private @kern_a$par0(%{{.+}}: !llvm.ptr<1>, %{{.+}}: !llvm.ptr<1>)
// CHECK:         func.func private @kern_a$par1(%{{.+}}: !llvm.ptr<1>, %{{.+}}: !llvm.ptr<1>)
// CHECK:         func.func private @kern_b$par2(%{{.+}}: !llvm.ptr<1>, %{{.+}}: !llvm.ptr<1>)
// CHECK-LABEL:   func.func @distinct_callees_and_multi_operands(
// CHECK-SAME:        %[[A:.+]]: tensor<16xi64>, %[[B:.+]]: tensor<16xi64>, %[[C:.+]]: tensor<4x4xi64>)
// CHECK-NEXT:      %[[R0:.+]] = enzymexla.jit_call @kern_a$par0 (%[[A]], %[[B]])
// CHECK-NEXT:      %[[R1:.+]] = enzymexla.jit_call @kern_a$par1 (%[[A]], %[[C]])
// CHECK-NEXT:      %[[R2:.+]] = enzymexla.jit_call @kern_b$par2 (%[[R0]], %[[B]])
// CHECK-NEXT:      return %[[R0]], %[[R1]], %[[R2]]

// MEMREF-LABEL: module {
// MEMREF:         func.func private @kern_a$par0(%{{.+}}: memref<16xi64, 1>, %{{.+}}: memref<16xi64, 1>)
// MEMREF:         func.func private @kern_a$par1(%{{.+}}: memref<16xi64, 1>, %{{.+}}: memref<4x4xi64, 1>)
// MEMREF:         func.func private @kern_b$par2(%{{.+}}: memref<16xi64, 1>, %{{.+}}: memref<16xi64, 1>)
// MEMREF-LABEL:   func.func @distinct_callees_and_multi_operands

// -----

// Symbol collision avoidance combined with deduplication: a pre-existing
// `@kern$par0` is skipped and both identical calls share `@kern$par1`.
module {
  func.func private @kern$par0() {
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

// CHECK-LABEL: module {
// CHECK:         func.func private @kern$par0()
// CHECK:         func.func private @kern$par1(%{{.+}}: !llvm.ptr<1>) {
// CHECK:           affine.parallel ({{.+}}) = (0, 0, 0, 0, 0, 0) to (1, 1, 1, 1, 1, 8) {
// Pre-existing @kern$par0 was skipped and both calls reuse @kern$par1.
// CHECK-NOT:     func.func private @kern$par
// CHECK-LABEL:   func.func @skip_colliding_symbol_and_dedup(
// CHECK-SAME:        %[[IN0:.+]]: tensor<64xi64>, %[[IN1:.+]]: tensor<64xi64>)
// CHECK-NEXT:      %[[R0:.+]] = enzymexla.jit_call @kern$par1 (%[[IN0]])
// CHECK-NEXT:      %[[R1:.+]] = enzymexla.jit_call @kern$par1 (%[[IN1]])
// CHECK-NEXT:      return %[[R0]], %[[R1]]

// MEMREF-LABEL: module {
// MEMREF:         func.func private @kern$par0()
// MEMREF:         func.func private @kern$par1(%{{.+}}: memref<64xi64, 1>)
// MEMREF-NOT:     func.func private @kern$par
// MEMREF-LABEL:   func.func @skip_colliding_symbol_and_dedup

// -----

// Nested symbol table deduplication and visibility: a kernel inside `@inner`
// called locally (`@kern`) and then via nested ref (`@inner::@kern`) shares
// one `nested` wrapper widened from `private` (`@kern$par0`), while a nested-only
// specialization (`@kern$par1`) is emitted directly with `nested` visibility.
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
// CHECK:         module @inner {
// CHECK:           func.func nested @kern$par0(%{{.+}}: !llvm.ptr<1>)
// CHECK:           func.func nested @kern$par1(%{{.+}}: !llvm.ptr<1>)
// Only two wrappers are created inside @inner because the first outer call reuses @kern$par0.
// CHECK-NOT:       @kern$par
// CHECK-LABEL:     func.func @local_caller(
// CHECK-SAME:          %[[LIN:.+]]: tensor<16xi64>)
// CHECK-NEXT:        %[[LRES:.+]] = enzymexla.jit_call @kern$par0 (%[[LIN]])
// CHECK-NEXT:        return %[[LRES]]
// CHECK-LABEL:   func.func @outer_caller(
// CHECK-SAME:        %[[OIN0:.+]]: tensor<16xi64>, %[[OIN1:.+]]: tensor<16xi64>)
// CHECK-NEXT:      %[[OR0:.+]] = enzymexla.jit_call @inner::@kern$par0 (%[[OIN0]])
// CHECK-NEXT:      %[[OR1:.+]] = enzymexla.jit_call @inner::@kern$par1 (%[[OIN1]])
// CHECK-NEXT:      return %[[OR0]], %[[OR1]]

// MEMREF-LABEL: module {
// MEMREF:         module @inner {
// MEMREF:           func.func nested @kern$par0(%{{.+}}: !llvm.ptr<1>)
// MEMREF:           func.func nested @kern$par1(%{{.+}}: !llvm.ptr<1>)
// MEMREF-LABEL:   func.func @outer_caller
