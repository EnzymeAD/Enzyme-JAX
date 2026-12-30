// RUN: enzymexlamlir-opt %s --split-input-file --pass-pipeline="builtin.module(lower-kernel{backend=cuda})" | FileCheck %s --check-prefix=CUDA
// RUN: enzymexlamlir-opt %s --split-input-file --pass-pipeline="builtin.module(lower-kernel{backend=cpu})" | FileCheck %s --check-prefix=CPU

// Pre-existing wrapper symbol names are skipped via the enclosing SymbolTable
// on both CUDA and CPU backends. Calls use distinct thread counts so each call
// lowers to its own wrapper.
module {
  func.func private @kern$call$1() {
    return
  }
  func.func private @kern$call$3() {
    return
  }
  func.func private @kern$par0() {
    return
  }
  func.func private @kern$par2() {
    return
  }

  llvm.func internal ptx_kernelcc @kern(%ptr: !llvm.ptr<1>) {
    %one = llvm.mlir.constant(1 : i64) : i64
    llvm.store %one, %ptr <alignment = 1> : i64, !llvm.ptr<1>
    llvm.return
  }

  func.func @skip_colliding_symbols(%in0: tensor<64xi64>, %in1: tensor<64xi64>)
      -> (tensor<64xi64>, tensor<64xi64>) {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %c4 = stablehlo.constant dense<4> : tensor<i64>
    %c8 = stablehlo.constant dense<8> : tensor<i64>
    %r0 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c4) shmem=%c0 (%in0) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    %r1 = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c8) shmem=%c0 (%in1) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<64xi64>) -> tensor<64xi64>
    return %r0, %r1 : tensor<64xi64>, tensor<64xi64>
  }
}

// CUDA-LABEL: module
// CUDA:         func.func private @kern$call$1()
// CUDA:         func.func private @kern$call$3()
// CUDA:         func.func private @kern$call$2(%{{.+}}: !llvm.ptr<1>)
// CUDA:         func.func private @kern$call$4(%{{.+}}: !llvm.ptr<1>)
// CUDA-NOT:     func.func private @kern$call$
// CUDA-LABEL:   func.func @skip_colliding_symbols(
// CUDA-SAME:        %[[IN0:.+]]: tensor<64xi64>, %[[IN1:.+]]: tensor<64xi64>)
// CUDA:           %[[R0:.+]] = enzymexla.jit_call @kern$call$2 (%[[IN0]])
// CUDA:           %[[R1:.+]] = enzymexla.jit_call @kern$call$4 (%[[IN1]])
// CUDA:           return %[[R0]], %[[R1]]

// CPU-LABEL: module
// CPU:         func.func private @kern$par0()
// CPU:         func.func private @kern$par2()
// CPU:         func.func private @kern$par1(%{{.+}}: !llvm.ptr<1>)
// CPU:         func.func private @kern$par3(%{{.+}}: !llvm.ptr<1>)
// CPU-NOT:     func.func private @kern$par
// CPU-LABEL:   func.func @skip_colliding_symbols(
// CPU-SAME:        %[[IN0:.+]]: tensor<64xi64>, %[[IN1:.+]]: tensor<64xi64>)
// CPU:           %[[R0:.+]] = enzymexla.jit_call @kern$par1 (%[[IN0]])
// CPU:           %[[R1:.+]] = enzymexla.jit_call @kern$par3 (%[[IN1]])
// CPU:           return %[[R0]], %[[R1]]

// -----

// Collision avoidance also checks the immediate enclosing nested symbol table
// when a kernel is defined and invoked inside a nested module.
module {
  module @inner {
    func.func private @kern$call$1() {
      return
    }
    func.func private @kern$par0() {
      return
    }

    llvm.func internal ptx_kernelcc @kern(%ptr: !llvm.ptr<1>) {
      %one = llvm.mlir.constant(1 : i64) : i64
      llvm.store %one, %ptr <alignment = 1> : i64, !llvm.ptr<1>
      llvm.return
    }

    func.func @nested_skip_colliding_symbol(%in: tensor<16xi64>) -> tensor<16xi64> {
      %c0 = stablehlo.constant dense<0> : tensor<i64>
      %c1 = stablehlo.constant dense<1> : tensor<i64>
      %res = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>) -> tensor<16xi64>
      return %res : tensor<16xi64>
    }
  }
}

// CUDA-LABEL: module
// CUDA:         module @inner
// CUDA:           func.func private @kern$call$1()
// CUDA:           func.func private @kern$call$2(%{{.+}}: !llvm.ptr<1>)
// CUDA-LABEL:     func.func @nested_skip_colliding_symbol(
// CUDA-SAME:          %[[IN:.+]]: tensor<16xi64>)
// CUDA:             %[[RES:.+]] = enzymexla.jit_call @kern$call$2 (%[[IN]])
// CUDA:             return %[[RES]]

// CPU-LABEL: module
// CPU:         module @inner
// CPU:           func.func private @kern$par0()
// CPU:           func.func private @kern$par1(%{{.+}}: !llvm.ptr<1>)
// CPU-LABEL:     func.func @nested_skip_colliding_symbol(
// CPU-SAME:          %[[IN:.+]]: tensor<16xi64>)
// CPU:             %[[RES:.+]] = enzymexla.jit_call @kern$par1 (%[[IN]])
// CPU:             return %[[RES]]

// -----

// Independent pass invocations restart wrapper numbering deterministically at
// `$call$1` (CUDA) and `$par0` (CPU) with no shared global counter state.
module {
  llvm.func internal ptx_kernelcc @kern(%ptr: !llvm.ptr<1>) {
    %one = llvm.mlir.constant(1 : i64) : i64
    llvm.store %one, %ptr <alignment = 1> : i64, !llvm.ptr<1>
    llvm.return
  }

  func.func @deterministic_numbering_reset(%in: tensor<16xi64>) -> tensor<16xi64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %res = enzymexla.kernel_call @kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<16xi64>) -> tensor<16xi64>
    return %res : tensor<16xi64>
  }
}

// CUDA-LABEL: module
// CUDA:         func.func private @kern$call$1(%{{.+}}: !llvm.ptr<1>)
// CUDA-LABEL:   func.func @deterministic_numbering_reset(
// CUDA-SAME:        %[[IN:.+]]: tensor<16xi64>)
// CUDA:           %[[RES:.+]] = enzymexla.jit_call @kern$call$1 (%[[IN]])
// CUDA:           return %[[RES]]

// CPU-LABEL: module
// CPU:         func.func private @kern$par0(%{{.+}}: !llvm.ptr<1>)
// CPU-LABEL:   func.func @deterministic_numbering_reset(
// CPU-SAME:        %[[IN:.+]]: tensor<16xi64>)
// CPU:           %[[RES:.+]] = enzymexla.jit_call @kern$par0 (%[[IN]])
// CPU:           return %[[RES]]
