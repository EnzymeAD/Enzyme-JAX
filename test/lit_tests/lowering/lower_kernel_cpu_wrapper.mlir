// RUN: enzymexlamlir-opt %s --split-input-file --pass-pipeline="builtin.module(lower-kernel{backend=cpu})" | FileCheck %s
// RUN: enzymexlamlir-opt %s --split-input-file --pass-pipeline="builtin.module(lower-kernel{backend=cpu})" --mlir-print-debuginfo --mlir-print-local-scope | FileCheck %s --check-prefix=LOC

// Lowering emits only the 6 upper-bound index constants (no dead 0/1 constants),
// rewrites all 6 NVVM block/thread ID ops to `arith.index_castui` preserving
// each index op's location, rewrites `llvm.return` and `llvm.unreachable` to
// `scf.yield`, and forwards discardable attributes to `enzymexla.jit_call`.
module {
  llvm.func internal ptx_kernelcc @nvvm_kern(%ptr: !llvm.ptr<1>) {
    %bx = nvvm.read.ptx.sreg.ctaid.x : i32
    %by = nvvm.read.ptx.sreg.ctaid.y : i32
    %bz = nvvm.read.ptx.sreg.ctaid.z : i32
    %tx = nvvm.read.ptx.sreg.tid.x : i32 loc("tid_x")
    %ty = nvvm.read.ptx.sreg.tid.y : i32
    %tz = nvvm.read.ptx.sreg.tid.z : i32
    %s0 = llvm.add %bx, %by : i32
    %s1 = llvm.add %s0, %bz : i32
    %s2 = llvm.add %s1, %tx : i32
    %s3 = llvm.add %s2, %ty : i32
    %s4 = llvm.add %s3, %tz : i32
    %zero = llvm.mlir.constant(0 : i32) : i32
    %cond = llvm.icmp "eq" %s4, %zero : i32
    llvm.cond_br %cond, ^trap, ^exit
  ^trap:
    llvm.unreachable
  ^exit:
    llvm.store %s4, %ptr <alignment = 4> : i32, !llvm.ptr<1>
    llvm.return
  } loc("kernel_def")

  func.func @nvvm_ids_and_attrs(%in: tensor<4xi32>) -> tensor<4xi32> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c2 = stablehlo.constant dense<2> : tensor<i64>
    %c3 = stablehlo.constant dense<3> : tensor<i64>
    %c4 = stablehlo.constant dense<4> : tensor<i64>
    %c5 = stablehlo.constant dense<5> : tensor<i64>
    %c6 = stablehlo.constant dense<6> : tensor<i64>
    %c7 = stablehlo.constant dense<7> : tensor<i64>
    %res = enzymexla.kernel_call @nvvm_kern blocks in (%c2, %c3, %c4) threads in (%c5, %c6, %c7) shmem=%c0 (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> {test.tag = "keep"} : (tensor<4xi32>) -> tensor<4xi32>
    return %res : tensor<4xi32>
  }
}

// CHECK-LABEL: func.func private @nvvm_kern$par0(
// CHECK-SAME:      %[[PTR:.+]]: !llvm.ptr<1>
// CHECK-NEXT:    %[[C2:.+]] = arith.constant 2 : index
// CHECK-NEXT:    %[[C3:.+]] = arith.constant 3 : index
// CHECK-NEXT:    %[[C4:.+]] = arith.constant 4 : index
// CHECK-NEXT:    %[[C5:.+]] = arith.constant 5 : index
// CHECK-NEXT:    %[[C6:.+]] = arith.constant 6 : index
// CHECK-NEXT:    %[[C7:.+]] = arith.constant 7 : index
// CHECK-NEXT:    affine.parallel (%[[BX:.+]], %[[BY:.+]], %[[BZ:.+]], %[[TX:.+]], %[[TY:.+]], %[[TZ:.+]]) = (0, 0, 0, 0, 0, 0) to (symbol(%[[C2]]), symbol(%[[C3]]), symbol(%[[C4]]), symbol(%[[C5]]), symbol(%[[C6]]), symbol(%[[C7]])) {
// CHECK-NEXT:      scf.execute_region {
// CHECK-NEXT:        %{{.+}} = arith.index_castui %[[BX]] : index to i32
// CHECK-NEXT:        %{{.+}} = arith.index_castui %[[BY]] : index to i32
// CHECK-NEXT:        %{{.+}} = arith.index_castui %[[BZ]] : index to i32
// CHECK-NEXT:        %{{.+}} = arith.index_castui %[[TX]] : index to i32
// CHECK-NEXT:        %{{.+}} = arith.index_castui %[[TY]] : index to i32
// CHECK-NEXT:        %{{.+}} = arith.index_castui %[[TZ]] : index to i32
// CHECK:             scf.yield
// CHECK:             llvm.store %{{.+}}, %[[PTR]]
// CHECK-NEXT:        scf.yield
// CHECK-NOT:       llvm.unreachable
// CHECK-NOT:       llvm.return
// CHECK-LABEL: func.func @nvvm_ids_and_attrs(
// CHECK-SAME:      %[[IN:.+]]: tensor<4xi32>
// CHECK:         %[[RES:.+]] = enzymexla.jit_call @nvvm_kern$par0 (%[[IN]]) <output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]> {test.tag = "keep"} : (tensor<4xi32>) -> tensor<4xi32>
// CHECK-NEXT:    return %[[RES]]

// LOC-LABEL: func.func private @nvvm_kern$par0
// LOC:         arith.index_castui %{{.+}} : index to i32 loc("tid_x")

// -----

// `gpu.block_id` and `gpu.thread_id` ops along all three axes are replaced
// directly with the corresponding `affine.parallel` induction variables, and
// `func.return` becomes `scf.yield`.
module {
  func.func private @gpu_id_kern(%ptr: !llvm.ptr<1>) {
    %bx = gpu.block_id x
    %by = gpu.block_id y
    %bz = gpu.block_id z
    %tx = gpu.thread_id x
    %ty = gpu.thread_id y
    %tz = gpu.thread_id z
    %s0 = arith.addi %bx, %by : index
    %s1 = arith.addi %s0, %bz : index
    %s2 = arith.addi %s1, %tx : index
    %s3 = arith.addi %s2, %ty : index
    %s4 = arith.addi %s3, %tz : index
    %val = arith.index_castui %s4 : index to i64
    llvm.store %val, %ptr <alignment = 8> : i64, !llvm.ptr<1>
    return
  }

  func.func @gpu_ids_and_func_return(%in: tensor<4xi64>) -> tensor<4xi64> {
    %c0 = stablehlo.constant dense<0> : tensor<i64>
    %c1 = stablehlo.constant dense<1> : tensor<i64>
    %res = enzymexla.kernel_call @gpu_id_kern blocks in (%c1, %c1, %c1) threads in (%c1, %c1, %c1) shmem=%c0 (%in) <{output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>]}> : (tensor<4xi64>) -> tensor<4xi64>
    return %res : tensor<4xi64>
  }
}

// CHECK-LABEL: func.func private @gpu_id_kern$par0(
// CHECK-SAME:      %[[PTR:.+]]: !llvm.ptr<1>
// CHECK-NEXT:    %[[C0:.+]] = arith.constant 1 : index
// CHECK-NEXT:    %[[C1:.+]] = arith.constant 1 : index
// CHECK-NEXT:    %[[C2:.+]] = arith.constant 1 : index
// CHECK-NEXT:    %[[C3:.+]] = arith.constant 1 : index
// CHECK-NEXT:    %[[C4:.+]] = arith.constant 1 : index
// CHECK-NEXT:    %[[C5:.+]] = arith.constant 1 : index
// CHECK-NEXT:    affine.parallel (%[[BX:.+]], %[[BY:.+]], %[[BZ:.+]], %[[TX:.+]], %[[TY:.+]], %[[TZ:.+]]) = (0, 0, 0, 0, 0, 0) to (symbol(%[[C0]]), symbol(%[[C1]]), symbol(%[[C2]]), symbol(%[[C3]]), symbol(%[[C4]]), symbol(%[[C5]])) {
// CHECK-NEXT:      scf.execute_region {
// CHECK-NEXT:        %[[S0:.+]] = arith.addi %[[BX]], %[[BY]] : index
// CHECK-NEXT:        %[[S1:.+]] = arith.addi %[[S0]], %[[BZ]] : index
// CHECK-NEXT:        %[[S2:.+]] = arith.addi %[[S1]], %[[TX]] : index
// CHECK-NEXT:        %[[S3:.+]] = arith.addi %[[S2]], %[[TY]] : index
// CHECK-NEXT:        %[[S4:.+]] = arith.addi %[[S3]], %[[TZ]] : index
// CHECK-NEXT:        %[[VAL:.+]] = arith.index_castui %[[S4]] : index to i64
// CHECK-NEXT:        llvm.store %[[VAL]], %[[PTR]]
// CHECK-NEXT:        scf.yield
// CHECK-LABEL: func.func @gpu_ids_and_func_return(

// LOC-LABEL: func.func @gpu_ids_and_func_return
