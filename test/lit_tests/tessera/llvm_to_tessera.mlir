// RUN: enzymexlamlir-opt %s -llvm-to-tessera -split-input-file | FileCheck %s

llvm.func @simple_func() attributes {tessera_op = "tessera_simple_func()"} {
  llvm.return
}

// CHECK: tessera.define @tessera_simple_func()
// CHECK-SAME: tessera.original_name = "simple_func"
// CHECK-SAME: argModes = []
// CHECK-SAME: pure = false
// CHECK-NEXT: tessera.return

// -----


llvm.func @func_with_args(%arg0: i32, %arg1: f32) -> i32 attributes {tessera_op = "tessera_func_with_args(x, y)"} {
  llvm.return %arg0 : i32
}

// CHECK: tessera.define @tessera_func_with_args(%arg0: i32, %arg1: f32)
// CHECK-SAME: tessera.original_name = "func_with_args"
// CHECK-SAME: argModes = [unit, unit]
// CHECK-SAME: pure = false
// CHECK-NEXT: tessera.return %arg0 : i32

// -----


llvm.func @pure_func(%arg0: i32, %arg1: !llvm.ptr) -> i32 attributes {pure_tessera_op = "tessera_pure_func(x, y:val=in)", tessera.arg_types = [unit, !llvm.struct<(f32)>]} {
  llvm.return %arg0 : i32
}

// CHECK: tessera.define @tessera_pure_func(%arg0: i32, %arg1: !llvm.ptr)
// CHECK-SAME: tessera.original_name = "pure_func"
// CHECK-SAME: argModes = [unit, {dir = #tessera.dir<in>, type = !llvm.struct<(f32)>}]
// CHECK-SAME: pure = true
// CHECK-NEXT: tessera.return %arg0 : i32

// -----

llvm.func @helper() attributes {tessera_op = "tessera_helper()"} {
  llvm.return
}

llvm.func @func_with_call() {
  llvm.call @helper() : () -> ()
  llvm.return
}

// CHECK: tessera.define @tessera_helper()
// CHECK-SAME: tessera.original_name = "helper"
// CHECK-SAME: argModes = []
// CHECK-SAME: pure = false
// CHECK-NEXT: tessera.return

// CHECK: llvm.func @func_with_call()
// CHECK-NEXT: tessera.call @tessera_helper()
// CHECK-NEXT: llvm.return

// -----

llvm.func @regular_function() {
  llvm.return
}

// CHECK: llvm.func @regular_function()
// CHECK-NEXT: llvm.return

// -----

llvm.func @func_with_indirect_call(%arg0: !llvm.ptr) {
  llvm.call %arg0() : !llvm.ptr, () -> ()
  llvm.return
}

// CHECK: llvm.func @func_with_indirect_call(%arg0: !llvm.ptr)
// CHECK-NEXT: llvm.call %arg0() : !llvm.ptr, () -> ()
// CHECK-NEXT: llvm.return

// -----


llvm.func @sret_func(%arg0: !llvm.ptr {llvm.sret = !llvm.struct<(f32, f32)>, llvm.align = 8 : i64, llvm.nonnull}, %arg1: !llvm.ptr {llvm.noundef, llvm.readonly}) attributes {pure_tessera_op = "tessera_sret_func(x:val=in)", tessera.arg_types = [!llvm.struct<(f32, f32)>]} {
  %0 = llvm.load %arg1 <alignment = 8> : !llvm.ptr -> f32
  llvm.store %0, %arg0 <alignment = 8> : f32, !llvm.ptr
  llvm.return
}

llvm.func @caller() {
  %0 = llvm.mlir.constant(1 : i32) : i32
  %1 = llvm.alloca %0 x !llvm.struct<(f32, f32)> {alignment = 8 : i64} : (i32) -> !llvm.ptr
  %2 = llvm.alloca %0 x !llvm.struct<(f32, f32)> {alignment = 8 : i64} : (i32) -> !llvm.ptr
  llvm.call @sret_func(%1, %2) : (!llvm.ptr {llvm.align = 8 : i64, llvm.nonnull, llvm.sret = !llvm.struct<(f32, f32)>}, !llvm.ptr {llvm.nonnull, llvm.noundef}) -> ()
  llvm.return
}

// CHECK: tessera.define @tessera_sret_func(%arg0: !llvm.ptr {llvm.align = 8 : i64, llvm.nonnull, llvm.sret = !llvm.struct<(f32, f32)>}, %arg1: !llvm.ptr {llvm.noundef, llvm.readonly})
// CHECK-SAME: tessera.original_name = "sret_func"
// CHECK-SAME: argModes = [{dir = #tessera.dir<in>, type = !llvm.struct<(f32, f32)>}]
// CHECK-SAME: pure = true
// CHECK-NEXT: %[[LOAD:.*]] = llvm.load %arg1 <alignment = 8> : !llvm.ptr -> f32
// CHECK-NEXT: llvm.store %[[LOAD]], %arg0 <alignment = 8> : f32, !llvm.ptr
// CHECK-NEXT: tessera.return

// CHECK: llvm.func @caller()
// CHECK-NEXT: %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[A1:.*]] = llvm.alloca %[[ONE]] x !llvm.struct<(f32, f32)> {alignment = 8 : i64} : (i32) -> !llvm.ptr
// CHECK-NEXT: %[[A2:.*]] = llvm.alloca %[[ONE]] x !llvm.struct<(f32, f32)> {alignment = 8 : i64} : (i32) -> !llvm.ptr
// CHECK-NEXT: %[[LOADED:.*]] = llvm.load %[[A2]] : !llvm.ptr -> !llvm.struct<(f32, f32)>
// CHECK-NEXT: %[[RES:.*]] = tessera.call @tessera_sret_func(%[[LOADED]])
// CHECK-SAME: arg_attrs = [{llvm.nonnull, llvm.noundef}]
// CHECK-SAME: (!llvm.struct<(f32, f32)>) -> !llvm.struct<(f32, f32)>
// CHECK-NEXT: llvm.store %[[RES]], %[[A1]] : !llvm.struct<(f32, f32)>, !llvm.ptr
// CHECK-NEXT: llvm.return

// -----


llvm.func @func_with_result_arg(%arg0: !llvm.ptr, %arg1: i32) -> i32 attributes {tessera_op = "tessera_func_with_result_arg(x:val=out, y)", tessera.arg_types = [i32, unit]} {
  llvm.store %arg1, %arg0 : i32, !llvm.ptr
  llvm.return %arg1 : i32
}

llvm.func @result_arg_func_caller() {
  %0 = llvm.mlir.constant(1 : i32) : i32
  %1 = llvm.alloca %0 x i32 : (i32) -> !llvm.ptr
  %2 = llvm.call @func_with_result_arg(%1, %0) : (!llvm.ptr, i32) -> i32
  %3 = llvm.load %1 : !llvm.ptr -> i32
  llvm.return
}

// CHECK: tessera.define @tessera_func_with_result_arg(%[[ARG0:.*]]: !llvm.ptr, %[[ARG1:.*]]: i32) -> i32
// CHECK-SAME: tessera.original_name = "func_with_result_arg"
// CHECK-SAME: argModes = [{dir = #tessera.dir<out>, type = i32}, unit]
// CHECK-SAME: pure = false
// CHECK-NEXT: llvm.store %[[ARG1]], %[[ARG0]] : i32, !llvm.ptr
// CHECK-NEXT: tessera.return %[[ARG1]] : i32

// CHECK: llvm.func @result_arg_func_caller() {
// CHECK-NEXT: %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[AL:.*]] = llvm.alloca %[[ONE]] x i32 : (i32) -> !llvm.ptr
// CHECK-NEXT: %[[RES:.*]]:2 = tessera.call @tessera_func_with_result_arg(%[[ONE]])
// CHECK-SAME: (i32) -> (i32, i32)
// CHECK-NEXT: llvm.store %[[RES]]#0, %[[AL]] : i32, !llvm.ptr
// CHECK-NEXT: llvm.return
// CHECK-NEXT: }

// -----

// An :val=inout argument, the counterpart to the :val=out case above. The
// callee reads the pointee before overwriting it, so unlike a pure output the
// argument keeps its tessera.call operand slot -- carrying the value loaded at
// the call site -- as well as contributing a trailing result. Dropping that
// operand would hand the callee uninitialized stack storage.


llvm.func @func_with_inout_arg(%arg0: !llvm.ptr, %arg1: i32) -> i32 attributes {tessera_op = "tessera_func_with_inout_arg(x:val=inout, y)", tessera.arg_types = [i32, unit]} {
  %0 = llvm.load %arg0 : !llvm.ptr -> i32
  %1 = llvm.add %0, %arg1 : i32
  llvm.store %1, %arg0 : i32, !llvm.ptr
  llvm.return %1 : i32
}

llvm.func @inout_arg_func_caller() {
  %0 = llvm.mlir.constant(1 : i32) : i32
  %1 = llvm.alloca %0 x i32 : (i32) -> !llvm.ptr
  %2 = llvm.call @func_with_inout_arg(%1, %0) : (!llvm.ptr, i32) -> i32
  llvm.return
}

// CHECK: tessera.define @tessera_func_with_inout_arg(%[[ARG0:.*]]: !llvm.ptr, %[[ARG1:.*]]: i32) -> i32
// CHECK-SAME: tessera.original_name = "func_with_inout_arg"
// CHECK-SAME: argModes = [{dir = #tessera.dir<inout>, type = i32}, unit]
// CHECK-SAME: pure = false
// CHECK-NEXT: %[[LOAD:.*]] = llvm.load %[[ARG0]] : !llvm.ptr -> i32
// CHECK-NEXT: %[[SUM:.*]] = llvm.add %[[LOAD]], %[[ARG1]] : i32
// CHECK-NEXT: llvm.store %[[SUM]], %[[ARG0]] : i32, !llvm.ptr
// CHECK-NEXT: tessera.return %[[SUM]] : i32

// The call keeps two operands, unlike the single-operand :val=out call above.
// CHECK: llvm.func @inout_arg_func_caller() {
// CHECK-NEXT: %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[AL:.*]] = llvm.alloca %[[ONE]] x i32 : (i32) -> !llvm.ptr
// CHECK-NEXT: %[[IN:.*]] = llvm.load %[[AL]] : !llvm.ptr -> i32
// CHECK-NEXT: %[[RES:.*]]:2 = tessera.call @tessera_func_with_inout_arg(%[[IN]], %[[ONE]])
// CHECK-SAME: (i32, i32) -> (i32, i32)
// CHECK-NEXT: llvm.store %[[RES]]#0, %[[AL]] : i32, !llvm.ptr
// CHECK-NEXT: llvm.return
// CHECK-NEXT: }

// -----

llvm.func @func_with_dev_args(%arg0: !llvm.ptr, %arg1: !llvm.ptr) -> !llvm.ptr attributes {tessera_op = "tessera_func_with_dev_args(x:dev=inout, y:dev=in)"} {
  llvm.return %arg0 : !llvm.ptr
}

// CHECK: tessera.define @tessera_func_with_dev_args(%arg0: !llvm.ptr, %arg1: !llvm.ptr)
// CHECK-SAME: tessera.original_name = "func_with_dev_args"
// CHECK-SAME: argModes = [unit, unit]
// CHECK-SAME: devModes = [#tessera.dir<inout>, #tessera.dir<in>]
// CHECK-SAME: pure = false
// CHECK-NEXT: tessera.return %arg0 : !llvm.ptr

// -----


llvm.func @func_with_val_and_dev_args(%arg0: !llvm.ptr, %arg1: i32, %arg2: !llvm.ptr) -> i32 attributes {tessera_op = "tessera_func_with_val_and_dev_args(x:val=out, y, z:dev=in)", tessera.arg_types = [i32, unit, unit]} {
  llvm.store %arg1, %arg0 : i32, !llvm.ptr
  llvm.return %arg1 : i32
}

llvm.func @val_and_dev_args_func_caller() {
  %0 = llvm.mlir.constant(1 : i32) : i32
  %1 = llvm.alloca %0 x i32 : (i32) -> !llvm.ptr
  %2 = llvm.alloca %0 x i32 : (i32) -> !llvm.ptr
  %3 = llvm.call @func_with_val_and_dev_args(%1, %0, %2) : (!llvm.ptr, i32, !llvm.ptr) -> i32
  %4 = llvm.load %1 : !llvm.ptr -> i32
  llvm.return
}

// CHECK: tessera.define @tessera_func_with_val_and_dev_args(%[[ARG0:.*]]: !llvm.ptr, %[[ARG1:.*]]: i32, %[[ARG2:.*]]: !llvm.ptr) -> i32
// CHECK-SAME: tessera.original_name = "func_with_val_and_dev_args"
// CHECK-SAME: argModes = [{dir = #tessera.dir<out>, type = i32}, unit, unit]
// CHECK-SAME: devModes = [unit, unit, #tessera.dir<in>]
// CHECK-SAME: pure = false
// CHECK-NEXT: llvm.store %[[ARG1]], %[[ARG0]] : i32, !llvm.ptr
// CHECK-NEXT: tessera.return %[[ARG1]] : i32

// CHECK: llvm.func @val_and_dev_args_func_caller() {
// CHECK-NEXT: %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[AL:.*]] = llvm.alloca %[[ONE]] x i32 : (i32) -> !llvm.ptr
// CHECK-NEXT: %[[AL2:.*]] = llvm.alloca %[[ONE]] x i32 : (i32) -> !llvm.ptr
// CHECK-NEXT: %[[RES:.*]]:2 = tessera.call @tessera_func_with_val_and_dev_args(%[[ONE]], %[[AL2]])
// CHECK-SAME: (i32, !llvm.ptr) -> (i32, i32)
// CHECK-NEXT: llvm.store %[[RES]]#0, %[[AL]] : i32, !llvm.ptr
// CHECK-NEXT: llvm.return
// CHECK-NEXT: }

// -----

llvm.func @shape_annotated() attributes {tessera_op = "tessera_shape_annotated()"} {
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %mat = llvm.alloca %c1 x i32 {tessera_shape = "2D_Mat,4,8"} : (i32) -> !llvm.ptr
  llvm.return
}

// CHECK: tessera.define @tessera_shape_annotated()
// CHECK-NEXT: %[[ONE:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-NEXT: %[[MAT:.*]] = llvm.alloca %[[ONE]] x i32 : (i32) -> !llvm.ptr
// CHECK-NEXT: %[[MEMREF:.*]] = builtin.unrealized_conversion_cast %[[MAT]] : !llvm.ptr to memref<?x?xi32>
// CHECK-NEXT: tessera.shape %[[MEMREF]] 2DMatrix [4, 8] : memref<?x?xi32>
// CHECK-NEXT: tessera.return

