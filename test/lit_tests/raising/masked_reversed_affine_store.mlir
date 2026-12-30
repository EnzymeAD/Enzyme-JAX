// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(raise-affine-to-stablehlo{prefer_while_raising=true},canonicalize,arith-raise{stablehlo=true})" --split-input-file %s | FileCheck %s

// Masked negative-stride affine.store with padding: `prev` sliced from the
// destination must be reversed into IV order before masking with `storeMask`,
// and the masked update reversed back into destination order right before
// dynamic_update_slice.
#set = affine_set<(d0) : (-d0 + 1 >= 0)>
module {
  func.func private @rev_store_1d(%arg0: memref<4xf64, 1>, %arg1: memref<4xf64, 1>) attributes {enzymexla.memory_effects = ["read", "write"]} {
    affine.parallel (%i) = (0) to (4) {
      affine.if #set(%i) {
        %v = affine.load %arg1[%i] : memref<4xf64, 1>
        affine.store %v, %arg0[%i] : memref<4xf64, 1>
      } else {
        %v = affine.load %arg1[-%i + 5] : memref<4xf64, 1>
        affine.store %v, %arg0[-%i + 5] : memref<4xf64, 1>
      }
    }
    return
  }
  func.func @main(%arg0: tensor<4xf64> {enzymexla.memory_effects = ["read", "write"], tf.aliasing_output = 0 : i32}, %arg1: tensor<4xf64> {enzymexla.memory_effects = ["read"]}) -> tensor<4xf64> {
    %0 = enzymexla.jit_call @rev_store_1d (%arg0, %arg1) <operand_layouts = [dense<[0]> : tensor<1xindex>, dense<[0]> : tensor<1xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>], xla_side_effect_free> : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xf64>
    return %0 : tensor<4xf64>
  }
}

// CHECK-LABEL: func.func private @rev_store_1d_raised(
// CHECK:         %[[NOT:.+]] = stablehlo.not %{{.+}} : tensor<4xi1>
// CHECK:         %[[LOAD_REV:.+]] = stablehlo.reverse %{{.+}}, dims = [0] : tensor<4xf64>
// CHECK:         %[[PAD:.+]] = stablehlo.pad %{{.+}}, %{{.+}}, low = [0], high = [2], interior = [0]
// CHECK:         %[[PREV:.+]] = stablehlo.slice %[[PAD]] [2:6] : (tensor<6xf64>) -> tensor<4xf64>
// CHECK:         %[[PREV_REV:.+]] = stablehlo.reverse %[[PREV]], dims = [0] : tensor<4xf64>
// CHECK:         %[[SEL:.+]] = stablehlo.select %[[NOT]], %[[LOAD_REV]], %[[PREV_REV]] : tensor<4xi1>, tensor<4xf64>
// CHECK:         %[[UPD_REV:.+]] = stablehlo.reverse %[[SEL]], dims = [0] : tensor<4xf64>
// CHECK:         stablehlo.dynamic_update_slice %[[PAD]], %[[UPD_REV]], %{{.+}} : (tensor<6xf64>, tensor<4xf64>, tensor<i64>) -> tensor<6xf64>

// -----

// 2D masked store with dim 0 reversed (`-%i + 3`), dim 1 non-reversed (`%j`),
// and mask depending on both IVs.
#set2d = affine_set<(d0, d1) : (d0 - 1 >= 0, d1 - 1 >= 0)>
module {
  func.func private @rev_store_2d(%arg0: memref<4x3xf64, 1>, %arg1: memref<4x3xf64, 1>) attributes {enzymexla.memory_effects = ["read", "write"]} {
    affine.parallel (%i, %j) = (0, 0) to (4, 3) {
      affine.if #set2d(%i, %j) {
        %v = affine.load %arg1[%i, %j] : memref<4x3xf64, 1>
        affine.store %v, %arg0[-%i + 3, %j] : memref<4x3xf64, 1>
      }
    }
    return
  }
  func.func @main(%arg0: tensor<4x3xf64> {enzymexla.memory_effects = ["read", "write"], tf.aliasing_output = 0 : i32}, %arg1: tensor<4x3xf64> {enzymexla.memory_effects = ["read"]}) -> tensor<4x3xf64> {
    %0 = enzymexla.jit_call @rev_store_2d (%arg0, %arg1) <operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>], xla_side_effect_free> : (tensor<4x3xf64>, tensor<4x3xf64>) -> tensor<4x3xf64>
    return %0 : tensor<4x3xf64>
  }
}

// CHECK-LABEL: func.func private @rev_store_2d_raised(
// CHECK:         %[[PREV_REV:.+]] = stablehlo.reverse %arg0, dims = [0] : tensor<4x3xf64>
// CHECK:         %[[SEL:.+]] = stablehlo.select %{{.+}}, %arg1, %[[PREV_REV]] : tensor<4x3xi1>, tensor<4x3xf64>
// CHECK:         %[[UPD_REV:.+]] = stablehlo.reverse %[[SEL]], dims = [0] : tensor<4x3xf64>
// CHECK:         stablehlo.dynamic_update_slice %arg0, %[[UPD_REV]], %{{.+}}, %{{.+}} : (tensor<4x3xf64>, tensor<4x3xf64>, tensor<i64>, tensor<i64>) -> tensor<4x3xf64>

// -----

// Masked store with a constant dim (dim 0 = 1) and reversed dim 1 (`-%i + 3`).
#set1d = affine_set<(d0) : (d0 - 2 >= 0)>
module {
  func.func private @rev_store_const_dim(%arg0: memref<2x4xf64, 1>, %arg1: memref<4xf64, 1>) attributes {enzymexla.memory_effects = ["read", "write"]} {
    affine.parallel (%i) = (0) to (4) {
      affine.if #set1d(%i) {
        %v = affine.load %arg1[%i] : memref<4xf64, 1>
        affine.store %v, %arg0[1, -%i + 3] : memref<2x4xf64, 1>
      }
    }
    return
  }
  func.func @main(%arg0: tensor<2x4xf64> {enzymexla.memory_effects = ["read", "write"], tf.aliasing_output = 0 : i32}, %arg1: tensor<4xf64> {enzymexla.memory_effects = ["read"]}) -> tensor<2x4xf64> {
    %0 = enzymexla.jit_call @rev_store_const_dim (%arg0, %arg1) <operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[0]> : tensor<1xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 0, operand_tuple_indices = []>], xla_side_effect_free> : (tensor<2x4xf64>, tensor<4xf64>) -> tensor<2x4xf64>
    return %0 : tensor<2x4xf64>
  }
}

// CHECK-LABEL: func.func private @rev_store_const_dim_raised(
// CHECK:         %[[PREV:.+]] = stablehlo.slice %arg0 [1:2, 0:4] : (tensor<2x4xf64>) -> tensor<1x4xf64>
// CHECK:         %[[PREV_REV:.+]] = stablehlo.reverse %[[PREV]], dims = [1] : tensor<1x4xf64>
// CHECK:         %[[PREV_1D:.+]] = stablehlo.reshape %[[PREV_REV]] : (tensor<1x4xf64>) -> tensor<4xf64>
// CHECK:         %[[SEL:.+]] = stablehlo.select %{{.+}}, %{{.+}}, %[[PREV_1D]] : tensor<4xi1>, tensor<4xf64>
// CHECK:         %[[BCAST:.+]] = stablehlo.broadcast_in_dim %[[SEL]], dims = [1] : (tensor<4xf64>) -> tensor<1x4xf64>
// CHECK:         %[[UPD_REV:.+]] = stablehlo.reverse %[[BCAST]], dims = [1] : tensor<1x4xf64>
// CHECK:         stablehlo.dynamic_update_slice %arg0, %[[UPD_REV]], %{{.+}}, %{{.+}} : (tensor<2x4xf64>, tensor<1x4xf64>, tensor<i64>, tensor<i64>) -> tensor<2x4xf64>
