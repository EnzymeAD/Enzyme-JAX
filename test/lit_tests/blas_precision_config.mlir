// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=dot_general_to_syrk;dot_general_to_symm;transpose_syrk_to_syrk;fuse_mul_into_syrk;fuse_add_into_syrk;fuse_mul_into_symm;fuse_add_into_symm},transform-interpreter,enzyme-hlo-remove-transform,enzyme-hlo-opt)" %s | FileCheck %s --check-prefix=RAISE
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=dot_general_to_syrk;dot_general_to_symm;transpose_syrk_to_syrk;fuse_mul_into_syrk;fuse_add_into_syrk;fuse_mul_into_symm;fuse_add_into_symm},transform-interpreter,enzyme-hlo-remove-transform,lower-enzymexla-blas{backend=tpu})" %s | FileCheck %s --check-prefix=LOWER
// RUN: enzymexlamlir-opt --lower-enzymexla-blas="backend=tpu dot_general_precision=2" %s | FileCheck %s --check-prefix=PASSOPT

func.func @syrk_preserves_precision(%arg0: tensor<64x32xf32>) -> tensor<64x64xf32> {
  %cst = stablehlo.constant dense<5.000000e-01> : tensor<64x64xf32>
  %cst_1 = stablehlo.constant dense<3.000000e+00> : tensor<64x64xf32>
  %0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<64x32xf32>) -> tensor<32x64xf32>
  %1 = stablehlo.dot_general %0, %0, contracting_dims = [0] x [0], precision = [HIGHEST, HIGHEST] : (tensor<32x64xf32>, tensor<32x64xf32>) -> tensor<64x64xf32>
  %2 = stablehlo.multiply %1, %cst : tensor<64x64xf32>
  %3 = stablehlo.add %2, %cst_1 : tensor<64x64xf32>
  return %3 : tensor<64x64xf32>
}

// RAISE-LABEL: func.func @syrk_preserves_precision
// RAISE:         enzymexla.blas.syrk {{.*}}precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]

// LOWER-LABEL: func.func @syrk_preserves_precision
// LOWER:         stablehlo.dot_general {{.*}}precision = [HIGHEST, HIGHEST]

func.func @symm_preserves_precision(%arg0: tensor<5x4xf32>, %arg1: tensor<5x4xf32>) -> tensor<5x4xf32> {
  %cst = stablehlo.constant dense<2.000000e+00> : tensor<5x4xf32>
  %sym = stablehlo.dot_general %arg0, %arg0, contracting_dims = [0] x [0], precision = [HIGH, HIGH] : (tensor<5x4xf32>, tensor<5x4xf32>) -> tensor<4x4xf32>
  %prod = stablehlo.dot_general %arg1, %sym, contracting_dims = [1] x [1], precision = [HIGH, HIGHEST] : (tensor<5x4xf32>, tensor<4x4xf32>) -> tensor<5x4xf32>
  %scaled = stablehlo.multiply %prod, %cst : tensor<5x4xf32>
  return %scaled : tensor<5x4xf32>
}

// RAISE-LABEL: func.func @symm_preserves_precision
// RAISE:         enzymexla.blas.syrk {{.*}}precision_config = [#stablehlo<precision HIGH>, #stablehlo<precision HIGH>]
// RAISE:         enzymexla.blas.symm {{.*}}precision_config = [#stablehlo<precision HIGH>, #stablehlo<precision HIGHEST>]

// LOWER-LABEL: func.func @symm_preserves_precision
// LOWER:         stablehlo.dot_general {{.*}}precision = [HIGH, HIGH]
// LOWER:         stablehlo.dot_general {{.*}}precision = [HIGH, HIGHEST]

func.func @syrk_skips_algorithm(%arg0: tensor<64x32xf32>) -> tensor<64x64xf32> {
  %0 = stablehlo.dot_general %arg0, %arg0, contracting_dims = [1] x [1], algorithm = <lhs_precision_type = f32, rhs_precision_type = f32, accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1, num_primitive_operations = 1, allow_imprecise_accumulation = false> : (tensor<64x32xf32>, tensor<64x32xf32>) -> tensor<64x64xf32>
  return %0 : tensor<64x64xf32>
}

// RAISE-LABEL: func.func @syrk_skips_algorithm
// RAISE-NEXT:    stablehlo.dot_general %arg0, %arg0, contracting_dims = [1] x [1], algorithm =
// RAISE-NOT:     enzymexla.blas.syrk

func.func @gemm_lowering_precision(%a: tensor<4x8xf32>, %b: tensor<8x16xf32>, %c: tensor<4x16xf32>) -> (tensor<4x16xf32>, tensor<4x16xf32>) {
  %alpha = stablehlo.constant dense<1.0> : tensor<f32>
  %beta = stablehlo.constant dense<0.0> : tensor<f32>
  %0 = enzymexla.blas.gemm %alpha, %a, %b, %beta, %c : (tensor<f32>, tensor<4x8xf32>, tensor<8x16xf32>, tensor<f32>, tensor<4x16xf32>) -> tensor<4x16xf32>
  %1 = enzymexla.blas.gemm %alpha, %a, %b, %beta, %c <{precision_config = [#stablehlo<precision HIGH>, #stablehlo<precision HIGH>]}> : (tensor<f32>, tensor<4x8xf32>, tensor<8x16xf32>, tensor<f32>, tensor<4x16xf32>) -> tensor<4x16xf32>
  return %0, %1 : tensor<4x16xf32>, tensor<4x16xf32>
}

// LOWER-LABEL: func.func @gemm_lowering_precision
// LOWER:         stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
// LOWER:         stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [HIGH, HIGH] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>

// PASSOPT-LABEL: func.func @gemm_lowering_precision
// PASSOPT:         stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [HIGHEST, HIGHEST] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
// PASSOPT:         stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0], precision = [HIGH, HIGH] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
