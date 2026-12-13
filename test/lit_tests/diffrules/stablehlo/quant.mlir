// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=qdq_roundtrip outfn= retTys=enzyme_dup argTys=enzyme_dup mode=ForwardMode" --arith-raise --canonicalize --cse --enzyme-hlo-opt | FileCheck %s --check-prefix=FORWARD-QDQ
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=qdq_roundtrip outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --arith-raise --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --cse --enzyme-hlo-opt | FileCheck %s --check-prefix=REVERSE-QDQ
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=quant_weight_matmul outfn= retTys=enzyme_dup argTys=enzyme_dup,enzyme_const mode=ForwardMode" --arith-raise --canonicalize --cse --enzyme-hlo-opt | FileCheck %s --check-prefix=FORWARD-MATMUL
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=quant_weight_matmul outfn= retTys=enzyme_active argTys=enzyme_active,enzyme_const mode=ReverseModeCombined" --arith-raise --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --cse --enzyme-hlo-opt | FileCheck %s --check-prefix=REVERSE-MATMUL
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=ste_fake_quant outfn= retTys=enzyme_dup argTys=enzyme_dup mode=ForwardMode" --arith-raise --canonicalize --cse --enzyme-hlo-opt | FileCheck %s --check-prefix=FORWARD-STE
// RUN: enzymexlamlir-opt %s --enzyme-wrap="infn=ste_fake_quant outfn= retTys=enzyme_active argTys=enzyme_active mode=ReverseModeCombined" --arith-raise --canonicalize --remove-unnecessary-enzyme-ops --arith-raise --cse --enzyme-hlo-opt | FileCheck %s --check-prefix=REVERSE-STE

// (a) uniform_quantize + uniform_dequantize are piecewise constant (inactive),
// so differentiation returns zero cleanly.
func.func @qdq_roundtrip(%x: tensor<2xf32>) -> tensor<2xf32> {
  %c2 = stablehlo.constant dense<2.0> : tensor<2xf32>
  %q = stablehlo.uniform_quantize %x : (tensor<2xf32>) -> tensor<2x!quant.uniform<i8:f32, 2.500000e-01:3>>
  %f = stablehlo.uniform_dequantize %q : (tensor<2x!quant.uniform<i8:f32, 2.500000e-01:3>>) -> tensor<2xf32>
  %r = stablehlo.multiply %f, %c2 : tensor<2xf32>
  return %r : tensor<2xf32>
}

// FORWARD-QDQ:      func.func @qdq_roundtrip(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>, tensor<2xf32>) {
// FORWARD-QDQ-DAG:    %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// FORWARD-QDQ-DAG:    %[[TWO:.+]] = stablehlo.constant dense<2.000000e+00> : tensor<2xf32>
// FORWARD-QDQ-DAG:    %[[Q:.+]] = stablehlo.uniform_quantize %arg0 : (tensor<2xf32>) -> tensor<2x!quant.uniform<i8:f32, 2.500000e-01:3>>
// FORWARD-QDQ-DAG:    %[[F:.+]] = stablehlo.uniform_dequantize %[[Q]] : (tensor<2x!quant.uniform<i8:f32, 2.500000e-01:3>>) -> tensor<2xf32>
// FORWARD-QDQ:        %[[R:.+]] = stablehlo.multiply %[[F]], %[[TWO]] : tensor<2xf32>
// FORWARD-QDQ:        return %[[R]], %[[ZERO]] : tensor<2xf32>, tensor<2xf32>

// REVERSE-QDQ:      func.func @qdq_roundtrip(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> tensor<2xf32> {
// REVERSE-QDQ:        %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<2xf32>
// REVERSE-QDQ:        return %[[ZERO]] : tensor<2xf32>

// (b) Quantized weight (uniform_dequantize -> dot_general) differentiating w.r.t. float input x.
func.func @quant_weight_matmul(
    %x: tensor<4x8xf32>,
    %w_q: tensor<8x16x!quant.uniform<i8:f32, 2.000000e-01:0>>) -> tensor<4x16xf32> {
  %w = stablehlo.uniform_dequantize %w_q : (tensor<8x16x!quant.uniform<i8:f32, 2.000000e-01:0>>) -> tensor<8x16xf32>
  %y = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
  return %y : tensor<4x16xf32>
}

// FORWARD-MATMUL:   func.func @quant_weight_matmul(%arg0: tensor<4x8xf32>, %arg1: tensor<4x8xf32>, %arg2: tensor<8x16x!quant.uniform<i8:f32, 2.000000e-01>>) -> (tensor<4x16xf32>, tensor<4x16xf32>) {
// FORWARD-MATMUL:     %[[W:.+]] = stablehlo.uniform_dequantize %arg2 : (tensor<8x16x!quant.uniform<i8:f32, 2.000000e-01>>) -> tensor<8x16xf32>
// FORWARD-MATMUL-DAG: %[[DY:.+]] = stablehlo.dot_general %arg1, %[[W]], contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
// FORWARD-MATMUL-DAG: %[[Y:.+]] = stablehlo.dot_general %arg0, %[[W]], contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
// FORWARD-MATMUL:     return %[[Y]], %[[DY]] : tensor<4x16xf32>, tensor<4x16xf32>

// REVERSE-MATMUL:   func.func @quant_weight_matmul(%arg0: tensor<4x8xf32>, %arg1: tensor<8x16x!quant.uniform<i8:f32, 2.000000e-01>>, %arg2: tensor<4x16xf32>) -> tensor<4x8xf32> {
// REVERSE-MATMUL:     %[[W:.+]] = stablehlo.uniform_dequantize %arg1 : (tensor<8x16x!quant.uniform<i8:f32, 2.000000e-01>>) -> tensor<8x16xf32>
// REVERSE-MATMUL:     %[[DX:.+]] = stablehlo.dot_general %arg2, %[[W]], contracting_dims = [1] x [1] : (tensor<4x16xf32>, tensor<8x16xf32>) -> tensor<4x8xf32>
// REVERSE-MATMUL:     return %[[DX]] : tensor<4x8xf32>

// (c) Clipped STE fake-quantization: x_q is inactive so gradient flows cleanly through clamp.
func.func @ste_fake_quant(%x: tensor<4xf32>) -> tensor<4xf32> {
  %lo = stablehlo.constant dense<-1.0> : tensor<4xf32>
  %hi = stablehlo.constant dense<1.0> : tensor<4xf32>
  %x_c = stablehlo.clamp %lo, %x, %hi : tensor<4xf32>
  %q = stablehlo.uniform_quantize %x_c : (tensor<4xf32>) -> tensor<4x!quant.uniform<i8:f32, 7.812500e-03:0>>
  %x_q = stablehlo.uniform_dequantize %q : (tensor<4x!quant.uniform<i8:f32, 7.812500e-03:0>>) -> tensor<4xf32>
  %y = stablehlo.add %x_c, %x_q : tensor<4xf32>
  return %y : tensor<4xf32>
}

// FORWARD-STE:      func.func @ste_fake_quant(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
// FORWARD-STE-DAG:    %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<4xf32>
// FORWARD-STE-DAG:    %[[LO:.+]] = stablehlo.constant {{.*}}dense<-1.000000e+00> : tensor<4xf32>
// FORWARD-STE-DAG:    %[[HI:.+]] = stablehlo.constant dense<1.000000e+00> : tensor<4xf32>
// FORWARD-STE:        %[[MAX:.+]] = stablehlo.maximum %arg0, %[[LO]]
// FORWARD-STE:        %[[GT:.+]] = stablehlo.compare GT, %[[MAX]], %[[HI]] : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// FORWARD-STE:        %[[LT:.+]] = stablehlo.compare LT, %arg0, %[[LO]] : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// FORWARD-STE:        %[[OOB:.+]] = stablehlo.or %[[GT]], %[[LT]] : tensor<4xi1>
// FORWARD-STE:        %[[DY:.+]] = stablehlo.select %[[OOB]], %[[ZERO]], %arg1 : tensor<4xi1>, tensor<4xf32>
// FORWARD-STE:        %[[XC:.+]] = stablehlo.clamp %[[LO]], %arg0, %[[HI]] : tensor<4xf32>
// FORWARD-STE:        %[[Q:.+]] = stablehlo.uniform_quantize %[[XC]]
// FORWARD-STE:        %[[XQ:.+]] = stablehlo.uniform_dequantize %[[Q]]
// FORWARD-STE:        %[[Y:.+]] = stablehlo.add %[[XC]], %[[XQ]] : tensor<4xf32>
// FORWARD-STE:        return %[[Y]], %[[DY]] : tensor<4xf32>, tensor<4xf32>

// REVERSE-STE:      func.func @ste_fake_quant(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>) -> tensor<4xf32> {
// REVERSE-STE-DAG:    %[[HI:.+]] = stablehlo.constant dense<1.000000e+00> : tensor<4xf32>
// REVERSE-STE-DAG:    %[[LO:.+]] = stablehlo.constant dense<-1.000000e+00> : tensor<4xf32>
// REVERSE-STE-DAG:    %[[ZERO:.+]] = stablehlo.constant dense<0.000000e+00> : tensor<4xf32>
// REVERSE-STE-DAG:    %[[LT:.+]] = stablehlo.compare LT, %arg0, %[[LO]] : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// REVERSE-STE-DAG:    %[[GT:.+]] = stablehlo.compare GT, %arg0, %[[HI]] : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xi1>
// REVERSE-STE:        %[[OOB:.+]] = stablehlo.or %[[LT]], %[[GT]] : tensor<4xi1>
// REVERSE-STE:        %[[DX:.+]] = stablehlo.select %[[OOB]], %[[ZERO]], %arg1 : tensor<4xi1>, tensor<4xf32>
// REVERSE-STE:        return %[[DX]] : tensor<4xf32>
