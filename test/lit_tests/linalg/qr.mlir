// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s
// RUN: enzymexlamlir-opt --canonicalize --split-input-file --verify-diagnostics %s | FileCheck %s --check-prefix=CANON


// CHECK-LABEL: func.func @tall(
func.func @tall(%arg0: tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4x4xf32>, tensor<i32>) {
  // CHECK: enzymexla.linalg.qr %arg0 : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4x4xf32>, tensor<i32>)
  %0:3 = enzymexla.linalg.qr %arg0 : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<8x4xf32>, tensor<4x4xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @wide_batched(
func.func @wide_batched(%arg0: tensor<2x4x8xcomplex<f32>>) -> (tensor<2x4x4xcomplex<f32>>, tensor<2x4x8xcomplex<f32>>, tensor<2xi32>) {
  // CHECK: enzymexla.linalg.qr %arg0 : (tensor<2x4x8xcomplex<f32>>) -> (tensor<2x4x4xcomplex<f32>>, tensor<2x4x8xcomplex<f32>>, tensor<2xi32>)
  %0:3 = enzymexla.linalg.qr %arg0 : (tensor<2x4x8xcomplex<f32>>) -> (tensor<2x4x4xcomplex<f32>>, tensor<2x4x8xcomplex<f32>>, tensor<2xi32>)
  return %0#0, %0#1, %0#2 : tensor<2x4x4xcomplex<f32>>, tensor<2x4x8xcomplex<f32>>, tensor<2xi32>
}

// CHECK-LABEL: func.func @tall_full(
func.func @tall_full(%arg0: tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<8x4xf32>, tensor<i32>) {
  // CHECK: enzymexla.linalg.qr %arg0 <full = true{{.*}}> : (tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<8x4xf32>, tensor<i32>)
  %0:3 = enzymexla.linalg.qr %arg0 <{full = true}> : (tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<8x4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<8x8xf32>, tensor<8x4xf32>, tensor<i32>
}

// -----

func.func @invalid_r_shape(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `R` to have shape [..., min(m, n), n] and the element type of `input`}}
  %0:3 = enzymexla.linalg.qr %a : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<8x4xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_full_q_shape(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `Q` to have shape [..., m, m] and the element type of `input`}}
  %0:3 = enzymexla.linalg.qr %a <{full = true}> : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<8x4xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_full_r_shape(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `R` to have shape [..., m, n] and the element type of `input`}}
  %0:3 = enzymexla.linalg.qr %a <{full = true}> : (tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<4x4xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_info(%a: tensor<2x8x4xf32>) {
  // expected-error @+1 {{requires `info` to have the batch dimensions of `input`}}
  %0:3 = enzymexla.linalg.qr %a : (tensor<2x8x4xf32>) -> (tensor<2x8x4xf32>, tensor<2x4x4xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_q_shape(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `Q` to have shape [..., m, min(m, n)] and the element type of `input`}}
  %0:3 = enzymexla.linalg.qr %a : (tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<4x4xf32>, tensor<i32>)
  return
}

// -----

// CANON-LABEL: func.func @canonicalization_full_wide(
func.func @canonicalization_full_wide(%A: tensor<4x8xf32>) -> (tensor<4x4xf32>, tensor<4x8xf32>, tensor<i32>) {
  // CANON: enzymexla.linalg.qr %arg0 : (tensor<4x8xf32>) -> (tensor<4x4xf32>, tensor<4x8xf32>, tensor<i32>)
  %0:3 = enzymexla.linalg.qr %A <{full = true}> : (tensor<4x8xf32>) -> (tensor<4x4xf32>, tensor<4x8xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<4x4xf32>, tensor<4x8xf32>, tensor<i32>
}

// CANON-LABEL: func.func @canonicalization_full_tall(
func.func @canonicalization_full_tall(%A: tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<8x4xf32>, tensor<i32>) {
  // CANON: enzymexla.linalg.qr %arg0 <full = true{{.*}}> : (tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<8x4xf32>, tensor<i32>)
  %0:3 = enzymexla.linalg.qr %A <{full = true}> : (tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<8x4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<8x8xf32>, tensor<8x4xf32>, tensor<i32>
}

// CANON-LABEL: func.func @canonicalization_full_dynamic(
func.func @canonicalization_full_dynamic(%A: tensor<?x?xf32>) -> (tensor<?x?xf32>, tensor<?x?xf32>, tensor<i32>) {
  // CANON: enzymexla.linalg.qr %arg0 <full = true{{.*}}> : (tensor<?x?xf32>) -> (tensor<?x?xf32>, tensor<?x?xf32>, tensor<i32>)
  %0:3 = enzymexla.linalg.qr %A <{full = true}> : (tensor<?x?xf32>) -> (tensor<?x?xf32>, tensor<?x?xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2 : tensor<?x?xf32>, tensor<?x?xf32>, tensor<i32>
}
