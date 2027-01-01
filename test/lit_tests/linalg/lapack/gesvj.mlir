// RUN: enzymexlamlir-opt --split-input-file --verify-diagnostics %s | FileCheck %s
// RUN: enzymexlamlir-opt --canonicalize --split-input-file --verify-diagnostics %s | FileCheck %s --check-prefix=CANON


// CHECK-LABEL: func.func @thin(
func.func @thin(%arg0: tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>) {
  // CHECK: enzymexla.lapack.gesvj %arg0 : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  %0:4 = enzymexla.lapack.gesvj %arg0 : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<8x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>
}

// CHECK-LABEL: func.func @full_batched(
func.func @full_batched(%arg0: tensor<2x8x4xcomplex<f32>>) -> (tensor<2x8x8xcomplex<f32>>, tensor<2x4xf32>, tensor<2x4x4xcomplex<f32>>, tensor<2xi32>) {
  // CHECK: enzymexla.lapack.gesvj %arg0 <full = true{{.*}}> : (tensor<2x8x4xcomplex<f32>>) -> (tensor<2x8x8xcomplex<f32>>, tensor<2x4xf32>, tensor<2x4x4xcomplex<f32>>, tensor<2xi32>)
  %0:4 = enzymexla.lapack.gesvj %arg0 <{full = true}> : (tensor<2x8x4xcomplex<f32>>) -> (tensor<2x8x8xcomplex<f32>>, tensor<2x4xf32>, tensor<2x4x4xcomplex<f32>>, tensor<2xi32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<2x8x8xcomplex<f32>>, tensor<2x4xf32>, tensor<2x4x4xcomplex<f32>>, tensor<2xi32>
}

// CHECK-LABEL: func.func @values_only_attr(
func.func @values_only_attr(%arg0: tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>) {
  // CHECK: enzymexla.lapack.gesvj %arg0 <compute_uv = false{{.*}}> : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  %0:4 = enzymexla.lapack.gesvj %arg0 <{compute_uv = false}> : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<8x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>
}

// -----


func.func @invalid_thin_u(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `U` to have shape [..., m, min(m, n)] and the element type of `input`}}
  %0:4 = enzymexla.lapack.gesvj %a : (tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_s(%a: tensor<8x4xf32>) {
  // expected-error @+1 {{requires `S` to have shape [..., min(m, n)] and the real element type of `input`}}
  %0:4 = enzymexla.lapack.gesvj %a : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<8xf32>, tensor<4x4xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_complex_s(%a: tensor<4x4xcomplex<f32>>) {
  // expected-error @+1 {{requires `S` to have shape [..., min(m, n)] and the real element type of `input`}}
  %0:4 = enzymexla.lapack.gesvj %a : (tensor<4x4xcomplex<f32>>) -> (tensor<4x4xcomplex<f32>>, tensor<4xf64>, tensor<4x4xcomplex<f32>>, tensor<i32>)
  return
}

// -----

func.func @invalid_full_vt(%a: tensor<4x8xf32>) {
  // expected-error @+1 {{requires `Vt` to have shape [..., n, n] and the element type of `input`}}
  %0:4 = enzymexla.lapack.gesvj %a <{full = true}> : (tensor<4x8xf32>) -> (tensor<4x4xf32>, tensor<4xf32>, tensor<4x8xf32>, tensor<i32>)
  return
}

// -----

func.func @invalid_info(%a: tensor<2x8x4xf32>) {
  // expected-error @+1 {{requires `info` to have the batch dimensions of `input`}}
  %0:4 = enzymexla.lapack.gesvj %a : (tensor<2x8x4xf32>) -> (tensor<2x8x4xf32>, tensor<2x4xf32>, tensor<2x4x4xf32>, tensor<i32>)
  return
}

// -----

// canonicalization

// CANON-LABEL: func.func @canonicalization_values_only(
func.func @canonicalization_values_only(%A: tensor<8x4xf32>) -> tensor<4xf32> {
  // CANON: enzymexla.lapack.gesvj {{.*}}compute_uv = false
  %0:4 = enzymexla.lapack.gesvj %A : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %0#1 : tensor<4xf32>
}

// CANON-LABEL: func.func @canonicalization_only_u_used(
func.func @canonicalization_only_u_used(%A: tensor<8x4xf32>) -> tensor<8x4xf32> {
  // CANON-NOT: compute_uv
  %0:4 = enzymexla.lapack.gesvj %A : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  // CANON: return
  return %0#0 : tensor<8x4xf32>
}

// CANON-LABEL: func.func @canonicalization_only_vt_used(
func.func @canonicalization_only_vt_used(%A: tensor<8x4xf32>) -> tensor<4x4xf32> {
  // CANON-NOT: compute_uv
  %0:4 = enzymexla.lapack.gesvj %A : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  // CANON: return
  return %0#2 : tensor<4x4xf32>
}

// CANON-LABEL: func.func @canonicalization_full_square(
func.func @canonicalization_full_square(%A: tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>) {
  // CANON: enzymexla.lapack.gesvj %arg0 : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  %0:4 = enzymexla.lapack.gesvj %A <{full = true}> : (tensor<4x4xf32>) -> (tensor<4x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<4x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>
}

// CANON-LABEL: func.func @canonicalization_full_tall(
func.func @canonicalization_full_tall(%A: tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>) {
  // CANON: enzymexla.lapack.gesvj %arg0 <full = true{{.*}}> : (tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  %0:4 = enzymexla.lapack.gesvj %A <{full = true}> : (tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<8x8xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>
}

// CANON-LABEL: func.func @canonicalization_full_dynamic(
func.func @canonicalization_full_dynamic(%A: tensor<?x?xf32>) -> (tensor<?x?xf32>, tensor<?xf32>, tensor<?x?xf32>, tensor<i32>) {
  // CANON: enzymexla.lapack.gesvj %arg0 <full = true{{.*}}> : (tensor<?x?xf32>) -> (tensor<?x?xf32>, tensor<?xf32>, tensor<?x?xf32>, tensor<i32>)
  %0:4 = enzymexla.lapack.gesvj %A <{full = true}> : (tensor<?x?xf32>) -> (tensor<?x?xf32>, tensor<?xf32>, tensor<?x?xf32>, tensor<i32>)
  return %0#0, %0#1, %0#2, %0#3 : tensor<?x?xf32>, tensor<?xf32>, tensor<?x?xf32>, tensor<i32>
}

// CANON-LABEL: func.func @canonicalization_full_unused_u(
func.func @canonicalization_full_unused_u(%A: tensor<8x4xf32>) -> tensor<4x4xf32> {
  // CANON: enzymexla.lapack.gesvj %arg0 : (tensor<8x4xf32>) -> (tensor<8x4xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  %0:4 = enzymexla.lapack.gesvj %A <{full = true}> : (tensor<8x4xf32>) -> (tensor<8x8xf32>, tensor<4xf32>, tensor<4x4xf32>, tensor<i32>)
  return %0#2 : tensor<4x4xf32>
}

// CANON-LABEL: func.func @canonicalization_full_unused_vt(
func.func @canonicalization_full_unused_vt(%A: tensor<4x8xf32>) -> tensor<4x4xf32> {
  // CANON: enzymexla.lapack.gesvj %arg0 : (tensor<4x8xf32>) -> (tensor<4x4xf32>, tensor<4xf32>, tensor<4x8xf32>, tensor<i32>)
  %0:4 = enzymexla.lapack.gesvj %A <{full = true}> : (tensor<4x8xf32>) -> (tensor<4x4xf32>, tensor<4xf32>, tensor<8x8xf32>, tensor<i32>)
  return %0#0 : tensor<4x4xf32>
}
