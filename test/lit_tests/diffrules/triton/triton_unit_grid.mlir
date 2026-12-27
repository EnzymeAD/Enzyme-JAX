// REQUIRES: triton
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=unit gradient-args=0 gradient-grid=1,4,1" | FileCheck %s --check-prefix=XZ
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=unit gradient-args=0 gradient-grid=8,1,2" | FileCheck %s --check-prefix=Y
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=unit gradient-args=0 gradient-grid=1,1,1" | FileCheck %s --check-prefix=ALL --implicit-check-not=tt.get
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=unit gradient-args=0 gradient-grid=2,4,8" | FileCheck %s --check-prefix=KEEP
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=unit zeroed-args=0 row-width=96 column-tiles=1" | FileCheck %s --check-prefix=Y
// RUN: enzymexlamlir-opt %s --enzyme-triton-opt="function=unit" | FileCheck %s --check-prefix=KEEP
// RUN: cat %s > %t
// RUN: sed 's/@unit(/@other(/g' %s >> %t
// RUN: cat %t | enzymexlamlir-opt --enzyme-triton-opt="function=unit gradient-args=0 gradient-grid=1,1,1" | FileCheck %s --check-prefix=SCOPE

// SCOPE-LABEL: tt.func @unit(
// SCOPE-NOT: tt.get
// SCOPE-LABEL: tt.func @other(
// SCOPE-COUNT-3: tt.get_program_id
// SCOPE-COUNT-3: tt.get_num_programs

// A bound larger than one need not be the exact number of programs.
// XZ-LABEL: tt.func @unit(
// XZ-DAG: %[[ZERO:.*]] = arith.constant 0 : i32
// XZ-DAG: %[[ONE:.*]] = arith.constant 1 : i32
// XZ-DAG: %[[ID:.*]] = tt.get_program_id y
// XZ-DAG: %[[N:.*]] = tt.get_num_programs y
// XZ: tt.return %[[ZERO]], %[[ID]], %[[ZERO]], %[[ONE]], %[[N]], %[[ONE]]
// Y-LABEL: tt.func @unit(
// Y-DAG: %[[ZERO:.*]] = arith.constant 0 : i32
// Y-DAG: %[[ONE:.*]] = arith.constant 1 : i32
// Y-DAG: %[[X:.*]] = tt.get_program_id x
// Y-DAG: %[[Z:.*]] = tt.get_program_id z
// Y-DAG: %[[NX:.*]] = tt.get_num_programs x
// Y-DAG: %[[NZ:.*]] = tt.get_num_programs z
// Y: tt.return %[[X]], %[[ZERO]], %[[Z]], %[[NX]], %[[ONE]], %[[NZ]]
// ALL-LABEL: tt.func @unit(
// ALL-DAG: %[[ZERO:.*]] = arith.constant 0 : i32
// ALL-DAG: %[[ONE:.*]] = arith.constant 1 : i32
// ALL: tt.return %[[ZERO]], %[[ZERO]], %[[ZERO]], %[[ONE]], %[[ONE]], %[[ONE]]
// KEEP-LABEL: tt.func @unit(
// KEEP-COUNT-3: tt.get_program_id
// KEEP-COUNT-3: tt.get_num_programs
tt.func @unit(%unused: !tt.ptr<f32>) -> (i32, i32, i32, i32, i32, i32) {
  %x = tt.get_program_id x : i32
  %y = tt.get_program_id y : i32
  %z = tt.get_program_id z : i32
  %nx = tt.get_num_programs x : i32
  %ny = tt.get_num_programs y : i32
  %nz = tt.get_num_programs z : i32
  tt.return %x, %y, %z, %nx, %ny, %nz : i32, i32, i32, i32, i32, i32
}
