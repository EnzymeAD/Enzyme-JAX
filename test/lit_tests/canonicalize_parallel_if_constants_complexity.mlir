// RUN: enzymexlamlir-opt %s --pass-pipeline="builtin.module(canonicalize-parallel{parallel=false})" | FileCheck %s

// A 30-level scf.if diamond DAG where each level yields the previous level's
// result in both arms. Without visited-set deduplication and a node cap,
// isBranchedChoiceOfConstants would perform exponential 2^30 traversal.

// CHECK-LABEL: func.func @diamond_if_dag
// CHECK: scf.if
func.func @diamond_if_dag(%c: i1) -> index {
  %c0 = arith.constant 0 : i64
  %c1 = arith.constant 1 : i64
  %v0 = scf.if %c -> i64 { scf.yield %c0 : i64 } else { scf.yield %c1 : i64 }
  %v1 = scf.if %c -> i64 { scf.yield %v0 : i64 } else { scf.yield %v0 : i64 }
  %v2 = scf.if %c -> i64 { scf.yield %v1 : i64 } else { scf.yield %v1 : i64 }
  %v3 = scf.if %c -> i64 { scf.yield %v2 : i64 } else { scf.yield %v2 : i64 }
  %v4 = scf.if %c -> i64 { scf.yield %v3 : i64 } else { scf.yield %v3 : i64 }
  %v5 = scf.if %c -> i64 { scf.yield %v4 : i64 } else { scf.yield %v4 : i64 }
  %v6 = scf.if %c -> i64 { scf.yield %v5 : i64 } else { scf.yield %v5 : i64 }
  %v7 = scf.if %c -> i64 { scf.yield %v6 : i64 } else { scf.yield %v6 : i64 }
  %v8 = scf.if %c -> i64 { scf.yield %v7 : i64 } else { scf.yield %v7 : i64 }
  %v9 = scf.if %c -> i64 { scf.yield %v8 : i64 } else { scf.yield %v8 : i64 }
  %v10 = scf.if %c -> i64 { scf.yield %v9 : i64 } else { scf.yield %v9 : i64 }
  %v11 = scf.if %c -> i64 { scf.yield %v10 : i64 } else { scf.yield %v10 : i64 }
  %v12 = scf.if %c -> i64 { scf.yield %v11 : i64 } else { scf.yield %v11 : i64 }
  %v13 = scf.if %c -> i64 { scf.yield %v12 : i64 } else { scf.yield %v12 : i64 }
  %v14 = scf.if %c -> i64 { scf.yield %v13 : i64 } else { scf.yield %v13 : i64 }
  %v15 = scf.if %c -> i64 { scf.yield %v14 : i64 } else { scf.yield %v14 : i64 }
  %v16 = scf.if %c -> i64 { scf.yield %v15 : i64 } else { scf.yield %v15 : i64 }
  %v17 = scf.if %c -> i64 { scf.yield %v16 : i64 } else { scf.yield %v16 : i64 }
  %v18 = scf.if %c -> i64 { scf.yield %v17 : i64 } else { scf.yield %v17 : i64 }
  %v19 = scf.if %c -> i64 { scf.yield %v18 : i64 } else { scf.yield %v18 : i64 }
  %v20 = scf.if %c -> i64 { scf.yield %v19 : i64 } else { scf.yield %v19 : i64 }
  %v21 = scf.if %c -> i64 { scf.yield %v20 : i64 } else { scf.yield %v20 : i64 }
  %v22 = scf.if %c -> i64 { scf.yield %v21 : i64 } else { scf.yield %v21 : i64 }
  %v23 = scf.if %c -> i64 { scf.yield %v22 : i64 } else { scf.yield %v22 : i64 }
  %v24 = scf.if %c -> i64 { scf.yield %v23 : i64 } else { scf.yield %v23 : i64 }
  %v25 = scf.if %c -> i64 { scf.yield %v24 : i64 } else { scf.yield %v24 : i64 }
  %v26 = scf.if %c -> i64 { scf.yield %v25 : i64 } else { scf.yield %v25 : i64 }
  %v27 = scf.if %c -> i64 { scf.yield %v26 : i64 } else { scf.yield %v26 : i64 }
  %v28 = scf.if %c -> i64 { scf.yield %v27 : i64 } else { scf.yield %v27 : i64 }
  %v29 = scf.if %c -> i64 { scf.yield %v28 : i64 } else { scf.yield %v28 : i64 }
  %i = arith.index_cast %v29 : i64 to index
  return %i : index
}
