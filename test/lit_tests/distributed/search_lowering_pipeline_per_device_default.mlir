// RUN: enzymexlamlir-opt %S/per_device_differential/local_digits_split_cheap_16dev.mlir.txt --distributed-search-lowering-pipeline --distributed-to-stablehlo 2>/dev/null | FileCheck %s --check-prefix=EXPORT

// The pipeline's default final lowering handles a search winner with a strided
// kernel end to end: the all-to-all that moves the strided layout survives to
// the exported StableHLO.

// EXPORT: stablehlo.all_to_all
