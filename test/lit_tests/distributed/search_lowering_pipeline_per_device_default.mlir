// RUN: enzymexlamlir-opt %S/per_device_differential/local_digits_split_cheap_16dev.mlir.txt --distributed-search-lowering-pipeline --distributed-to-stablehlo 2>/dev/null | FileCheck %s --check-prefix=EXPORT
// RUN: enzymexlamlir-opt %S/per_device_differential/local_digits_split_cheap_16dev.mlir.txt --distributed-search-lowering-pipeline --dump-pass-pipeline -o /dev/null 2>&1 >/dev/null | FileCheck %s --check-prefix=PIPELINE

// The pipeline's default final lowering is the per-device pass.
//
// The fixture is a search winner with a strided kernel. Its export is the same
// through the kernel-level normalization chain, so the pass dump is what fails
// if the default changes. The export run shows the default lowers it end to end.

// EXPORT: stablehlo.all_to_all

// PIPELINE-NOT: canonicalize-sharded-factor-order
// PIPELINE-NOT: distributed-lower-kernels
// PIPELINE: distributed-per-device-lowering
// PIPELINE-NOT: canonicalize-sharded-factor-order
// PIPELINE-NOT: distributed-lower-kernels
// PIPELINE: distributed-make-replications-explicit
