// RUN: enzymexlamlir-opt %S/per_device_differential/tp_mlp_4dev.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=false" --distributed-to-stablehlo --cse --canonicalize -o %t.tp_mlp.old
// RUN: enzymexlamlir-opt %S/per_device_differential/tp_mlp_4dev.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=true" --distributed-to-stablehlo --cse --canonicalize -o %t.tp_mlp.new
// RUN: diff -u %t.tp_mlp.old %t.tp_mlp.new

// RUN: enzymexlamlir-opt %S/per_device_differential/local_digits_split_4dev.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=false" --distributed-to-stablehlo --cse --canonicalize -o %t.local_digits_split.old
// RUN: enzymexlamlir-opt %S/per_device_differential/local_digits_split_4dev.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=true" --distributed-to-stablehlo --cse --canonicalize -o %t.local_digits_split.new
// RUN: diff -u %t.local_digits_split.old %t.local_digits_split.new

// RUN: enzymexlamlir-opt %S/per_device_differential/local_digits_split_cheap_16dev.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=false" --distributed-to-stablehlo --cse --canonicalize -o %t.local_digits_split_cheap_16dev.old
// RUN: enzymexlamlir-opt %S/per_device_differential/local_digits_split_cheap_16dev.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=true" --distributed-to-stablehlo --cse --canonicalize -o %t.local_digits_split_cheap_16dev.new
// RUN: diff -u %t.local_digits_split_cheap_16dev.old %t.local_digits_split_cheap_16dev.new

// RUN: enzymexlamlir-opt %S/per_device_differential/strided_16dev.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=false" --distributed-to-stablehlo --cse --canonicalize -o %t.strided_16dev.old
// RUN: enzymexlamlir-opt %S/per_device_differential/strided_16dev.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=true" --distributed-to-stablehlo --cse --canonicalize -o %t.strided_16dev.new
// RUN: diff -u %t.strided_16dev.old %t.strided_16dev.new

// RUN: enzymexlamlir-opt %S/per_device_differential/constant_sharded_4dev.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=false" --distributed-to-stablehlo --cse --canonicalize -o %t.constant_sharded.old
// RUN: enzymexlamlir-opt %S/per_device_differential/constant_sharded_4dev.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=true" --distributed-to-stablehlo --cse --canonicalize -o %t.constant_sharded.new
// RUN: diff -u %t.constant_sharded.old %t.constant_sharded.new

// RUN: enzymexlamlir-opt %S/per_device_differential/softmax_both_4dev.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=false" --distributed-to-stablehlo --cse --canonicalize -o %t.softmax_both.old
// RUN: enzymexlamlir-opt %S/per_device_differential/softmax_both_4dev.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=true" --distributed-to-stablehlo --cse --canonicalize -o %t.softmax_both.new
// RUN: diff -u %t.softmax_both.old %t.softmax_both.new

// RUN: enzymexlamlir-opt %S/per_device_differential/search_logging_axis_tags.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=false" --distributed-to-stablehlo --cse --canonicalize -o %t.search_logging_axis_tags.old
// RUN: enzymexlamlir-opt %S/per_device_differential/search_logging_axis_tags.mlir.txt --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=true" --distributed-to-stablehlo --cse --canonicalize -o %t.search_logging_axis_tags.new
// RUN: diff -u %t.search_logging_axis_tags.old %t.search_logging_axis_tags.new

// The kernel fixtures have no distributed function to export, so they are
// compared as the pipeline leaves them, after the same cse and canonicalize.
// RUN: enzymexlamlir-opt %S/per_device_differential/op_assignments_kernels.mlir.txt --split-input-file --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=false" --cse --canonicalize -o %t.kernels.old
// RUN: enzymexlamlir-opt %S/per_device_differential/op_assignments_kernels.mlir.txt --split-input-file --distributed-search-lowering-pipeline="finalize-schedule=false per-device-lowering=true" --cse --canonicalize -o %t.kernels.new
// RUN: diff -u %t.kernels.old %t.kernels.new

// The per-device lowering must give the same per-device program as the
// kernel-level chain (canonicalize-sharded-factor-order,
// inline-device-local-axes, lower-kernels) on the search's own output. Both
// sides run the rest of the pipeline and the export, so the compared text is
// the exported StableHLO: no axis metadata remains in it, and dead axis ops,
// which the two lowerings leave differently, don't show. A difference means the
// two lowerings read a layout differently.
//
// - tp_mlp: two reductions over a device-local factor, which the per-device
//   lowering drops and the kernel-level chain turns into identity collectives
//   and drops later.
// - local_digits_split: an all-to-all.
// - local_digits_split_cheap_16dev: the same on 16 devices, where the kernel lists
//   device-local digits major to the physical ones (a strided layout) and its
//   reshape splits one.
// - strided_16dev: a strided entry argument, which the lowering re-lays out around
//   its cast and the export hoists into @main.
// - constant_sharded: a dense constant sliced per device.
// - search_logging_axis_tags: an all-reduce over a physical digit, and a
//   reduction over a device-local factor behind an identity cast.
// - softmax_both: reductions over a device-local factor, reductions over a mix
//   of physical and device-local factors (which reduce over the physical digits
//   alone), and a relayout.
// - op_assignments_kernels: the single_axis, two_axes and replication cases of
//   op_assignments_kernels.mlir. The others are left out because the two
//   lowerings can't be compared on them:
//   - held_local_held lists a device-local factor between physical ones: the
//     kernel-level chain fails the kernel verifier and the per-device lowering
//     rejects the layout by design;
//   - nested_region_op fails on both paths;
//   - unit_factor_of_another_mesh fails identically on both paths;
//   - unreduced reduces over a physical digit, which Shardy's lowering aborts
//     on in both paths;
//   - no_physical_factor asserts in InlineKernels on the kernel-level chain,
//     and fails the per-device lowering's lowered-body type check.
