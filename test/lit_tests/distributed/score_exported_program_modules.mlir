// RUN: rm -rf %t.pricing %t.text %t.text-offsets
// RUN: enzymexlamlir-opt --distributed-score-exported-program="report=/dev/null graph=%t.pricing.json modules=%t.pricing" %s -o /dev/null
// RUN: enzymexlamlir-opt --distributed-score-exported-program="report=/dev/null graph=%t.text.json modules=%t.text modules-key=text" %s -o /dev/null
// RUN: enzymexlamlir-opt --distributed-score-exported-program="report=/dev/null graph=%t.text-offsets.json modules=%t.text-offsets normalize-offsets=false" %s -o /dev/null
// RUN: ls %t.pricing | count 3
// RUN: ls %t.text | count 4
// RUN: ls %t.text-offsets | count 4
// RUN: cat %t.pricing.json | FileCheck %s --check-prefix=PRICING
// RUN: cat %t.text.json | FileCheck %s --check-prefix=TEXT
// RUN: cat %t.text-offsets.json | FileCheck %s --check-prefix=TEXT
// RUN: cat %t.pricing/manifest.jsonl | FileCheck %s --check-prefix=MANIFEST
// RUN: cat %t.pricing/*.mlir | FileCheck %s --check-prefix=SLICE
// RUN: cat %t.text/*.mlir | FileCheck %s --check-prefix=SLICES
// RUN: cat %t.pricing/*.mlir | FileCheck %s --check-prefix=RECEIVE
// RUN: cat %t.pricing/*.mlir | FileCheck %s --check-prefix=NONE
// RUN: not enzymexlamlir-opt --distributed-score-exported-program="report=/dev/null modules=%s/modules" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=DIRECTORY
// RUN: not enzymexlamlir-opt --distributed-score-exported-program="modules-key=exact" %s -o /dev/null 2>&1 | FileCheck %s --check-prefix=KEY

// distributed-score-exported-program's modules option writes one module per
// distinct region, as the scorer priced it, with a manifest. The program has
// three regions:
// - 0 and 1 slice %x at offsets 0 and 4 and scale the slice by a constant,
//   so they differ only in the slice's offset;
// - 2 receives both all-reduces through a schedule-wait barrier that starts
//   it, reads partition_id, holds a value in a second barrier, and passes a
//   token through.
// Module files are listed in no fixed order, so each check of their text
// starts from a signature only that module has.

// The pricing key merges regions 0 and 1 into one module, written as region
// 0's; the text key, and the pricing key without normalized offsets, keep
// them apart.
// PRICING:      "modules": [
// PRICING-NEXT: {"id":"[[SLICE_MODULE:[0-9a-f]+]]","key":"pricing",{{.*}}"regions":2,"representative":0,"text_hash":"{{[0-9a-f]+}}"}
// PRICING-NEXT: {"id":"[[RECEIVE_MODULE:[0-9a-f]+]]","key":"pricing",{{.*}}"regions":1,"representative":2,
// PRICING-NEXT: ],
// PRICING:      "kind":"compute",{{.*}}"module":"[[SLICE_MODULE]]",{{.*}}"region":0}
// PRICING:      "kind":"compute",{{.*}}"module":"[[SLICE_MODULE]]",{{.*}}"region":1}
// PRICING:      "kind":"compute",{{.*}}"module":"[[RECEIVE_MODULE]]",{{.*}}"region":2}
// TEXT:      "modules": [
// TEXT-NEXT: {"id":"{{[0-9a-f]+}}","key":"text",{{.*}}"regions":1,"representative":0,
// TEXT-NEXT: {"id":"{{[0-9a-f]+}}","key":"text",{{.*}}"regions":1,"representative":1,
// TEXT-NEXT: {"id":"{{[0-9a-f]+}}","key":"text",{{.*}}"regions":1,"representative":2,
// TEXT-NEXT: ],

// The manifest lists each module in the calibration harness's form, in the
// order of their representatives. Region 2's token counts toward neither its
// boundary bytes nor its element types.
// MANIFEST:      {"boundary_bytes":48,"bucket":5,"device_target":"cpu","element_types":["f32"],"key":"pricing","mesh":"mesh","module":"[[ID:[0-9a-f]+]]","op_class":"elementwise","path":"[[ID]].mlir","price_ns":{{.*}},"regions":2,"representative":0,"text_hash":"{{[0-9a-f]+}}"}
// MANIFEST-NEXT: {"boundary_bytes":52,"bucket":5,"device_target":"cpu","element_types":["f32","ui32"],{{.*}}"regions":1,"representative":2,

// Region 0's module: %x as its parameter, the constant cloned in, and the
// slice at region 0's offset. The text key also writes region 1's.
// SLICE:      func.func @kernel(%[[X:.*]]: tensor<8xf32>) -> tensor<4xf32> {
// SLICE:        stablehlo.constant {{.*}}dense<2.0
// SLICE:        stablehlo.slice %[[X]] [0:4]
// SLICE-NOT:  stablehlo.slice
// SLICES-DAG: stablehlo.slice %{{.*}} [0:4]
// SLICES-DAG: stablehlo.slice %{{.*}} [4:8]

// Region 2's module: both all-reduce results as parameters, then
// partition_id as the trailing scalar parameter. The schedule-wait barrier
// over the parameters is gone and they are read directly; the barrier inside
// the region stays. Each op carries the backend's latency.
// RECEIVE:      func.func @kernel(%[[R0:[^:]*]]: tensor<4xf32>, %[[R1:[^:]*]]: tensor<4xf32>, {{.*}}%[[ID:[^:]*]]: tensor<ui32>) -> ({{.*}}) {
// RECEIVE-NEXT:   stablehlo.add %[[R0]], %[[R1]] {distributed.latency =
// RECEIVE:        stablehlo.convert %[[ID]] {distributed.latency =
// RECEIVE:        stablehlo.optimization_barrier
// RECEIVE:        return

// No module holds a collective or a partition_id.
// NONE-NOT: all_reduce
// NONE-NOT: partition_id

// A module directory that can't be created is an error, and so is a key
// other than pricing or text.
// DIRECTORY: error: can't write the region modules to {{.*}}modules
// KEY: error: modules-key is pricing or text, not 'exact'
distributed.PhysicalMesh @mesh device_target "cpu" axes [!distributed.physical_comm_axis<2, 1>] {axis_bandwidths = [1.0e9], axis_latencies = [1.0e-6], launch_latency = 5.0e-6, device_flops = 1.0e9, device_mem_bandwidth = 1.0e9}

func.func @main(%x: tensor<8xf32>, %t: !stablehlo.token) -> (tensor<4xf32>, !stablehlo.token) {
  %c = stablehlo.constant dense<2.0> : tensor<4xf32>
  %low = stablehlo.slice %x [0:4] : (tensor<8xf32>) -> tensor<4xf32>
  %scaled_low = stablehlo.multiply %low, %c : tensor<4xf32>
  %r0 = "stablehlo.all_reduce"(%scaled_low) <{channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %high = stablehlo.slice %x [4:8] : (tensor<8xf32>) -> tensor<4xf32>
  %scaled_high = stablehlo.multiply %high, %c : tensor<4xf32>
  %r1 = "stablehlo.all_reduce"(%scaled_high) <{channel_handle = #stablehlo.channel_handle<handle = 2, type = 0>, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, use_global_device_ids}> ({
  ^bb0(%l: tensor<f32>, %m: tensor<f32>):
    %s = stablehlo.add %l, %m : tensor<f32>
    stablehlo.return %s : tensor<f32>
  }) : (tensor<4xf32>) -> tensor<4xf32>
  %received:2 = stablehlo.optimization_barrier {distributed.schedule_wait} %r0, %r1 : tensor<4xf32>, tensor<4xf32>
  %sum = stablehlo.add %received#0, %received#1 : tensor<4xf32>
  %id = stablehlo.partition_id : tensor<ui32>
  %id_float = stablehlo.convert %id : (tensor<ui32>) -> tensor<f32>
  %offset = stablehlo.broadcast_in_dim %id_float, dims = [] : (tensor<f32>) -> tensor<4xf32>
  %shifted = stablehlo.add %sum, %offset : tensor<4xf32>
  %held = stablehlo.optimization_barrier %shifted : tensor<4xf32>
  %out = stablehlo.exponential %held : tensor<4xf32>
  %t_after = stablehlo.after_all %t : !stablehlo.token
  return %out, %t_after : tensor<4xf32>, !stablehlo.token
}
