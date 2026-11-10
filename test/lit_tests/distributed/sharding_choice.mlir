// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function=derive-operators %s | FileCheck %s --check-prefix=WRITE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function=derive-operators=false %s | FileCheck %s --check-prefix=OFF
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function="derive-operators dump-operation-axes" -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=AGREE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function=derive-operators --materialize-distributed-collectives=dump-operation-axes -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=AGREE
// RUN: enzymexlamlir-opt --insert-physical-mesh=$'configuration-string="distributed.PhysicalMesh @physical_mesh device_target \"cpu\" axes [!distributed.physical_comm_axis<2, 1>]"' --convert-main-to-distributed-function=derive-operators --materialize-distributed-collectives --canonicalize --cluster-distributed-kernels=dump-logical-axes -o /dev/null %s 2>&1 | FileCheck %s --check-prefix=CLUSTER

// The choice the axis analysis makes for an operator that goes through the
// derivation engine is recorded on it, and every later analysis build replays
// it instead of selecting again.
//
// The later builds must reproduce ConvertMain's split of the first fft's
// input, one group of three digits (2, 2, 2). A build that selected again, with
// Materialize's casts among the neighbours, would give three groups of one;
// the AGREE and CLUSTER checks below guard against that.

// Only the fft, which goes through the engine, carries the attribute; the add
// takes its base string and leaves none. With the option off nothing is
// recorded.
// WRITE: stablehlo.fft %{{.*}}, type = FFT, length = [8] {distributed.sharding_choice = #distributed.sharding_choice<axes = {{.*}}>
// WRITE: stablehlo.fft %{{.*}}, type = FFT, length = [4, 8] {distributed.sharding_choice = #distributed.sharding_choice<axes = {{.*}}>
// WRITE: stablehlo.add
// WRITE-NOT: sharding_choice
// WRITE: DistributedYield
// OFF-NOT: sharding_choice

// Each build's axes for the first fft agree: batch, an input of one local and
// two shardable digits in one group, an output of one local and one shardable
// digit, which the second fft takes as its input unchanged.
// AGREE: stablehlo.fft %{{.*}}, type = FFT, length = [8]{{.*}} : {{\[}}{{[^]]*}}{{\]}} {{\[}}{{[^]]*}}(unshardable), {{[^]]*}}, {{[^]]*}}{{\]}} {{\[}}[[LOCAL:[%a][0-9]+]](unshardable), [[SHARDED:[%a][0-9]+]]{{\]}}
// AGREE: stablehlo.fft %{{.*}}, type = FFT, length = [4, 8]{{.*}} : {{\[}}{{[^]]*}}{{\]}} {{\[}}[[LOCAL]](unshardable){{\]}} {{\[}}[[SHARDED]]{{\]}}

// The canonicalize before Cluster, as in the pipeline, makes Cluster build its
// own analysis instead of reusing Materialize's. Cluster prints the same split
// by extent: the input digits 2, 2, 2 are the
// AGREE line's three digits, and the output's 2 and 4 are its local and
// shardable digit, shared with the second fft.
// CLUSTER: op: {{.*}}stablehlo.fft{{.*}}length = [8]
// CLUSTER-NEXT: partitioning axes: {{.*}} {{\[}}{{a[0-9]+}}:2 {{a[0-9]+}}:2 {{a[0-9]+}}:2 ] {{\[}}[[OUT1:a[0-9]+]]:2 [[OUT2:a[0-9]+]]:4 ]
// CLUSTER: op: {{.*}}stablehlo.fft{{.*}}length = [4, 8]
// CLUSTER-NEXT: partitioning axes: {{.*}} {{\[}}[[OUT1]]:2 ] {{\[}}[[OUT2]]:4 ]
func.func @main(%a: tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>> {
  %0 = stablehlo.fft %a, type = FFT, length = [8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %1 = stablehlo.fft %0, type = FFT, length = [4, 8] : (tensor<4x8xcomplex<f32>>) -> tensor<4x8xcomplex<f32>>
  %2 = stablehlo.add %1, %1 : tensor<4x8xcomplex<f32>>
  return %2 : tensor<4x8xcomplex<f32>>
}
