// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=sum_to_conv(0);self_subtract_to_convolution_like(1);convert_simplify;reshape_op_canon" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s --check-prefix=DEFAULT
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=sum_to_conv(0,0);self_subtract_to_convolution_like(1,0);convert_simplify;reshape_op_canon" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s --check-prefix=DEFAULT
// RUN: enzymexlamlir-opt --enzyme-hlo-generate-td="patterns=sum_to_conv(0,1);self_subtract_to_convolution_like(1,1);convert_simplify;reshape_op_canon" --transform-interpreter --enzyme-hlo-remove-transform %s | FileCheck %s --check-prefix=HIGH
// RUN: enzymexlamlir-opt --pass-pipeline="builtin.module(enzyme-hlo-generate-td{patterns=sum_to_conv(0,2);self_subtract_to_convolution_like(1,2);convert_simplify;reshape_op_canon},transform-interpreter,enzyme-hlo-remove-transform)" %s | FileCheck %s --check-prefix=HIGHEST
// RUN: enzymexlamlir-opt --enzyme-hlo-opt="enable_convert_to_convolution=true" %s | FileCheck %s --check-prefix=OPT-DEFAULT
// RUN: enzymexlamlir-opt --enzyme-hlo-opt="enable_convert_to_convolution=true convolution_precision=2" %s | FileCheck %s --check-prefix=OPT-HIGHEST

func.func @sum_to_conv_fn(%arg0: tensor<1095xf32>) -> tensor<1092xf32> {
  %0 = stablehlo.slice %arg0 [0:1092] : (tensor<1095xf32>) -> tensor<1092xf32>
  %1 = stablehlo.slice %arg0 [1:1093] : (tensor<1095xf32>) -> tensor<1092xf32>
  %2 = stablehlo.slice %arg0 [2:1094] : (tensor<1095xf32>) -> tensor<1092xf32>
  %3 = stablehlo.add %0, %1 : tensor<1092xf32>
  %4 = stablehlo.subtract %3, %2 : tensor<1092xf32>
  return %4 : tensor<1092xf32>
}

// DEFAULT-LABEL: func.func @sum_to_conv_fn
// DEFAULT:       stablehlo.convolution
// DEFAULT-NOT:   precision_config

// HIGH-LABEL: func.func @sum_to_conv_fn
// HIGH:       stablehlo.convolution{{.*}}precision_config = [#stablehlo<precision HIGH>, #stablehlo<precision HIGH>]

// HIGHEST-LABEL: func.func @sum_to_conv_fn
// HIGHEST:       stablehlo.convolution{{.*}}precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]

func.func @self_sub_to_conv(%arg0: tensor<16xf32>) -> tensor<15xf32> {
  %0 = stablehlo.slice %arg0 [0:15] : (tensor<16xf32>) -> tensor<15xf32>
  %1 = stablehlo.slice %arg0 [1:16] : (tensor<16xf32>) -> tensor<15xf32>
  %2 = stablehlo.subtract %0, %1 : tensor<15xf32>
  return %2 : tensor<15xf32>
}

// DEFAULT-LABEL: func.func @self_sub_to_conv
// DEFAULT:       stablehlo.convolution
// DEFAULT-NOT:   precision_config

// HIGH-LABEL: func.func @self_sub_to_conv
// HIGH:       stablehlo.convolution{{.*}}precision_config = [#stablehlo<precision HIGH>, #stablehlo<precision HIGH>]

// HIGHEST-LABEL: func.func @self_sub_to_conv
// HIGHEST:       stablehlo.convolution{{.*}}precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]

// OPT-DEFAULT-LABEL: func.func @self_sub_to_conv
// OPT-DEFAULT:       stablehlo.convolution
// OPT-DEFAULT-NOT:   precision_config

// OPT-HIGHEST-LABEL: func.func @self_sub_to_conv
// OPT-HIGHEST:       stablehlo.convolution{{.*}}precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]
