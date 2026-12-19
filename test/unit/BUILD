load("@rules_cc//cc:cc_test.bzl", "cc_test")

package(
    default_visibility = ["//:__subpackages__"],
    features = ["layering_check"],
)

licenses(["notice"])

cc_test(
    name = "block_op_order_test",
    size = "small",
    srcs = ["BlockOpOrderTest.cpp"],
    deps = [
        "//src/enzyme_ad/jax:BlockOpOrder",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ControlFlowDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:TransformUtils",
    ],
)

cc_test(
    name = "utils_test",
    size = "small",
    srcs = ["UtilsTest.cpp"],
    deps = [
        "//src/enzyme_ad/jax:EnzymeXLADialect",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:ControlFlowDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Support",
        "@shardy//shardy/dialect/sdy/ir:dialect",
        "@stablehlo//:stablehlo_ops",
    ],
)

cc_test(
    name = "enzyme_xla_capi_test",
    size = "small",
    srcs = ["EnzymeXLACAPITest.cpp"],
    deps = [
        "//src/enzyme_ad/jax:CInterface",
        "//src/enzyme_ad/jax:TargetPolicy",
        "@com_google_googletest//:gtest_main",
    ],
)
