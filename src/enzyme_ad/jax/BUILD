load("@bazel_skylib//rules:common_settings.bzl", "bool_flag")
load("@jax//jaxlib:symlink_files.bzl", "symlink_inputs")
load("@llvm-project//mlir:tblgen.bzl", "gentbl_cc_library", "td_library")
load("@local_config_cuda//cuda:build_defs.bzl", "if_cuda")
load("@local_config_rocm//rocm:build_defs.bzl", "if_rocm")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@rules_python//python:py_library.bzl", "py_library")
load("@xla//xla/tsl:tsl.bzl", pybind_extension = "tsl_pybind_extension_opensource")

package(
    default_visibility = ["//:__subpackages__"],
    features = ["layering_check"],
)

exports_files([
    "enzymexlamlir-opt.cpp",
    "raise.h",
    "raise.cpp",
    "RegistryUtils.cpp",
] + glob([
    "xla_ffi/**/*.cc",
]))

licenses(["notice"])

# Optional cost backends, each a library under
# Dialect/Distributed/CostBackends/<Name>/ that registers itself when linked.
# A flag per backend links it into enzymexlamlir-opt (//:enzymexlamlir-opt)
# and enables its lit feature (//test:lit_site_cfg_py), e.g.
# --//src/enzyme_ad/jax:cost_backend_echo.
bool_flag(
    name = "cost_backend_echo",
    build_setting_default = False,
)

config_setting(
    name = "cost_backend_echo_enabled",
    flag_values = {":cost_backend_echo": "True"},
)

# XLA's GPU compiler as a cost backend, "xla_gpu". It needs a CUDA-configured
# build: --config=cuda_cost_backend sets this flag with the CUDA settings.
bool_flag(
    name = "cost_backend_xla_gpu",
    build_setting_default = False,
)

config_setting(
    name = "cost_backend_xla_gpu_enabled",
    flag_values = {":cost_backend_xla_gpu": "True"},
)

config_setting(
    name = "disable_triton_config",
    define_values = {"enable_triton": "false"},
)

triton_copts = select({
    ":disable_triton_config": ["-DENZYME_JAX_ENABLE_TRITON=0"],
    "//conditions:default": ["-DENZYME_JAX_ENABLE_TRITON=1"],
})

if_triton = select({
    ":disable_triton_config": [],
    "//conditions:default": [
        "@triton//:TritonDialects",
        "@triton//:TritonGPUToLLVM",
        "@triton//:TritonGPUTransforms",
        "@triton//:TritonLLVMIR",
        "@triton//:TritonNvidiaGPUTransforms",
        "@triton//:TritonToTritonGPU",
        "@triton//:TritonToTritonGPUPasses",
        "@triton//:TritonTransforms",
        "@triton//:WarpSpecialization",
        "@triton//:triton_conversion_triton_to_triton_gpu_passes_inc_gen",
        "@triton//:triton_nvidia_gpu_transforms_inc_gen",
        "@triton//third_party/amd:TritonAMDGPU",
        "@triton//third_party/amd:TritonAMDGPUToLLVM",
        "@triton//third_party/amd:TritonAMDGPUTransforms",
        "@triton//third_party/nvidia:NVGPUDialect",
        "@triton//third_party/nvidia:NVGPUToLLVM",
        "@triton//third_party/nvidia:NVHopperTransforms",
        "@triton//third_party/nvidia:NVWSDialect",
        "@triton//third_party/nvidia:NVWSTransforms",
        "@triton//third_party/nvidia:TritonNVIDIAGPUToLLVM",
    ],
})

if_triton_dialects = select({
    ":disable_triton_config": [],
    "//conditions:default": ["@triton//:TritonDialects"],
})

if_triton_passes = select({
    ":disable_triton_config": [],
    "//conditions:default": [
        "@triton//:TritonDialects",
        "@triton//:TritonToTritonGPUPasses",
    ],
})

config_setting(
    name = "disable_z3_config",
    define_values = {"enable_z3": "false"},
)

z3_copts = select({
    ":disable_z3_config": ["-DENZYME_JAX_ENABLE_Z3=0"],
    "//conditions:default": ["-DENZYME_JAX_ENABLE_Z3=1"],
})

if_z3 = select({
    ":disable_z3_config": [],
    "//conditions:default": [
        ":Perfify",
    ],
})

cc_library(
    name = "gpu",
    srcs = ["gpu.cc"],
    copts = ["-Wno-vla-cxx-extension"],
    deps = ["@xla//xla/ffi/api:ffi"],
)

cc_library(
    name = "cpu",
    srcs = ["cpu.cc"],
    copts = ["-Wno-vla-cxx-extension"],
    deps = ["@xla//xla/ffi/api:ffi"],
)

cc_library(
    name = "xla_ffi",
    srcs =
        [
            "xla_ffi/cuda/blas.cc",
            "xla_ffi/cuda/register.cc",
            "xla_ffi/cuda/runtime_symbols.cc",
            "xla_ffi/cuda/throw_error.cc",
            "xla_ffi/host/mpi.cc",
            "xla_ffi/host/register.cc",
            "xla_ffi/host/throw_error.cc",
            "xla_ffi/register.cc",
            "xla_ffi/rocm/register.cc",
            "xla_ffi/rocm/runtime_symbols.cc",
            "xla_ffi/rocm/throw_error.cc",
        ],
    hdrs =
        [
            "Utils.h",
        ] + glob([
            "xla_ffi/host/**/*.h",
            "xla_ffi/cuda/**/*.h",
            "xla_ffi/rocm/**/*.h",
        ]),
    copts = if_cuda(["-DENZYMEJAX_CUDA=1"]) + if_rocm(["-DENZYMEJAX_ROCM=1"]),
    visibility = ["//visibility:public"],
    deps = [
        ":EnzymeXLADialect",
        "@com_google_absl//absl/base",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/strings:str_format",
        "@enzyme//:EnzymeMLIR",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:DataLayoutInterfaces",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:SCFDialect",
        "@shardy//shardy/dialect/sdy/ir:dialect",
        "@stablehlo//:stablehlo_ops",
        "@xla//xla/ffi:ffi_api",
        "@xla//xla/ffi/api:c_api",
        "@xla//xla/ffi/api:ffi",
    ] + select({
        "@xla//xla/tsl:windows": [],
        "//conditions:default": ["@mpitrampoline"],
    }) + if_cuda([
        "@jax//jaxlib:ffi_helpers",
        "@jax//jaxlib/cuda:cuda_blas_handle_pool",
        "@local_config_cuda//cuda:cuda_headers",
        "@xla//xla/tsl/cuda:cublas",
        "@xla//xla/tsl/cuda:cudart",
    ]) + if_rocm([
        "@local_config_rocm//rocm:hip",
        "@local_config_rocm//rocm:rocm_headers",
    ]),
    # registerEnzymeJaXXLAFFI is only looked up by name at runtime, so keep the
    # registration objects when linking into a shared library.
    alwayslink = True,
)

cc_library(
    name = "clang_compile",
    srcs = ["clang_compile.cc"],
    hdrs = ["clang_compile.h"],
    copts = [
        "-Wno-implicit-fallthrough",
        "-Wno-non-virtual-dtor",
        "-Wno-pessimizing-move",
        "-Wno-unused-result",
        "-Wno-unused-variable",
    ],
    deps = [
        ":compile_with_xla",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@enzyme//:EnzymeStatic",
        "@llvm-project//clang:ast",
        "@llvm-project//clang:basic",
        "@llvm-project//clang:codegen",
        "@llvm-project//clang:driver",
        "@llvm-project//clang:frontend",
        "@llvm-project//clang:frontend_tool",
        "@llvm-project//clang:lex",
        "@llvm-project//clang:parse",
        "@llvm-project//clang:sema",
        "@llvm-project//clang:serialization",
        "@llvm-project//llvm:AsmParser",
        "@llvm-project//llvm:CodeGen",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:IRReader",
        "@llvm-project//llvm:Linker",
        "@llvm-project//llvm:MC",
        "@llvm-project//llvm:OrcJIT",
        "@llvm-project//llvm:Support",
        "@llvm-project//llvm:TargetParser",
        "@xla//xla/client:local_client",
        "@xla//xla/hlo/ir:hlo",
        "@xla//xla/service/cpu:cpu_executable",
    ],
)

py_library(
    name = "enzyme_jax_internal",
    srcs = [
        "__init__.py",
        "primitives.py",
        "utils.py",
    ],
    visibility = ["//visibility:public"],
)

symlink_inputs(
    name = "EnzymeImplementationsCommonTdFiles",
    rule = td_library,
    symlinked_inputs = {"srcs": {
        "Implementations": ["@enzyme//:ImplementationsCommonTdFiles"],
    }},
)

td_library(
    name = "TransformOpsTdFiles",
    srcs = [
        "TransformOps/TransformOps.td",
    ],
    deps = [
        "@llvm-project//mlir:TransformDialectTdFiles",
    ],
)

gentbl_cc_library(
    name = "TransformOpsIncGen",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "TransformOps/TransformOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "TransformOps/TransformOps.cpp.inc",
        ),
        (
            ["-gen-op-interface-decls"],
            "TransformOps/OpInterfaces.h.inc",
        ),
        (
            ["-gen-op-interface-defs"],
            "TransformOps/OpInterfaces.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "TransformOps/TransformOps.td",
    deps = [
        ":TransformOpsTdFiles",
    ],
)

gentbl_cc_library(
    name = "TransformOpsImplIncGen",
    tbl_outs = [(
        ["-gen-populate-patterns-interface-impl"],
        "TransformOps/TransformOpsImpl.cpp.inc",
    )],
    tblgen = "//:enzymexlamlir-tblgen",
    td_file = "TransformOps/TransformOps.td",
    deps = [
        ":TransformOpsTdFiles",
    ],
)

td_library(
    name = "RaisingTransformOpsTdFiles",
    srcs = [
        "TransformOps/RaisingTransformOps.td",
    ],
    deps = [
        "@llvm-project//mlir:TransformDialectTdFiles",
    ],
)

gentbl_cc_library(
    name = "RaisingTransformOpsIncGen",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "TransformOps/RaisingTransformOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "TransformOps/RaisingTransformOps.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "TransformOps/RaisingTransformOps.td",
    deps = [
        ":RaisingTransformOpsTdFiles",
    ],
)

gentbl_cc_library(
    name = "RaisingTransformOpsImplIncGen",
    tbl_outs = [(
        ["-gen-populate-raising-patterns-interface-impl"],
        "TransformOps/RaisingTransformOpsImpl.cpp.inc",
    )],
    tblgen = "//:enzymexlamlir-tblgen",
    td_file = "TransformOps/RaisingTransformOps.td",
    deps = [
        ":RaisingTransformOpsTdFiles",
    ],
)

gentbl_cc_library(
    name = "RaisingTransformPatternsIncGen",
    tbl_outs = [
        (
            ["-gen-populate-raising-patterns-func-decls"],
            "TransformOps/RaisingTransformPatterns.h.inc",
        ),
        (
            ["-gen-populate-raising-patterns-func-defs"],
            "TransformOps/RaisingTransformPatterns.cpp.inc",
        ),
    ],
    tblgen = "//:enzymexlamlir-tblgen",
    td_file = "TransformOps/RaisingTransformOps.td",
    deps = [
        ":RaisingTransformOpsTdFiles",
    ],
)

cc_library(
    name = "RaisingTransformOps",
    srcs = ["TransformOps/RaisingTransformOps.cpp"],
    hdrs = ["TransformOps/RaisingTransformOps.h"],
    copts = select({
        "@rules_cc//cc/compiler:gcc": [],
        "//conditions:default": ["-fbracket-depth=768"],
    }),
    deps = [
        ":RaisingTransformOpsImplIncGen",
        ":RaisingTransformOpsIncGen",
        ":RaisingTransformPatternsIncGen",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:LinalgTransformOps",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:SCFUtils",
        "@llvm-project//mlir:TransformDialect",
        "@llvm-project//mlir:TransformDialectInterfaces",
    ],
)

cc_library(
    name = "TransformOps",
    srcs = [
        "TransformOps/GenerateApplyPatterns.cpp",
        "TransformOps/TransformOps.cpp",
    ],
    hdrs = ["TransformOps/TransformOps.h"],
    copts = select({
        "@rules_cc//cc/compiler:gcc": [],
        "//conditions:default": ["-fbracket-depth=768"],
    }),
    deps = [
        ":TransformOpsImplIncGen",
        ":TransformOpsIncGen",
        ":XLADerivatives",
        "@enzyme//:EnzymeMLIR",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LinalgTransformOps",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:TransformDialect",
        "@llvm-project//mlir:TransformDialectInterfaces",
    ],
)

td_library(
    name = "ImplementationsCommonTdFiles",
    srcs = [
        ":EnzymeImplementationsCommonTdFiles",
    ],
    deps = [
        ":EnzymeImplementationsCommonTdFiles",
    ],
)

gentbl_cc_library(
    name = "triton-derivatives",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Implementations/TritonDerivatives.inc",
    )],
    tblgen = "@enzyme//:enzyme-tblgen",
    td_file = "Implementations/TritonDerivatives.td",
    td_srcs = [
        "Implementations/TritonDerivatives.td",
    ],
    deps = [":ImplementationsCommonTdFiles"],
)

gentbl_cc_library(
    name = "mhlo-derivatives",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Implementations/MHLODerivatives.inc",
    )],
    tblgen = "@enzyme//:enzyme-tblgen",
    td_file = "Implementations/MHLODerivatives.td",
    td_srcs = [
        "Implementations/MHLODerivatives.td",
        "Implementations/HLODerivatives.td",
    ],
    deps = [
        ":ImplementationsCommonTdFiles",
    ],
)

gentbl_cc_library(
    name = "stablehlo-derivatives",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Implementations/StableHLODerivatives.inc",
    )],
    tblgen = "@enzyme//:enzyme-tblgen",
    td_file = "Implementations/StableHLODerivatives.td",
    td_srcs = [
        "Implementations/StableHLODerivatives.td",
        "Implementations/HLODerivatives.td",
    ],
    deps = [
        ":EnzymeImplementationsCommonTdFiles",
    ],
)

gentbl_cc_library(
    name = "enzymexla-derivatives",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Implementations/EnzymeXLADerivatives.inc",
    )],
    tblgen = "@enzyme//:enzyme-tblgen",
    td_file = "Implementations/EnzymeXLADerivatives.td",
    td_srcs = [
        "Implementations/EnzymeXLADerivatives.td",
    ],
    deps = [
        ":EnzymeImplementationsCommonTdFiles",
    ],
)

gentbl_cc_library(
    name = "chlo-derivatives",
    tbl_outs = [(
        ["-gen-mlir-derivatives"],
        "Implementations/CHLODerivatives.inc",
    )],
    tblgen = "@enzyme//:enzyme-tblgen",
    td_file = "Implementations/CHLODerivatives.td",
    td_srcs = [
        "Implementations/CHLODerivatives.td",
    ],
    deps = [
        ":EnzymeImplementationsCommonTdFiles",
    ],
)

td_library(
    name = "EnzymeXLAPassesTdFiles",
    srcs = [
    ],
    deps = [
        "@llvm-project//mlir:PassBaseTdFiles",
    ],
)

gentbl_cc_library(
    name = "EnzymeXLAPassesIncGen",
    tbl_outs = [
        (
            [
                "-gen-pass-decls",
                "-name=enzymexla",
            ],
            "Passes/Passes.h.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Passes/Passes.td",
    deps = [":EnzymeXLAPassesTdFiles"],
)

td_library(
    name = "EnzymeXLADialectTdFiles",
    srcs = [
        "Dialect/Dialect.td",
        "Dialect/EnzymeXLAAttrs.td",
        "Dialect/EnzymeXLAOps.td",
    ],
    includes = ["."],
    deps = [
        "@enzyme//:EnzymeDialectTdFiles",
        "@enzyme//:OffsetViewInterfaceTdFiles",
        "@llvm-project//mlir:ControlFlowInterfacesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@llvm-project//mlir:LoopLikeInterfaceTdFiles",
        "@llvm-project//mlir:MemorySlotInterfacesTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
        "@llvm-project//mlir:ViewLikeInterfaceTdFiles",
    ],
)

gentbl_cc_library(
    name = "EnzymeXLAAttrsIncGen",
    tbl_outs = {
        "Dialect/EnzymeXLAAttrEnums.h.inc": [
            "--gen-enum-decls",
            "--attrdefs-dialect=enzymexla",
        ],
        "Dialect/EnzymeXLAAttrEnums.cpp.inc": [
            "--gen-enum-defs",
            "--attrdefs-dialect=enzymexla",
        ],
        "Dialect/EnzymeXLAAttrDefs.h.inc": [
            "--gen-attrdef-decls",
            "--attrdefs-dialect=enzymexla",
        ],
        "Dialect/EnzymeXLAAttrDefs.cpp.inc": [
            "--gen-attrdef-defs",
            "--attrdefs-dialect=enzymexla",
        ],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/EnzymeXLAAttrs.td",
    deps = [
        ":EnzymeXLADialectTdFiles",
    ],
)

gentbl_cc_library(
    name = "EnzymeXLAOpsIncGen",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Dialect/EnzymeXLAOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Dialect/EnzymeXLAOps.cpp.inc",
        ),
        (
            [
                "-gen-dialect-decls",
                "-dialect=enzymexla",
            ],
            "Dialect/EnzymeXLADialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=enzymexla",
            ],
            "Dialect/EnzymeXLADialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/EnzymeXLAOps.td",
    deps = [
        ":EnzymeXLAAttrsIncGen",
        ":EnzymeXLADialectTdFiles",
        "@enzyme//:EnzymeDialectTdFiles",
        "@llvm-project//mlir:GPUOpsTdFiles",
        "@stablehlo//:stablehlo_ops_td_files",
    ],
)

gentbl_cc_library(
    name = "EnzymeHLOPatternsIncGen",
    tbl_outs = [
        (
            ["-gen-populate-patterns-func-decls"],
            "Passes/EnzymeHLOPatterns.h.inc",
        ),
        (
            ["-gen-populate-patterns-func-defs"],
            "Passes/EnzymeHLOPatterns.cpp.inc",
        ),
    ],
    tblgen = "//:enzymexlamlir-tblgen",
    td_file = "TransformOps/TransformOps.td",
    deps = [
        ":TransformOpsTdFiles",
    ],
)

gentbl_cc_library(
    name = "StablehloOptPatternsIncGen",
    tbl_outs = [
        (
            ["--gen-rewriters"],
            "Passes/StablehloOptPatterns.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Passes/StablehloOptPatterns.td",
    deps = [
        ":StablehloOptPatternsTdFiles",
    ],
)

td_library(
    name = "StablehloOptPatternsTdFiles",
    srcs = [
        "Passes/StablehloOptPatterns.td",
    ],
    deps = [
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@stablehlo//:stablehlo_ops_td_files",
    ],
)

gentbl_cc_library(
    name = "LowerEnzymeXLAMathPatternsIncGen",
    tbl_outs = [
        (
            ["--gen-rewriters"],
            "Passes/LowerEnzymeXLAMathPatterns.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Passes/LowerEnzymeXLAMathPatterns.td",
    deps = [
        ":LowerEnzymeXLAMathPatternsTdFiles",
    ],
)

td_library(
    name = "LowerEnzymeXLAMathPatternsTdFiles",
    srcs = [
        "Passes/LowerEnzymeXLAMathPatterns.td",
    ],
    includes = ["Dialect"],
    deps = [
        ":EnzymeXLADialectTdFiles",
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:GPUOpsTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@stablehlo//:chlo_ops_td_files",
        "@stablehlo//:stablehlo_ops_td_files",
    ],
)

td_library(
    name = "AxisDialectFiles",
    srcs = [
        "Dialect/Axis/Dialect.td",
        "Dialect/Axis/Interfaces.td",
        "Dialect/Axis/Ops.td",
        "Dialect/Axis/Types.td",
    ],
    includes = ["."],
    deps = [
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:InferTypeOpInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
    ],
)

gentbl_cc_library(
    name = "AxisDialectIncGen",
    tbl_outs = [
        (
            [
                "-gen-dialect-decls",
                "-dialect=axis",
            ],
            "Dialect/Axis/AxisDialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=axis",
            ],
            "Dialect/Axis/AxisDialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Axis/Dialect.td",
    deps = [
        ":AxisDialectFiles",
    ],
)

gentbl_cc_library(
    name = "AxisInterfacesIncGen",
    tbl_outs = [
        (
            ["-gen-op-interface-decls"],
            "Dialect/Axis/AxisInterfaces.h.inc",
        ),
        (
            ["-gen-op-interface-defs"],
            "Dialect/Axis/AxisInterfaces.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Axis/Interfaces.td",
    deps = [
        ":AxisDialectFiles",
    ],
)

gentbl_cc_library(
    name = "AxisOpsIncGen",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Dialect/Axis/AxisOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Dialect/Axis/AxisOps.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Axis/Ops.td",
    deps = [
        ":AxisDialectFiles",
        "@llvm-project//mlir:InferTypeOpInterface",
    ],
)

gentbl_cc_library(
    name = "AxisTypesIncGen",
    tbl_outs = [
        (
            ["--gen-typedef-decls"],
            "Dialect/Axis/AxisTypes.h.inc",
        ),
        (
            ["--gen-typedef-defs"],
            "Dialect/Axis/AxisTypes.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Axis/Types.td",
    deps = [
        ":AxisDialectFiles",
    ],
)

gentbl_cc_library(
    name = "AxisTypeInterfacesIncGen",
    tbl_outs = [
        (
            ["--gen-type-interface-decls"],
            "Dialect/Axis/AxisTypeInterfaces.h.inc",
        ),
        (
            ["--gen-type-interface-defs"],
            "Dialect/Axis/AxisTypeInterfaces.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Axis/Interfaces.td",
    deps = [
        ":AxisDialectFiles",
    ],
)

td_library(
    name = "DistributedDialectFiles",
    srcs = [
        "Dialect/Distributed/Attributes.td",
        "Dialect/Distributed/Dialect.td",
        "Dialect/Distributed/Interfaces.td",
        "Dialect/Distributed/Ops.td",
        "Dialect/Distributed/Types.td",
    ],
    includes = [
        ".",
        "../../../external/shardy",
    ],
    deps = [
        ":AxisDialectFiles",
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:InferTypeOpInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@shardy//shardy/dialect/sdy/ir:sdy_td_files",
        "@stablehlo//:stablehlo_ops_td_files",
    ],
)

gentbl_cc_library(
    name = "DistributedDialectIncGen",
    tbl_outs = [
        (
            [
                "-gen-dialect-decls",
                "-dialect=distributed",
            ],
            "Dialect/Distributed/DistributedDialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=distributed",
            ],
            "Dialect/Distributed/DistributedDialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Distributed/Dialect.td",
    deps = [
        ":DistributedDialectFiles",
    ],
)

gentbl_cc_library(
    name = "DistributedOpsIncGen",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Dialect/Distributed/DistributedOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Dialect/Distributed/DistributedOps.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Distributed/Ops.td",
    deps = [
        ":DistributedDialectFiles",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@shardy//shardy/dialect/sdy/ir:sdy_td_files",
    ],
)

gentbl_cc_library(
    name = "DistributedAttrDefsIncGen",
    tbl_outs = {
        "Dialect/Distributed/DistributedAttrDefs.h.inc": [
            "--gen-attrdef-decls",
            "--attrdefs-dialect=distributed",
        ],
        "Dialect/Distributed/DistributedAttrDefs.cpp.inc": [
            "--gen-attrdef-defs",
            "--attrdefs-dialect=distributed",
        ],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Distributed/Attributes.td",
    deps = [
        ":DistributedDialectFiles",
    ],
)

gentbl_cc_library(
    name = "DistributedTypesIncGen",
    tbl_outs = [
        (
            ["--gen-typedef-decls"],
            "Dialect/Distributed/DistributedTypes.h.inc",
        ),
        (
            ["--gen-typedef-defs"],
            "Dialect/Distributed/DistributedTypes.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Distributed/Types.td",
    deps = [
        ":DistributedDialectFiles",
    ],
)

gentbl_cc_library(
    name = "DistributedInterfacesIncGen",
    tbl_outs = [
        (
            ["--gen-op-interface-decls"],
            "Dialect/Distributed/DistributedInterfaces.h.inc",
        ),
        (
            ["--gen-op-interface-defs"],
            "Dialect/Distributed/DistributedInterfaces.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Distributed/Interfaces.td",
    deps = [
        ":DistributedDialectFiles",
    ],
)

gentbl_cc_library(
    name = "DistributedTypeInterfacesIncGen",
    tbl_outs = [
        (
            ["--gen-type-interface-decls"],
            "Dialect/Distributed/DistributedTypeInterfaces.h.inc",
        ),
        (
            ["--gen-type-interface-defs"],
            "Dialect/Distributed/DistributedTypeInterfaces.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Distributed/Interfaces.td",
    deps = [
        ":DistributedDialectFiles",
    ],
)

td_library(
    name = "TesseraDialectTdFiles",
    srcs = [
        "Dialect/Tessera/Attrs.td",
        "Dialect/Tessera/Dialect.td",
        "Dialect/Tessera/Ops.td",
    ],
    deps = [
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:ControlFlowInterfacesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
        "@llvm-project//mlir:InferTypeOpInterfaceTdFiles",
        "@llvm-project//mlir:LLVMOpsTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
)

gentbl_cc_library(
    name = "TesseraDialectIncGen",
    tbl_outs = [
        (
            [
                "-gen-dialect-decls",
                "-dialect=tessera",
            ],
            "Dialect/Tessera/TesseraDialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=tessera",
            ],
            "Dialect/Tessera/TesseraDialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Tessera/Dialect.td",
    deps = [
        ":TesseraDialectTdFiles",
    ],
)

gentbl_cc_library(
    name = "TesseraAttrsIncGen",
    tbl_outs = {
        "Dialect/Tessera/TesseraEnums.h.inc": [
            "--gen-enum-decls",
            "--attrdefs-dialect=tessera",
        ],
        "Dialect/Tessera/TesseraEnums.cpp.inc": [
            "--gen-enum-defs",
            "--attrdefs-dialect=tessera",
        ],
        "Dialect/Tessera/TesseraAttrs.h.inc": [
            "--gen-attrdef-decls",
            "--attrdefs-dialect=tessera",
        ],
        "Dialect/Tessera/TesseraAttrs.cpp.inc": [
            "--gen-attrdef-defs",
            "--attrdefs-dialect=tessera",
        ],
    },
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Tessera/Attrs.td",
    deps = [
        ":TesseraDialectTdFiles",
    ],
)

gentbl_cc_library(
    name = "TesseraOpsIncGen",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Dialect/Tessera/TesseraOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Dialect/Tessera/TesseraOps.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Tessera/Ops.td",
    deps = [
        ":TesseraDialectTdFiles",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
        "@llvm-project//mlir:IR",
    ],
)

td_library(
    name = "PerfifyDialectFiles",
    srcs = [
        "Dialect/Perfify/Dialect.td",
        "Dialect/Perfify/Ops.td",
        "Dialect/Perfify/Types.td",
    ],
    deps = [
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:ControlFlowInterfacesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
        "@llvm-project//mlir:InferTypeOpInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
)

gentbl_cc_library(
    name = "PerfifyDialectIncGen",
    tbl_outs = [
        (
            [
                "-gen-dialect-decls",
                "-dialect=perfify",
            ],
            "Dialect/Perfify/PerfifyDialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=perfify",
            ],
            "Dialect/Perfify/PerfifyDialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Perfify/Dialect.td",
    deps = [
        ":PerfifyDialectFiles",
    ],
)

gentbl_cc_library(
    name = "PerfifyOpsIncGen",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Dialect/Perfify/PerfifyOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Dialect/Perfify/PerfifyOps.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Perfify/Ops.td",
    deps = [
        ":PerfifyDialectFiles",
    ],
)

gentbl_cc_library(
    name = "PerfifyTypesIncGen",
    tbl_outs = [
        (
            ["--gen-typedef-decls"],
            "Dialect/Perfify/PerfifyTypes.h.inc",
        ),
        (
            ["--gen-typedef-defs"],
            "Dialect/Perfify/PerfifyTypes.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Perfify/Types.td",
    deps = [
        ":PerfifyDialectFiles",
    ],
)

gentbl_cc_library(
    name = "PerfifyAttributesIncGen",
    tbl_outs = [
        (
            [
                "-gen-attrdef-decls",
                "-attrdefs-dialect=perfify",
            ],
            "Dialect/Perfify/PerfifyAttributes.h.inc",
        ),
        (
            [
                "-gen-attrdef-defs",
                "-attrdefs-dialect=perfify",
            ],
            "Dialect/Perfify/PerfifyAttributes.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Perfify/Dialect.td",
    deps = [":PerfifyDialectFiles"],
)

gentbl_cc_library(
    name = "PerfifyEnumsIncGen",
    tbl_outs = [
        (
            [
                "-gen-enum-decls",
                "-attrdefs-dialect=perfify",
            ],
            "Dialect/Perfify/PerfifyDialectEnums.h.inc",
        ),
        (
            [
                "-gen-enum-defs",
                "-attrdefs-dialect=perfify",
            ],
            "Dialect/Perfify/PerfifyDialectEnums.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/Perfify/Dialect.td",
    deps = [":PerfifyDialectFiles"],
)

td_library(
    name = "PerfifyPassesTdFiles",
    srcs = [],
    deps = [
        "@llvm-project//mlir:PassBaseTdFiles",
    ],
)

gentbl_cc_library(
    name = "PerfifyPassesIncGen",
    tbl_outs = [
        (
            [
                "-gen-pass-decls",
                "-name=perfify",
            ],
            "Passes/Perfify/Passes.h.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Passes/Perfify/Passes.td",
    deps = [
        ":PerfifyPassesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
    ],
)

td_library(
    name = "TesseraPassesTdFiles",
    srcs = [],
    deps = [
        "@llvm-project//mlir:PassBaseTdFiles",
    ],
)

gentbl_cc_library(
    name = "TesseraPassesIncGen",
    tbl_outs = [
        (
            [
                "-gen-pass-decls",
                "-name=tessera",
            ],
            "Passes/Tessera/Passes.h.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Passes/Tessera/Passes.td",
    deps = [
        ":TesseraPassesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
    ],
)

td_library(
    name = "DistributedPassesTdFiles",
    srcs = ["Passes/Distributed/Passes.td"],
    deps = [
        "@llvm-project//mlir:PassBaseTdFiles",
    ],
)

gentbl_cc_library(
    name = "DistributedPassesIncGen",
    tbl_outs = [
        (
            [
                "-gen-pass-decls",
                "-name=distributed",
            ],
            "Passes/Distributed/Passes.h.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Passes/Distributed/Passes.td",
    deps = [
        ":DistributedPassesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
    ],
)

td_library(
    name = "CommPassesTdFiles",
    srcs = [
        "Passes/Comm/Passes.td",
    ],
    deps = [
        "@llvm-project//mlir:PassBaseTdFiles",
    ],
)

gentbl_cc_library(
    name = "CommPassesIncGen",
    tbl_outs = [
        (
            [
                "-gen-pass-decls",
                "-name=comm",
            ],
            "Passes/Comm/Passes.h.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Passes/Comm/Passes.td",
    visibility = ["//visibility:public"],
    deps = [
        ":CommPassesTdFiles",
    ],
)

td_library(
    name = "HloSchedulingPassesTdFiles",
    srcs = ["Passes/Distributed/HloScheduling/Passes.td"],
    deps = [
        "@llvm-project//mlir:PassBaseTdFiles",
    ],
)

gentbl_cc_library(
    name = "HloSchedulingPassesIncGen",
    tbl_outs = [
        (
            [
                "-gen-pass-decls",
                "-name=distributedHloScheduling",
            ],
            "Passes/Distributed/HloScheduling/Passes.h.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Passes/Distributed/HloScheduling/Passes.td",
    deps = [
        ":HloSchedulingPassesTdFiles",
    ],
)

# Passes that run XLA's HLO passes on exported programs. Linked into
# enzymexlamlir-opt only, so that the Python extension (which XLADerivatives
# feeds) does not pick up their XLA dependencies. Each pass registers itself.
cc_library(
    name = "HloScheduling",
    srcs = glob(["Passes/Distributed/HloScheduling/*.cpp"]),
    hdrs = glob(["Passes/Distributed/HloScheduling/*.h"]),
    copts = [
        "-Werror=implicit-fallthrough",
        "-Werror=switch",
        "-Werror=unused-variable",
        "-Werror=unused-result",
        "-Werror=unused-but-set-variable",
        "-Werror=return-type",
    ],
    deps = [
        ":HloSchedulingPassesIncGen",
        ":XLADerivatives",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:TransformUtils",
        "@stablehlo//:stablehlo_ops",
        "@xla//xla:shape_util",
        "@xla//xla:xla_proto_cc",
        "@xla//xla/hlo/analysis:alias_info",
        "@xla//xla/hlo/ir:hlo",
        "@xla//xla/hlo/transforms/collectives:async_collective_creator",
        "@xla//xla/hlo/translate/mhlo_to_hlo:mlir_hlo_to_hlo",
        "@xla//xla/service:hlo_proto_cc",
        "@xla//xla/service:latency_hiding_scheduler",
    ],
    alwayslink = True,
)

cc_library(
    name = "CheckedRewrite",
    hdrs = ["CheckedRewrite.h"],
    deps = [
        "@llvm-project//mlir:FunctionInterfaces",
        "@llvm-project//mlir:IR",
    ],
)

cc_library(
    name = "EnzymeXLADialect",
    srcs = [
        "Dialect/Dialect.cpp",
        "Dialect/Ops.cpp",
        "Utils.cpp",
    ],
    hdrs = [
        "Dialect/Dialect.h",
        "Dialect/Ops.h",
        "Utils.h",
    ],
    deps = [
        ":EnzymeXLAAttrsIncGen",
        ":EnzymeXLACanonicalizers",
        ":EnzymeXLADialectUtils",
        ":EnzymeXLAOpsIncGen",
        "@com_google_absl//absl/status",
        "@enzyme//:EnzymeMLIR",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:Analysis",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ArithUtils",
        "@llvm-project//mlir:BytecodeOpInterface",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:DataLayoutInterfaces",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@llvm-project//mlir:InliningUtils",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:MemorySlotInterfaces",
        "@llvm-project//mlir:OpenMPDialect",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:ViewLikeInterface",
        "@shardy//shardy/dialect/sdy/ir:dialect",
        "@stablehlo//:base",
        "@stablehlo//:chlo_ops",
        "@stablehlo//:stablehlo_ops",
    ],
)

cc_library(
    name = "CInterface",
    srcs = ["Integrations/c/EnzymeXLA.cpp"],
    hdrs = ["Integrations/c/EnzymeXLA.h"],
    visibility = ["//visibility:public"],
    deps = [
        ":EnzymeXLADialect",
        "//src/enzyme_ad/jax/Dialect/Comm:CommDialect",
        "@com_google_absl//absl/strings",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:CAPIIRObjects",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
    alwayslink = True,
)

cc_library(
    name = "triton_dialect_capi_objects",
    srcs = ["Integrations/c/triton_dialect_capi.cpp"],
    hdrs = ["Integrations/c/triton_dialect_capi.h"],
    copts = triton_copts,
    visibility = ["//visibility:public"],
    deps = [
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:CAPIIRObjects",
        "@llvm-project//mlir:IR",
    ] + if_triton_dialects,
    alwayslink = True,
)

cc_test(
    name = "triton_dialect_capi_test",
    srcs = ["Integrations/c/triton_dialect_capi_test.cpp"],
    deps = [
        ":triton_dialect_capi_objects",
        "@com_google_googletest//:gtest_main",
        "@llvm-project//mlir:CAPIIR",
        "@llvm-project//mlir:IR",
    ],
)

td_library(
    name = "MosaicExtDialectTdFiles",
    srcs = [
        "Dialect/MosaicExt/Dialect.td",
        "Dialect/MosaicExt/Ops.td",
    ],
    deps = [
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:ControlFlowInterfacesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
        "@llvm-project//mlir:InferTypeOpInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
)

gentbl_cc_library(
    name = "MosaicExtDialectIncGen",
    tbl_outs = [
        (
            [
                "-gen-dialect-decls",
                "-dialect=enzymexla_mosaic_ext",
            ],
            "Dialect/MosaicExt/MosaicExtDialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=enzymexla_mosaic_ext",
            ],
            "Dialect/MosaicExt/MosaicExtDialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/MosaicExt/Dialect.td",
    deps = [
        ":MosaicExtDialectTdFiles",
    ],
)

gentbl_cc_library(
    name = "MosaicExtOpsIncGen",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Dialect/MosaicExt/MosaicExtOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Dialect/MosaicExt/MosaicExtOps.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/MosaicExt/Ops.td",
    deps = [
        ":MosaicExtDialectTdFiles",
    ],
)

cc_library(
    name = "MosaicExtDialect",
    srcs = [
        "Dialect/MosaicExt/Dialect.cpp",
        "Dialect/MosaicExt/Ops.cpp",
    ],
    hdrs = [
        "Dialect/MosaicExt/Dialect.h",
        "Dialect/MosaicExt/Ops.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":EnzymeXLACanonicalizers",
        ":EnzymeXLADialectUtils",
        ":MosaicExtDialectIncGen",
        ":MosaicExtOpsIncGen",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:VectorDialect",
        "@stablehlo//:stablehlo_ops",
        "@xla//xla/mosaic:tpu_dialect",
    ],
)

td_library(
    name = "TritonExtDialectTdFiles",
    srcs = [
        "Dialect/TritonExt/Dialect.td",
        "Dialect/TritonExt/Ops.td",
    ],
    deps = [
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:ControlFlowInterfacesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
        "@llvm-project//mlir:InferTypeOpInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
)

gentbl_cc_library(
    name = "TritonExtDialectIncGen",
    tbl_outs = [
        (
            [
                "-gen-dialect-decls",
                "-dialect=enzymexla_tt_ext",
            ],
            "Dialect/TritonExt/TritonExtDialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=enzymexla_tt_ext",
            ],
            "Dialect/TritonExt/TritonExtDialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/TritonExt/Dialect.td",
    deps = [
        ":TritonExtDialectTdFiles",
    ],
)

gentbl_cc_library(
    name = "TritonExtOpsIncGen",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Dialect/TritonExt/TritonExtOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Dialect/TritonExt/TritonExtOps.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/TritonExt/Ops.td",
    deps = [
        ":TritonExtDialectTdFiles",
    ],
)

cc_library(
    name = "TritonExtDialect",
    srcs = [
        "Dialect/TritonExt/Dialect.cpp",
        "Dialect/TritonExt/Ops.cpp",
    ],
    hdrs = [
        "Dialect/TritonExt/Dialect.h",
        "Dialect/TritonExt/Ops.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":EnzymeXLACanonicalizers",
        ":EnzymeXLADialectUtils",
        ":TritonExtDialectIncGen",
        ":TritonExtOpsIncGen",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@stablehlo//:stablehlo_ops",
        "@triton//:TritonDialects",
    ],
)

td_library(
    name = "CudaTileExtDialectTdFiles",
    srcs = [
        "Dialect/CudaTileExt/Dialect.td",
        "Dialect/CudaTileExt/Ops.td",
    ],
    deps = [
        "@llvm-project//mlir:BuiltinDialectTdFiles",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:ControlFlowInterfacesTdFiles",
        "@llvm-project//mlir:FunctionInterfacesTdFiles",
        "@llvm-project//mlir:InferTypeOpInterfaceTdFiles",
        "@llvm-project//mlir:OpBaseTdFiles",
        "@llvm-project//mlir:SideEffectInterfacesTdFiles",
    ],
)

gentbl_cc_library(
    name = "CudaTileExtDialectIncGen",
    tbl_outs = [
        (
            [
                "-gen-dialect-decls",
                "-dialect=enzymexla_ct_ext",
            ],
            "Dialect/CudaTileExt/CudaTileExtDialect.h.inc",
        ),
        (
            [
                "-gen-dialect-defs",
                "-dialect=enzymexla_ct_ext",
            ],
            "Dialect/CudaTileExt/CudaTileExtDialect.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/CudaTileExt/Dialect.td",
    deps = [
        ":CudaTileExtDialectTdFiles",
    ],
)

gentbl_cc_library(
    name = "CudaTileExtOpsIncGen",
    tbl_outs = [
        (
            ["-gen-op-decls"],
            "Dialect/CudaTileExt/CudaTileExtOps.h.inc",
        ),
        (
            ["-gen-op-defs"],
            "Dialect/CudaTileExt/CudaTileExtOps.cpp.inc",
        ),
    ],
    tblgen = "@llvm-project//mlir:mlir-tblgen",
    td_file = "Dialect/CudaTileExt/Ops.td",
    deps = [
        ":CudaTileExtDialectTdFiles",
    ],
)

cc_library(
    name = "CudaTileExtDialect",
    srcs = [
        "Dialect/CudaTileExt/Dialect.cpp",
        "Dialect/CudaTileExt/Ops.cpp",
    ],
    hdrs = [
        "Dialect/CudaTileExt/Dialect.h",
        "Dialect/CudaTileExt/Ops.h",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":CudaTileExtDialectIncGen",
        ":CudaTileExtOpsIncGen",
        ":EnzymeXLACanonicalizers",
        ":EnzymeXLADialectUtils",
        "@cuda_tile//:CudaTileDialect",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@stablehlo//:stablehlo_ops",
    ],
)

cc_library(
    name = "EnzymeXLADialectUtils",
    srcs = ["Dialect/Utils.cpp"],
    hdrs = ["Dialect/Utils.h"],
    deps = [
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:SideEffectInterfaces",
    ],
)

cc_library(
    name = "EnzymeXLACanonicalizers",
    srcs = [],
    hdrs = ["Dialect/Canonicalizers.h"],
    deps = [
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMDialect",
        "@stablehlo//:stablehlo_ops",
    ],
)

cc_library(
    name = "Polymer",
    srcs = [
        "polymer/mlir/lib/Conversion/Polymer/Support/IslScop.cc",
        "polymer/mlir/lib/Conversion/Polymer/Support/ScatteringUtils.cc",
        "polymer/mlir/lib/Conversion/Polymer/Support/ScopStmt.cc",
        "polymer/mlir/lib/Conversion/Polymer/Support/Utils.cc",
        "polymer/mlir/lib/Conversion/Polymer/Support/Polly.cc",
        "polymer/mlir/lib/Conversion/Polymer/Target/ISL/ConvertToISL.cc",
        "polymer/mlir/lib/Conversion/Polymer/Transforms/AnnotateScop.cc",
        "polymer/mlir/lib/Conversion/Polymer/Transforms/ExtractScopStmt.cc",
        "polymer/mlir/lib/Conversion/Polymer/Transforms/IslExternalTransform.cc",
        "polymer/mlir/lib/Conversion/Polymer/Transforms/LoopAnnotate.cc",
        "polymer/mlir/lib/Conversion/Polymer/Transforms/LoopExtract.cc",
        "polymer/mlir/lib/Conversion/Polymer/Transforms/Reg2Mem.cc",
        "polymer/mlir/lib/Conversion/Polymer/Transforms/ScopStmtOpt.cc",
        #"polymer/mlir/lib/Conversion/Polymer/Support/OslScop.cc",
        #"polymer/mlir/lib/Conversion/Polymer/Support/OslScopStmtOpSet.cc",
        #"polymer/mlir/lib/Conversion/Polymer/Support/OslSymbolTable.cc",
        #"polymer/mlir/lib/Conversion/Polymer/Target/OpenScop/ConvertFromOpenScop.cc",
        #"polymer/mlir/lib/Conversion/Polymer/Target/OpenScop/ConvertToOpenScop.cc",
        #"polymer/mlir/lib/Conversion/Polymer/Transforms/FoldSCFIf.cc",
        #"polymer/mlir/lib/Conversion/Polymer/Transforms/PlutoTransform.cc",
    ],
    hdrs = glob([
        "polymer/mlir/include/**/*.h",
    ]),
    copts = [
        "-Werror=implicit-fallthrough",
        "-Werror=switch",
        "-Werror=unused-variable",
        "-Werror=unused-result",
        "-Werror=unused-but-set-variable",
        "-Werror=return-type",
        "-Werror=unused-result",
    ],
    strip_include_prefix = "polymer/mlir/include/",
    visibility = ["//visibility:public"],
    deps = [
        ":EnzymeHLOPatternsIncGen",
        ":EnzymeXLAAttrsIncGen",
        ":EnzymeXLACanonicalizers",
        ":EnzymeXLADialect",
        ":EnzymeXLADialectUtils",
        ":EnzymeXLAOpsIncGen",
        ":EnzymeXLAPassesIncGen",
        "//src/external/isl:Isl",
        "//src/external/polly:Polly",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/strings",
        "@enzyme//:EnzymeMLIR",
        "@jax//jaxlib/gpu:triton_cc_proto",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:ExecutionEngine",
        "@llvm-project//llvm:IPO",
        "@llvm-project//llvm:InstCombine",
        "@llvm-project//llvm:OrcJIT",
        "@llvm-project//llvm:OrcTargetProcess",
        "@llvm-project//llvm:Passes",
        "@llvm-project//llvm:Scalar",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AffineAnalysis",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:AffineToStandard",
        "@llvm-project//mlir:AffineTransforms",
        "@llvm-project//mlir:AffineUtils",
        "@llvm-project//mlir:Analysis",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ArithToLLVM",
        "@llvm-project//mlir:ArithUtils",
        "@llvm-project//mlir:AsyncDialect",
        "@llvm-project//mlir:BytecodeOpInterface",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:CommonFolders",
        "@llvm-project//mlir:ComplexDialect",
        "@llvm-project//mlir:ControlFlowDialect",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:ControlFlowToLLVM",
        "@llvm-project//mlir:ControlFlowToSCF",
        "@llvm-project//mlir:DLTIDialect",
        "@llvm-project//mlir:FromLLVMIRTranslation",
        "@llvm-project//mlir:FromLLVMIRTranslationRegistration",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncToLLVM",
        "@llvm-project//mlir:FuncTransforms",
        "@llvm-project//mlir:FunctionInterfaces",
        "@llvm-project//mlir:GPUCommonTransforms",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:GPUPipelines",
        "@llvm-project//mlir:GPUToGPURuntimeTransforms",
        "@llvm-project//mlir:GPUToNVVMTransforms",
        "@llvm-project//mlir:GPUTransforms",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:IndexToLLVM",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@llvm-project//mlir:InliningUtils",
        "@llvm-project//mlir:LLVMCommonConversion",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:LinalgTransforms",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:MathToLLVM",
        "@llvm-project//mlir:MathToLibm",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:MemRefToLLVM",
        "@llvm-project//mlir:MemRefTransforms",
        "@llvm-project//mlir:MemRefUtils",
        "@llvm-project//mlir:MemorySlotInterfaces",
        "@llvm-project//mlir:NVGPUDialect",
        "@llvm-project//mlir:NVGPUToNVVM",
        "@llvm-project//mlir:NVVMDialect",
        "@llvm-project//mlir:NVVMToLLVM",
        "@llvm-project//mlir:OpenMPDialect",
        "@llvm-project//mlir:OpenMPToLLVM",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:ROCDLDialect",
        "@llvm-project//mlir:ReconcileUnrealizedCasts",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:SCFToControlFlow",
        "@llvm-project//mlir:SCFToOpenMP",
        "@llvm-project//mlir:SCFTransforms",
        "@llvm-project//mlir:SCFUtils",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:ToLLVMIRTranslation",
        "@llvm-project//mlir:ToLLVMIRTranslationRegistration",
        "@llvm-project//mlir:TransformDialect",
        "@llvm-project//mlir:TransformDialectInterfaces",
        "@llvm-project//mlir:TransformDialectTransforms",
        "@llvm-project//mlir:TransformUtils",
        "@llvm-project//mlir:Transforms",
        "@llvm-project//mlir:TranslateLib",
        "@llvm-project//mlir:UBDialect",
        "@llvm-project//mlir:UBToLLVM",
        "@llvm-project//mlir:VectorDialect",
        "@llvm-project//mlir:VectorToLLVM",
        "@llvm-project//mlir:VectorToSCF",
        "@llvm-project//mlir:ViewLikeInterface",
        "@shardy//shardy/dialect/sdy/ir:dialect",
        "@shardy//shardy/dialect/sdy/transforms/propagation:op_sharding_rule_builder",
        "@shardy//shardy/dialect/sdy/transforms/propagation:op_sharding_rule_registry",
        "@stablehlo//:base",
        "@stablehlo//:chlo_ops",
        "@stablehlo//:reference_ops",
        "@stablehlo//:reference_scope",
        "@stablehlo//:reference_types",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:stablehlo_passes",
        "@stablehlo//:stablehlo_type_inference",
        "@triton//:TritonDialects",
        "@triton//:TritonToTritonGPUPasses",
        "@xla//xla/mlir/utils:type_util",
        "@xla//xla/mlir_hlo",
        "@xla//xla/mosaic:tpu_dialect",
        "@zlib",
    ],
)

# A test-only cost backend, "echo", that prices every op at 1 ns.
cc_library(
    name = "EchoCostBackend",
    srcs = ["Dialect/Distributed/CostBackends/Echo/EchoBackend.cpp"],
    deps = [
        ":XLADerivatives",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
    ],
    alwayslink = True,
)

# What the XLA-backed cost backends share: the kernel module as an HLO module,
# and the prices of the items XLA has no model for.
cc_library(
    name = "XlaCommonCostBackend",
    srcs = ["Dialect/Distributed/CostBackends/XlaCommon/XlaCommon.cpp"],
    hdrs = ["Dialect/Distributed/CostBackends/XlaCommon/XlaCommon.h"],
    deps = [
        ":XLADerivatives",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@xla//xla:debug_options_flags",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla:xla_proto_cc",
        "@xla//xla/hlo/ir:hlo",
        "@xla//xla/hlo/translate/mhlo_to_hlo:mlir_hlo_to_hlo",
        "@xla//xla/service:hlo_cost_analysis",
        "@xla//xla/service:hlo_module_config",
        "@xla//xla/service:hlo_proto_cc",
    ],
)

cc_library(
    name = "XlaGpuCostBackend",
    srcs = ["Dialect/Distributed/CostBackends/XlaGpu/XlaGpuBackend.cpp"],
    # Builds only under --config=cuda_cost_backend, so that a wildcard build
    # without it skips the target.
    target_compatible_with = select({
        ":cost_backend_xla_gpu_enabled": [],
        "//conditions:default": ["@platforms//:incompatible"],
    }),
    deps = [
        ":XLADerivatives",
        ":XlaCommonCostBackend",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@com_google_absl//absl/time",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:Support",
        "@xla//xla:shape_util",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla:xla_proto_cc",
        "@xla//xla/backends/gpu/autotuner:factory_cuda",
        "@xla//xla/backends/gpu/cost_model:gpu_hlo_cost_analysis",
        "@xla//xla/backends/gpu/cost_model:gpu_performance_model",
        "@xla//xla/backends/gpu/cost_model:gpu_performance_model_base",
        "@xla//xla/backends/gpu/target_config",
        "@xla//xla/hlo/ir:hlo",
        "@xla//xla/service:algorithm_util",
        "@xla//xla/service:compiler",
        "@xla//xla/service:gpu_topology",
        "@xla//xla/service:hlo_cost_analysis",
        "@xla//xla/service/gpu:backend_configs_cc",
        "@xla//xla/service/gpu:cublas_cudnn",
        "@xla//xla/service/gpu:nvptx_compiler_impl",
        "@xla//xla/stream_executor:device_description",
        "@xla//xla/stream_executor:device_description_proto_cc",
    ],
    alwayslink = True,
)

cc_library(
    name = "XLADerivatives",
    srcs = glob(
        [
            "Analysis/*.cpp",
            "Implementations/*.cpp",
            "Passes/*.cpp",
            "Passes/Distributed/*.cpp",
            "Passes/Distributed/Debug/*.cpp",
            "Passes/Tessera/*.cpp",
            "Passes/Comm/*.cpp",
            "Dialect/*.cpp",
            "Dialect/Axis/*.cpp",
            "Dialect/Distributed/*.cpp",
            "Dialect/Distributed/GrammarKinds/*.cpp",
            "Dialect/Tessera/*.cpp",
        ],
        exclude = [
            "Dialect/Utils.cpp",
            "Dialect/Ops.cpp",
            "Dialect/Dialect.cpp",
        ],
    ) + [
        "Utils.cpp",
    ],
    hdrs = glob([
        "Analysis/*.h",
        "Implementations/*.h",
        "Passes/*.h",
        "Passes/Distributed/*.h",
        "Passes/Tessera/*.h",
        "Passes/Comm/*.h",
        "Dialect/*.h",
        "Dialect/Axis/*.h",
        "Dialect/Distributed/*.h",
        "Dialect/Distributed/GrammarKinds/*.h",
        "Dialect/Tessera/*.h",
    ]) + [
        "Utils.h",
    ],
    copts = [
        "-Werror=implicit-fallthrough",
        "-Werror=switch",
        "-Werror=unused-variable",
        "-Werror=unused-result",
        "-Werror=unused-but-set-variable",
        "-Werror=return-type",
        "-Werror=unused-result",
    ] + triton_copts + if_cuda(["-DENZYMEJAX_CUDA=1"]),
    visibility = ["//visibility:public"],
    deps = [
        ":AxisDialectIncGen",
        ":AxisInterfacesIncGen",
        ":AxisOpsIncGen",
        ":AxisTypeInterfacesIncGen",
        ":AxisTypesIncGen",
        ":CheckedRewrite",
        ":CommPassesIncGen",
        ":CudaTileExtDialect",
        ":DistributedAttrDefsIncGen",
        ":DistributedDialectIncGen",
        ":DistributedInterfacesIncGen",
        ":DistributedOpsIncGen",
        ":DistributedPassesIncGen",
        ":DistributedTypeInterfacesIncGen",
        ":DistributedTypesIncGen",
        ":EnzymeHLOPatternsIncGen",
        ":EnzymeXLAAttrsIncGen",
        ":EnzymeXLACanonicalizers",
        ":EnzymeXLADialectUtils",
        ":EnzymeXLAOpsIncGen",
        ":EnzymeXLAPassesIncGen",
        ":LowerEnzymeXLAMathPatternsIncGen",
        ":MosaicExtDialect",
        ":Polymer",
        ":RaisingTransformOps",
        ":RaisingTransformOpsImplIncGen",
        ":RaisingTransformOpsIncGen",
        ":RaisingTransformPatternsIncGen",
        ":StablehloOptPatternsIncGen",
        ":TesseraAttrsIncGen",
        ":TesseraDialectIncGen",
        ":TesseraOpsIncGen",
        ":TesseraPassesIncGen",
        ":TritonExtDialect",
        ":chlo-derivatives",
        ":enzymexla-derivatives",
        ":mhlo-derivatives",
        ":stablehlo-derivatives",
        ":triton-derivatives",
        "//src/enzyme_ad/jax/Dialect/Comm:CommDialect",
        "//src/external/isl:Isl",
        "//src/external/polly:Polly",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",
        "@enzyme//:EnzymeMLIR",
        "@jax//jaxlib/gpu:triton_cc_proto",
        "@llvm-project//llvm:Analysis",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:ExecutionEngine",
        "@llvm-project//llvm:IPO",
        "@llvm-project//llvm:InstCombine",
        "@llvm-project//llvm:OrcJIT",
        "@llvm-project//llvm:OrcTargetProcess",
        "@llvm-project//llvm:Passes",
        "@llvm-project//llvm:Scalar",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AMDGPUDialect",
        "@llvm-project//mlir:AMDGPUToROCDL",
        "@llvm-project//mlir:AMDGPUUtils",
        "@llvm-project//mlir:AffineAnalysis",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:AffineToStandard",
        "@llvm-project//mlir:AffineTransforms",
        "@llvm-project//mlir:AffineUtils",
        "@llvm-project//mlir:Analysis",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ArithToLLVM",
        "@llvm-project//mlir:ArithUtils",
        "@llvm-project//mlir:AsmParser",
        "@llvm-project//mlir:AsyncDialect",
        "@llvm-project//mlir:BytecodeOpInterface",
        "@llvm-project//mlir:BytecodeWriter",
        "@llvm-project//mlir:CallOpInterfaces",
        "@llvm-project//mlir:CommonFolders",
        "@llvm-project//mlir:ComplexDialect",
        "@llvm-project//mlir:ControlFlowDialect",
        "@llvm-project//mlir:ControlFlowInterfaces",
        "@llvm-project//mlir:ControlFlowToLLVM",
        "@llvm-project//mlir:ControlFlowToSCF",
        "@llvm-project//mlir:DLTIDialect",
        "@llvm-project//mlir:DataLayoutInterfaces",
        "@llvm-project//mlir:DialectUtils",
        "@llvm-project//mlir:FromLLVMIRTranslation",
        "@llvm-project//mlir:FromLLVMIRTranslationRegistration",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncToLLVM",
        "@llvm-project//mlir:FuncTransforms",
        "@llvm-project//mlir:FunctionInterfaces",
        "@llvm-project//mlir:GPUCommonTransforms",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:GPUPipelines",
        "@llvm-project//mlir:GPUToGPURuntimeTransforms",
        "@llvm-project//mlir:GPUToNVVMTransforms",
        "@llvm-project//mlir:GPUToROCDLTransforms",
        "@llvm-project//mlir:GPUTransforms",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:IndexToLLVM",
        "@llvm-project//mlir:InferTypeOpInterface",
        "@llvm-project//mlir:InliningUtils",
        "@llvm-project//mlir:LLVMCommonConversion",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:LinalgTransforms",
        "@llvm-project//mlir:LoopLikeInterface",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:MathToLLVM",
        "@llvm-project//mlir:MathToLibm",
        "@llvm-project//mlir:MathToNVVM",
        "@llvm-project//mlir:MathToROCDL",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:MemRefToLLVM",
        "@llvm-project//mlir:MemRefTransforms",
        "@llvm-project//mlir:MemRefUtils",
        "@llvm-project//mlir:MemorySlotInterfaces",
        "@llvm-project//mlir:MemorySlotUtils",
        "@llvm-project//mlir:NVGPUDialect",
        "@llvm-project//mlir:NVGPUToNVVM",
        "@llvm-project//mlir:NVVMDialect",
        "@llvm-project//mlir:NVVMToLLVM",
        "@llvm-project//mlir:OpenMPDialect",
        "@llvm-project//mlir:OpenMPToLLVM",
        "@llvm-project//mlir:PDLDialect",
        "@llvm-project//mlir:PDLInterpDialect",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:QuantOps",
        "@llvm-project//mlir:ROCDLDialect",
        "@llvm-project//mlir:ReconcileUnrealizedCasts",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:SCFToControlFlow",
        "@llvm-project//mlir:SCFToOpenMP",
        "@llvm-project//mlir:SCFTransforms",
        "@llvm-project//mlir:SCFUtils",
        "@llvm-project//mlir:SideEffectInterfaces",
        "@llvm-project//mlir:Support",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:ToLLVMIRTranslation",
        "@llvm-project//mlir:ToLLVMIRTranslationRegistration",
        "@llvm-project//mlir:TransformDialect",
        "@llvm-project//mlir:TransformDialectInterfaces",
        "@llvm-project//mlir:TransformDialectTransforms",
        "@llvm-project//mlir:TransformUtils",
        "@llvm-project//mlir:Transforms",
        "@llvm-project//mlir:TranslateLib",
        "@llvm-project//mlir:UBDialect",
        "@llvm-project//mlir:UBToLLVM",
        "@llvm-project//mlir:VectorDialect",
        "@llvm-project//mlir:VectorToLLVM",
        "@llvm-project//mlir:VectorToSCF",
        "@llvm-project//mlir:ViewLikeInterface",
        "@shardy//shardy/dialect/sdy/ir:dialect",
        "@shardy//shardy/dialect/sdy/transforms/export:passes",
        "@shardy//shardy/dialect/sdy/transforms/import:passes",
        "@shardy//shardy/dialect/sdy/transforms/propagation:op_sharding_rule_registry",
        "@shardy//shardy/dialect/sdy/transforms/propagation:op_sharding_rule_builder",
        "@stablehlo//:base",
        "@stablehlo//:chlo_ops",
        "@stablehlo//:reference_ops",
        "@stablehlo//:reference_scope",
        "@stablehlo//:reference_types",
        "@stablehlo//:replica_group_utils",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:stablehlo_passes",
        "@stablehlo//:stablehlo_type_inference",
    ] + if_triton_passes + [
        "@xla//xla/mlir/utils:type_util",
        "@xla//xla/mlir_hlo",
        "@xla//xla/mosaic:tpu_dialect",
        "@zlib",
    ] + if_z3 + if_cuda([
        "@local_config_cuda//cuda:cuda_headers",
        "@local_config_nccl//:nccl_headers",
        "@xla//xla/tsl/cuda:cudart",
    ]),
)

cc_library(
    name = "RegistryUtils",
    srcs = ["RegistryUtils.cpp"],
    hdrs = glob([
        "Implementations/*.h",
        "Passes/*.h",
    ]) + [
        "RegistryUtils.h",
    ],
    copts = triton_copts + z3_copts,
    deps = [
               ":TransformOps",
               ":XLADerivatives",
               ":CudaTileExtDialect",
               ":TritonExtDialect",
               ":EnzymeXLAPassesIncGen",
               "@com_google_protobuf//:protobuf",
               "@tsl//tsl/platform:env",
               "@tsl//tsl/platform:env_impl",
               "@xla//xla:xla_data_proto_cc_impl",
               "@xla//xla:xla_proto_cc_impl",
               "@xla//xla/tsl/platform:env",
               "@xla//xla/tsl/platform:errors",
               "@xla//xla/service:hlo_proto_cc_impl",
               "@xla//xla/service:metrics_proto_cc_impl",
               "@com_google_absl//absl/status:statusor",

               # MHLO stuff.
               "@xla//xla/mlir_hlo",
               "@xla//xla/mlir_hlo:stablehlo_extension_passes",
               "@xla//xla/mlir_hlo:mhlo_passes",
               "@xla//xla/hlo/translate/mhlo_to_hlo:mlir_hlo_to_hlo",
               "@xla//xla/hlo/ir:hlo",

               # MLIR dialects and parser.
               "@llvm-project//llvm:Support",
               "@llvm-project//mlir:UBDialect",
               "@llvm-project//mlir:ArithDialect",
               "@llvm-project//mlir:ArithTransforms",
               "@llvm-project//mlir:ComplexDialect",
               "@llvm-project//mlir:ConversionPasses",
               "@llvm-project//mlir:IR",
               "@llvm-project//mlir:FuncDialect",
               "@llvm-project//mlir:FuncExtensions",
               "@llvm-project//mlir:SparseTensorDialect",
               "@llvm-project//mlir:TensorDialect",
               "@llvm-project//mlir:LLVMIRTransforms",
               "@llvm-project//mlir:NVVMTarget",
               "@llvm-project//mlir:ROCDLTarget",
               "@llvm-project//mlir:LinalgTransformOps",
               "@llvm-project//mlir:Parser",
               "@llvm-project//mlir:Pass",
               "@llvm-project//mlir:LLVMToLLVMIRTranslation",
               "@llvm-project//mlir:NVVMToLLVMIRTranslation",
               "@llvm-project//mlir:ROCDLToLLVMIRTranslation",
               "@llvm-project//mlir:ArithToLLVM",
               "@llvm-project//mlir:ComplexToLLVM",
               "@llvm-project//mlir:IndexToLLVM",
               "@llvm-project//mlir:ControlFlowToLLVM",
               "@llvm-project//mlir:ConvertToLLVM",
               "@llvm-project//mlir:FuncToLLVM",
               "@llvm-project//mlir:MathToLLVM",
               "@llvm-project//mlir:MemRefToLLVM",
               "@llvm-project//mlir:NVVMToLLVM",
               "@llvm-project//mlir:OpenMPToLLVM",
               "@llvm-project//mlir:UBToLLVM",
               "@llvm-project//mlir:VectorToLLVM",
               "@llvm-project//mlir:AffineDialect",
               "@llvm-project//mlir:AffineTransforms",
               "@llvm-project//mlir:AsyncDialect",
               "@llvm-project//mlir:ControlFlowDialect",
               "@llvm-project//mlir:DLTIDialect",
               "@llvm-project//mlir:GPUDialect",
               "@llvm-project//mlir:GPUNVVMTransforms",
               "@llvm-project//mlir:GPUROCDLTransforms",
               "@llvm-project//mlir:GPUTransforms",
               "@llvm-project//mlir:NVVMDialect",
               "@llvm-project//mlir:ROCDLDialect",
               "@llvm-project//mlir:LinalgDialect",
               "@llvm-project//mlir:MathDialect",
               "@llvm-project//mlir:MemRefDialect",
               "@llvm-project//mlir:OpenMPDialect",
               "@llvm-project//mlir:SCFDialect",
               "@llvm-project//mlir:TransformDialect",
               "@llvm-project//mlir:TransformDialectTransforms",
               "@llvm-project//mlir:VectorDialect",
               "@llvm-project//mlir:NVGPUDialect",
               "@llvm-project//mlir:BuiltinToLLVMIRTranslation",
               "@llvm-project//mlir:GPUToLLVMIRTranslation",
               "@llvm-project//mlir:OpenMPToLLVMIRTranslation",
               "@llvm-project//mlir:LLVMIRToLLVMTranslation",
               "@llvm-project//mlir:LLVMIRToNVVMTranslation",
               "@llvm-project//mlir:LLVMDialect",
               "@llvm-project//mlir:LLVMCommonConversion",
               "@llvm-project//mlir:Transforms",
               "@llvm-project//mlir:PDLDialect",
           ] + if_triton +
           if_z3 + [
        # Shardy stuff
        "@shardy//shardy/dialect/sdy/ir:dialect",
        "@shardy//shardy/dialect/sdy/transforms/propagation:op_sharding_rule_builder",

        # XLA stuff
        "@xla//xla/mlir_hlo:all_passes",
        "@xla//xla:printer",

        # EnzymeMLIR
        "@enzyme//:EnzymeMLIR",
        "@enzyme//:LLVMExtDialect",

        # Mosaic
        ":MosaicExtDialect",
        "@xla//xla/mosaic:tpu_dialect",
        "@xla//xla/mosaic:tpu_serde_pass",

        # SHLO
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:chlo_ops",
        "@stablehlo//:linalg_passes",
        "@stablehlo//:tosa_passes",
        "@stablehlo//:stablehlo_passes",
        "@stablehlo//:stablehlo_passes_optimization",

        # Shardy
        "@shardy//shardy/dialect/sdy/transforms:passes",
        "@shardy//shardy/dialect/sdy/transforms/propagation:passes",
        "@shardy//shardy/dialect/sdy/transforms/export:passes",
        "@shardy//shardy/dialect/sdy/transforms/import:passes",
        "@xla//xla/service/spmd/shardy/stablehlo_round_trip:export_shardings",
        "@xla//xla/service/spmd/shardy/stablehlo_round_trip:stablehlo_import",
        "@xla//xla/service/spmd/shardy/stablehlo_round_trip:stablehlo_export",
        "@xla//xla/service/spmd/shardy/sdy_round_trip:pipelines",

        # CUDA Tile
        "@cuda_tile//:CudaTileDialect",
        "@cuda_tile//:CudaTileTransforms",

        # Comm dialect
        "//src/enzyme_ad/jax/Dialect/Comm:CommDialect",
    ],
)

cc_library(
    name = "compile_with_xla",
    srcs = ["compile_with_xla.cc"],
    hdrs = ["compile_with_xla.h"],
    copts = [
        "-Wno-implicit-fallthrough",
        "-Wno-non-virtual-dtor",
        "-Wno-pessimizing-move",
        "-Wno-unused-result",
        "-Wno-unused-variable",
        "-Wno-vla-cxx-extension",
    ],
    deps = [
        ":XLADerivatives",
        ":TransformOps",
        ":RegistryUtils",
        "@com_google_protobuf//:protobuf",
        "@tsl//tsl/platform:env",
        "@tsl//tsl/platform:env_impl",
        "@xla//xla/client:client_library",
        "@xla//xla/client:local_client",
        "@xla//xla/service",
        "@xla//xla/service:executable",
        "@xla//xla/service:local_service",
        "@xla//xla/service:local_service_utils",
        "@xla//xla/service/cpu:cpu_executable",
        "@xla//xla/service/cpu:backend_config_proto_cc",
        "@xla//xla/service:hlo_proto_cc",
        "@xla//xla/service:hlo_proto_cc_impl",
        "@xla//xla/hlo/translate/mhlo_to_hlo:type_to_shape",
        "@xla//xla:xla_data_proto_cc",
        "@xla//xla:xla_data_proto_cc_impl",
        "@xla//xla:xla_proto_cc",
        "@xla//xla:xla_proto_cc_impl",
        "@xla//xla/service/cpu:cpu_compiler_pure",
        "@xla//xla/service:compiler",
        "@xla//xla/service:hlo_module_util",
        "@xla//xla/service:hlo_proto_util",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:chlo_ops",

        # Make CPU target available to XLA.
        "@xla//xla/service:cpu_plugin",

        # MHLO stuff.
        "@xla//xla/mlir_hlo",
        "@xla//xla/hlo/translate/mhlo_to_hlo:mlir_hlo_to_hlo",
        "@xla//xla/hlo/ir:hlo",

        # MLIR dialects and parser.
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:UBDialect",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:ComplexDialect",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:SparseTensorDialect",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:LLVMIRTransforms",
        "@llvm-project//mlir:NVVMTarget",
        "@llvm-project//mlir:LinalgTransformOps",
        "@llvm-project//mlir:Parser",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:LLVMToLLVMIRTranslation",
        "@llvm-project//mlir:NVVMToLLVMIRTranslation",
        "@llvm-project//mlir:ArithToLLVM",
        "@llvm-project//mlir:ComplexToLLVM",
        "@llvm-project//mlir:IndexToLLVM",
        "@llvm-project//mlir:ControlFlowToLLVM",
        "@llvm-project//mlir:ConvertToLLVM",
        "@llvm-project//mlir:FuncToLLVM",
        "@llvm-project//mlir:MathToLLVM",
        "@llvm-project//mlir:MemRefToLLVM",
        "@llvm-project//mlir:NVVMToLLVM",
        "@llvm-project//mlir:OpenMPToLLVM",
        "@llvm-project//mlir:UBToLLVM",
        "@llvm-project//mlir:VectorToLLVM",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:AsyncDialect",
        "@llvm-project//mlir:ControlFlowDialect",
        "@llvm-project//mlir:DLTIDialect",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:NVVMDialect",
        "@llvm-project//mlir:LinalgDialect",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:OpenMPDialect",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:TransformDialect",
        "@llvm-project//mlir:VectorDialect",
        "@llvm-project//mlir:NVGPUDialect",
        "@llvm-project//mlir:BuiltinToLLVMIRTranslation",
        "@llvm-project//mlir:GPUToLLVMIRTranslation",
        "@llvm-project//mlir:OpenMPToLLVMIRTranslation",
        "@llvm-project//mlir:LLVMIRToLLVMTranslation",
        "@llvm-project//mlir:LLVMIRToNVVMTranslation",

        # Shardy stuff
        "@shardy//shardy/dialect/sdy/ir:dialect",
        "@shardy//shardy/dialect/sdy/transforms/propagation:op_sharding_rule_builder",

        # XLA stuff
        "@xla//xla/mlir_hlo:all_passes",
        "@xla//xla:printer",

        # EnzymeMLIR
        "@enzyme//:EnzymeMLIR",
        "@com_google_absl//absl/status",
        "@com_google_absl//absl/status:statusor",

        # Mosaic
        "@xla//xla/mosaic:tpu_dialect",
    ],
)

pybind_extension(
    name = "enzyme_call",
    srcs = [
        "enzyme_call.cc",
    ],
    copts = [
        "-Wno-implicit-fallthrough",
        "-Wno-non-virtual-dtor",
        "-Wno-pessimizing-move",
        "-Wno-unused-result",
        "-Wno-unused-variable",
        "-Wno-vla-cxx-extension",
    ],
    linkopts = select({
        "@platforms//os:macos": [
            "-undefined",
            "dynamic_lookup",
        ],
        "//conditions:default": [],
    }),
    visibility = ["//visibility:public"],
    deps = [
        ":CInterface",
        ":RegistryUtils",
        ":TransformOps",
        ":XLADerivatives",
        ":clang_compile",
        ":compile_with_xla",
        ":cpu",
        ":gpu",
        ":xla_ffi",
        "@com_google_absl//absl/status:statusor",
        "@enzyme//:EnzymeMLIR",
        "@enzyme//:EnzymeStatic",
        "@llvm-project//llvm:Core",
        "@llvm-project//llvm:ExecutionEngine",
        "@llvm-project//llvm:IRReader",
        "@llvm-project//llvm:OrcJIT",
        "@llvm-project//llvm:OrcTargetProcess",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:AllPassesAndDialects",
        "@llvm-project//mlir:ArithToLLVM",
        "@llvm-project//mlir:ArithTransforms",
        "@llvm-project//mlir:AsyncDialect",
        "@llvm-project//mlir:AsyncTransforms",
        "@llvm-project//mlir:BufferizationPipelines",
        "@llvm-project//mlir:BufferizationTransforms",
        "@llvm-project//mlir:BuiltinToLLVMIRTranslation",
        "@llvm-project//mlir:CAPIIR",
        "@llvm-project//mlir:ComplexDialect",
        "@llvm-project//mlir:ComplexToLLVM",
        "@llvm-project//mlir:ControlFlowDialect",
        "@llvm-project//mlir:ControlFlowToLLVM",
        "@llvm-project//mlir:ConversionPasses",
        "@llvm-project//mlir:ConvertToLLVM",
        "@llvm-project//mlir:DLTIDialect",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FuncExtensions",
        "@llvm-project//mlir:FuncToLLVM",
        "@llvm-project//mlir:GPUDialect",
        "@llvm-project//mlir:GPUToLLVMIRTranslation",
        "@llvm-project//mlir:IndexToLLVM",
        "@llvm-project//mlir:LLVMIRToLLVMTranslation",
        "@llvm-project//mlir:LLVMIRToNVVMTranslation",
        "@llvm-project//mlir:LLVMIRTransforms",
        "@llvm-project//mlir:LLVMToLLVMIRTranslation",
        "@llvm-project//mlir:LinalgDialect",
        "@llvm-project//mlir:LinalgTransformOps",
        "@llvm-project//mlir:LinalgTransforms",
        "@llvm-project//mlir:MLIRBindingsPythonHeaders",
        "@llvm-project//mlir:MathDialect",
        "@llvm-project//mlir:MathToLLVM",
        "@llvm-project//mlir:MemRefDialect",
        "@llvm-project//mlir:MemRefToLLVM",
        "@llvm-project//mlir:MemRefTransforms",
        "@llvm-project//mlir:NVGPUDialect",
        "@llvm-project//mlir:NVVMDialect",
        "@llvm-project//mlir:NVVMTarget",
        "@llvm-project//mlir:NVVMToLLVM",
        "@llvm-project//mlir:NVVMToLLVMIRTranslation",
        "@llvm-project//mlir:OpenMPDialect",
        "@llvm-project//mlir:OpenMPToLLVM",
        "@llvm-project//mlir:OpenMPToLLVMIRTranslation",
        "@llvm-project//mlir:RegisterAllPasses",
        "@llvm-project//mlir:SCFDialect",
        "@llvm-project//mlir:ShapeTransforms",
        "@llvm-project//mlir:SparseTensorDialect",
        "@llvm-project//mlir:TensorDialect",
        "@llvm-project//mlir:TransformDialect",
        "@llvm-project//mlir:UBDialect",
        "@llvm-project//mlir:UBToLLVM",
        "@llvm-project//mlir:VectorDialect",
        "@llvm-project//mlir:VectorToLLVM",
        "@nanobind",
        "@shardy//shardy/dialect/sdy/ir:dialect",
        "@shardy//shardy/dialect/sdy/transforms/propagation:op_sharding_rule_builder",
        "@stablehlo//:chlo_ops",
        "@stablehlo//:stablehlo_ops",
        "@stablehlo//:stablehlo_passes",
        "@tsl//tsl/platform:env",
        "@tsl//tsl/platform:env_impl",
        "@xla//xla/hlo/ir:hlo",
        "@xla//xla/mlir_hlo",
        "@xla//xla/mlir_hlo:all_passes",
        "@xla//xla/mlir_hlo:deallocation_passes",
        "@xla//xla/service:buffer_assignment_proto_cc_impl",
        "@xla//xla/service/cpu:cpu_executable",
        "@xla//xla/stream_executor:device_description_proto_cc_impl",
        "@xla//xla/stream_executor:stream_executor_impl",
        "@xla//xla/stream_executor/cuda:cuda_compute_capability_proto_cc_impl",
        "@xla//xla/tsl/profiler/backends/cpu:annotation_stack_impl",
    ],
)

cc_library(
    name = "Perfify",
    srcs = glob([
        "Dialect/Perfify/*.cpp",
        "Passes/Perfify/*.cpp",
    ]),
    hdrs = glob([
        "Passes/Perfify/*.h",
        "Dialect/Perfify/*.h",
    ]),
    copts = [
        "-Werror=implicit-fallthrough",
        "-Werror=switch",
        "-Werror=unused-variable",
        "-Werror=unused-result",
        "-Werror=unused-but-set-variable",
        "-Werror=return-type",
        "-Werror=unused-result",
    ],
    deps = [
        ":PerfifyAttributesIncGen",
        ":PerfifyDialectIncGen",
        ":PerfifyEnumsIncGen",
        ":PerfifyOpsIncGen",
        ":PerfifyPassesIncGen",
        ":PerfifyTypesIncGen",
        "@llvm-project//llvm:Support",
        "@llvm-project//mlir:AffineDialect",
        "@llvm-project//mlir:ArithDialect",
        "@llvm-project//mlir:BytecodeOpInterface",
        "@llvm-project//mlir:FuncDialect",
        "@llvm-project//mlir:FunctionInterfaces",
        "@llvm-project//mlir:IR",
        "@llvm-project//mlir:LLVMDialect",
        "@llvm-project//mlir:LoopLikeInterface",
        "@llvm-project//mlir:Pass",
        "@llvm-project//mlir:SCFDialect",
        "@stablehlo//:stablehlo_ops",
        "@z3//:z3_static",
    ],
)
