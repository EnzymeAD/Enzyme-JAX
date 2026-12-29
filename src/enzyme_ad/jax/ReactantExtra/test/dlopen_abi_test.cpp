// Dynamic library (dlopen/dlsym) C ABI contract test for libReactantExtra.so.

#include "absl/debugging/leak_check.h"
#include <gtest/gtest.h>

#include <dlfcn.h>
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#include <sys/mman.h>
#endif
#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// Opaque C++ runtime handle passed across dynamically resolved C ABI calls.
// Kept at global scope so function pointer types match the exported C ABI in
// libReactantExtra.so under indirect-call CFI.
struct LinkableRuntime;

// Minimal opaque C-API handles matching the MLIR C-API layout so the test can
// invoke libReactantExtra.so without linking against MLIR or ReactantExtra.
struct MlirContext {
  void *ptr;
};
struct MlirDialectRegistry {
  void *ptr;
};
struct MlirModule {
  void *ptr;
};
struct MlirOperation {
  void *ptr;
};
struct MlirLocation {
  const void *ptr;
};
struct MlirDiagnostic {
  void *ptr;
};
struct MlirDialectHandle {
  const void *ptr;
};
struct MlirPass {
  void *ptr;
};
struct MlirExternalPass {
  void *ptr;
};
struct MlirPassManager {
  void *ptr;
};
struct MlirOpPassManager {
  void *ptr;
};
struct MlirTypeID {
  const void *ptr;
};
struct MlirTypeIDAllocator {
  void *ptr;
};
struct MlirLogicalResult {
  int8_t value;
};
struct MlirStringRef {
  const char *data;
  size_t length;
};
using MlirStringCallback = void (*)(MlirStringRef, void *);
using MlirDiagnosticHandlerID = uint64_t;
using MlirDiagnosticHandler = MlirLogicalResult (*)(MlirDiagnostic, void *);
struct ReactantMlirStringCallbackData {
  MlirStringCallback callback;
  void *userData;
};
struct MlirExternalPassCallbacks {
  void (*construct)(void *userData);
  void (*destruct)(void *userData);
  MlirLogicalResult (*initialize)(MlirContext ctx, void *userData);
  void *(*clone)(void *userData);
  void (*run)(MlirOperation op, MlirExternalPass pass, void *userData);
};

// Locates libReactantExtra.so in the test runfiles tree across Google3 and OSS
// Bazel layouts. Returns an empty string if the shared library is not found.
static std::string findLibReactantExtraPath() {
  std::vector<std::string> candidates = {
      "src/enzyme_ad/jax/ReactantExtra/libReactantExtra.so",
      "../enzyme_ad/src/enzyme_ad/jax/ReactantExtra/libReactantExtra.so",
  };
  const char *test_srcdir = std::getenv("TEST_SRCDIR");
  const char *test_workspace = std::getenv("TEST_WORKSPACE");
  if (test_srcdir != nullptr && test_workspace != nullptr) {
    std::string base =
        std::string(test_srcdir) + "/" + std::string(test_workspace) + "/";
    candidates.push_back(base +
                         "src/enzyme_ad/jax/ReactantExtra/libReactantExtra.so");
  }
  for (const std::string &path : candidates) {
    if (access(path.c_str(), R_OK) == 0)
      return path;
  }
  return "";
}

namespace {

// Test fixture that loads libReactantExtra.so once via dlopen and provides
// typed symbol resolution via dlsym.
class DlopenAbiTest : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    shared_library_path_ = findLibReactantExtraPath();
    ASSERT_FALSE(shared_library_path_.empty())
        << "Could not locate libReactantExtra.so in runfiles.";
    dlerror();
    handle_ = dlopen(shared_library_path_.c_str(), RTLD_NOW | RTLD_LOCAL);
    const char *error = dlerror();
    ASSERT_NE(handle_, nullptr) << "dlopen(" << shared_library_path_
                                << ") failed: " << (error ? error : "unknown");

    // InitializeLogs performs one-time process/logging setup inside the
    // dynamically loaded shared library whose internal static state outlives
    // individual tests.
    absl::LeakCheckDisabler disabler;
    auto initialize_logs =
        reinterpret_cast<void (*)()>(dlsym(handle_, "InitializeLogs"));
    ASSERT_NE(initialize_logs, nullptr);
    initialize_logs();
  }

  // Resolves `name` in `handle_` and casts it to `FunctionPointer`.
  template <typename FunctionPointer>
  FunctionPointer resolveSymbol(const char *name) {
    dlerror();
    void *symbol = dlsym(handle_, name);
    const char *error = dlerror();
    EXPECT_EQ(error, nullptr)
        << "dlsym(" << name << ") failed: " << (error ? error : "");
    EXPECT_NE(symbol, nullptr) << "Symbol " << name << " resolved to nullptr";
    return reinterpret_cast<FunctionPointer>(symbol);
  }

  // Resolved path to libReactantExtra.so in runfiles.
  static std::string shared_library_path_;
  // Process-wide dlopen handle for libReactantExtra.so.
  static void *handle_;
};

std::string DlopenAbiTest::shared_library_path_;
void *DlopenAbiTest::handle_ = nullptr;

} // namespace

TEST_F(DlopenAbiTest, ExportedCSymbolsAreUnmangledAndResolvable) {
  // clang-format off
  static constexpr const char *kRequiredSymbols[] = {
      "ArrayFromHostBuffer",
      "BufferNDimensions",
      "BufferOnCPU",
      "BufferPrimitiveType",
      "BufferShape",
      "BufferToClient",
      "BufferToDevice",
      "BufferToHost",
      "ClientCompile",
      "ClientCompileWithProto",
      "ClientGetAddressableDevice",
      "ClientGetAddressableDevices",
      "ClientGetDevice",
      "ClientGetDevices",
      "ClientGetPlatformName",
      "ClientNumAddressableDevices",
      "ClientNumDevices",
      "ClientProcessIndex",
      "ConvertLLVMBCToMLIR",
      "ConvertLLVMStrToMLIR",
      "CopyBufferToDevice",
      "CopyFromBuffer",
      "CopyToBuffer",
      "DeviceGetKind",
      "DeviceToClient",
      "ExecutableFree",
      "FreeClient",
      "FreeFuture",
      "FreeHloModule",
      "FutureAwait",
      "FutureIsReady",
      "GetCpuPjrtApi",
      "GetDefaultTargetTriple",
      "HloModuleToString",
      "InitializeLogs",
      "InitializePasses",
      "InitializeRegistry",
      "LinkInModule",
      "MakeCPUClient",
      "MakeClientFromApi",
      "PjRtBufferFree",
      "PjRtBufferGetReadyFuture",
      "PjRtClientLoadSerializedExecutable",
      "PjRtDeviceGetGlobalDeviceId",
      "PjRtDeviceGetLocalDeviceId",
      "PjRtDeviceGetLocalHardwareId",
      "PjRtLoadedExecutableGetClient",
      "PjRtLoadedExecutableGetCompiledMemoryStats",
      "PjRtLoadedExecutableGetHloModules",
      "PjRtLoadedExecutableGetOuputShardings",
      "PjRtLoadedExecutableGetParameterShardings",
      "PjRtLoadedExecutableNumPartitions",
      "PjRtLoadedExecutableNumReplicas",
      "PjRtLoadedExecutableSerialize",
      "ReactantFuncSetArgAttr",
      "ReactantFuncSetResultAttr",
      "ReactantGetCompileOptions",
      "ReactantGetDebugOptions",
      "ReactantLLVMParseCommandLineOptions",
      "ReactantLexMLIR",
      "ReactantThrowError",
      "RegisterCustomCallTarget",
      "RegisterDialects",
      "RegisterEnzymeXLACPUHandler",
      "RegisterEnzymeXLAGPUHandler",
      "SetLogLevel",
      "SetModuleLogLevel",
      "UninitPJRTBuffer",
      "UnsafeBufferPointer",
      "XLAExecute",
      "XLAExecuteSharded",
      "addSdyPropagationPipeline",
      "convertMlirModuleToHloModule",
      "dump_mval",
      "dump_op",
      "dump_string",
      "enzymeActivityAttrGet",
      "enzymeRngDistributionAttrGet",
      "enzymeSupportAttrGet",
      "enzymeSymbolAttrGet",
      "free_hlo_sharding",
      "free_ifrt_memory_kind",
      "free_ifrt_sharding",
      "free_op_sharding",
      "hloComputationGetInstructionsPostOrder",
      "hloComputationInstructionCount",
      "hloComputationToString",
      "hloFusionKindToString",
      "hloInstructionFusedInstructionsComputation",
      "hloInstructionGetFusionKind",
      "hloInstructionGetOpcode",
      "hloInstructionGetToApply",
      "hloInstructionHasToApply",
      "hloInstructionIsFusion",
      "hloInstructionToString",
      "hloModuleGetEntryComputation",
      "hloOpcodeToString",
      "hloShardingFromTensorShardingAttr",
      "hloShardingToTensorShardingAttr",
      "hlo_sharding_check_eq",
      "hlo_sharding_check_eq_ignoring_metadata",
      "hlo_sharding_from_op_sharding",
      "hlo_sharding_is_manual",
      "hlo_sharding_is_maximal",
      "hlo_sharding_is_replicated",
      "hlo_sharding_is_tiled",
      "hlo_sharding_is_tuple",
      "hlo_sharding_is_unknown",
      "hlo_sharding_replicate_on_last_tile_dim",
      "hlo_sharding_tile_assignment_devices",
      "hlo_sharding_tile_assignment_devices_size",
      "hlo_sharding_tile_assignment_dimensions",
      "hlo_sharding_tile_assignment_dimensions_size",
      "hlo_sharding_to_op_sharding",
      "hlo_sharding_to_string",
      "ifrt_ClientGetAddressableDevice",
      "ifrt_ClientGetDevice",
      "ifrt_ClientGetPlatformName",
      "ifrt_ClientProcessIndex",
      "ifrt_CopyArrayToHostBuffer",
      "ifrt_DeviceGetAttribute",
      "ifrt_DeviceGetAttributes",
      "ifrt_DeviceGetAttributesSize",
      "ifrt_DeviceGetDefaultMemory",
      "ifrt_DeviceGetGlobalDeviceId",
      "ifrt_DeviceGetKind",
      "ifrt_DeviceGetLocalHardwareId",
      "ifrt_DeviceGetMemories",
      "ifrt_DeviceGetProcessIndex",
      "ifrt_DeviceIsAddressable",
      "ifrt_DeviceToClient",
      "ifrt_FreeClient",
      "ifrt_MemoryGetMemoryKind",
      "ifrt_MemoryKindToString",
      "ifrt_MemoryKindsAreEqual",
      "ifrt_MemoryToString",
      "ifrt_array_copy_to_host_buffer",
      "ifrt_array_disassemble_into_single_device_arrays",
      "ifrt_array_ndims",
      "ifrt_array_shape",
      "ifrt_array_to_client",
      "ifrt_array_to_sharding",
      "ifrt_client_addressable_device_count",
      "ifrt_client_addressable_devices",
      "ifrt_client_all_devices",
      "ifrt_client_device_count",
      "ifrt_client_devices",
      "ifrt_client_load_serialized_executable",
      "ifrt_client_lookup_addressable_device",
      "ifrt_client_lookup_device",
      "ifrt_client_make_single_shard_array_from_host_buffer",
      "ifrt_compile",
      "ifrt_compile_with_proto",
      "ifrt_copy_array",
      "ifrt_free_array",
      "ifrt_free_future",
      "ifrt_future_await",
      "ifrt_future_is_ready",
      "ifrt_hlo_module_cost_analysis_properties",
      "ifrt_loaded_executable_client",
      "ifrt_loaded_executable_dtor",
      "ifrt_loaded_executable_execute",
      "ifrt_loaded_executable_get_compiled_memory_stats",
      "ifrt_loaded_executable_get_hlo_modules",
      "ifrt_loaded_executable_num_devices",
      "ifrt_loaded_executable_serialize",
      "ifrt_make_pjrt_cpu_client",
      "ifrt_memory_kind_from_string",
      "ifrt_memory_kind_has_value",
      "ifrt_memory_kind_with_optional_memory_space",
      "ifrt_sharding_devices_size",
      "ifrt_sharding_from_xla_hlo_sharding",
      "ifrt_sharding_is_fully_replicated",
      "ifrt_sharding_is_single_device_sharding",
      "ifrt_sharding_to_device_list",
      "ifrt_sharding_to_index_domains",
      "ifrt_sharding_to_string",
      "ifrt_sharding_to_xla_hlo_sharding",
      "mlirContextAppendDialectRegistry",
      "mlirContextCreate",
      "mlirContextDestroy",
      "mlirDialectRegistryCreate",
      "mlirDialectRegistryDestroy",
      "mlirGetFunctionTypeFromOperation",
      "mlirGetParentOfTypeFunctionOp",
      "mlirIsFunctionOpInterface",
      "mlirModuleCreateParse",
      "mlirModuleDestroy",
      "mlirModuleGetOperation",
      "mlirOperationInject",
      "mlirOperationParse",
      "mlirPassManagerCreate",
      "mlirPassManagerDestroy",
      "mlirPassManagerEnableXLATraceTiming",
      "mlirPassManagerRunOnOp",
      "op_sharding_has_iota_reshape_dims",
      "op_sharding_has_iota_transpose_perm",
      "op_sharding_has_last_tile_dims",
      "op_sharding_has_tile_assignment_devices",
      "op_sharding_has_tile_assignment_dimensions",
      "op_sharding_iota_reshape_dims",
      "op_sharding_iota_reshape_dims_size",
      "op_sharding_iota_transpose_perm",
      "op_sharding_iota_transpose_perm_size",
      "op_sharding_is_shard_group",
      "op_sharding_replicate_on_last_tile_dim",
      "op_sharding_tile_assignment_devices",
      "op_sharding_tile_assignment_devices_size",
      "op_sharding_tile_assignment_dimensions",
      "op_sharding_tile_assignment_dimensions_size",
      "op_sharding_to_op_sharding_type",
      "parseAndReturnUnverifiedHloModule",
      "pjrt_device_get_attribute",
      "pjrt_device_get_attributes",
      "pjrt_device_get_attributes_size",
      "pjrt_device_is_addressable",
      "pjrt_device_process_index",
      "pjrt_hlo_module_cost_analysis_properties",
      "reactantXLADeInit",
      "reactantXLAExec",
      "reactantXLAFree",
      "reactantXLAGetClient",
      "reactantXLAGetDevice",
      "reactantXLAInit",
      "reactantXLAMalloc",
      "reactantXLAMemcpy",
      "reactantXLAThrow",
      "reactant_mlir_context_attach_diagnostic_handler",
      "reactant_mlir_create_external_pass",
      "reactant_mlir_string_callback_trampoline",
      "registerEnzymeJaXXLAFFI",
      "registerReactantXLAFFI",
      "sdyMeshAttrGet",
  };
  // clang-format on

  for (const char *symbol_name : kRequiredSymbols) {
    dlerror();
    void *symbol = dlsym(handle_, symbol_name);
    const char *error = dlerror();
    EXPECT_EQ(error, nullptr)
        << "dlsym(" << symbol_name << ") error: " << (error ? error : "");
    EXPECT_NE(symbol, nullptr) << "Symbol " << symbol_name << " is null";
  }
}

TEST_F(DlopenAbiTest, DynamicInvokeLinkableRuntimeAndMlirHlo) {
  auto initialize_logs = resolveSymbol<void (*)()>("InitializeLogs");
  auto xla_init = resolveSymbol<void (*)(LinkableRuntime **, const char *)>(
      "reactantXLAInit");
  auto xla_deinit =
      resolveSymbol<void (*)(LinkableRuntime **)>("reactantXLADeInit");
  auto xla_malloc =
      resolveSymbol<void *(*)(LinkableRuntime **, uint64_t, uint64_t,
                              uint64_t *)>("reactantXLAMalloc");
  auto xla_free =
      resolveSymbol<void (*)(LinkableRuntime **, void *)>("reactantXLAFree");
  auto xla_memcpy =
      resolveSymbol<void (*)(LinkableRuntime **, void *, void *, size_t,
                             int32_t)>("reactantXLAMemcpy");
  auto xla_exec =
      resolveSymbol<void (*)(LinkableRuntime **, const char *, int64_t, void **,
                             int64_t, const int64_t *)>("reactantXLAExec");

  initialize_logs();
  LinkableRuntime *runtime = nullptr;
  xla_init(&runtime, "cpu");
  ASSERT_NE(runtime, nullptr);

  constexpr uint64_t kPrimitiveTypeF32 = 11;
  constexpr int32_t kMemcpyHostToDevice = 1;
  constexpr int32_t kMemcpyDeviceToHost = 2;
  uint64_t num_elements = 4;
  constexpr size_t kSizeInBytes = 4 * sizeof(float);
  void *device_output =
      xla_malloc(&runtime, kPrimitiveTypeF32, /*rank=*/1, &num_elements);
  void *device_x =
      xla_malloc(&runtime, kPrimitiveTypeF32, /*rank=*/1, &num_elements);
  void *device_y =
      xla_malloc(&runtime, kPrimitiveTypeF32, /*rank=*/1, &num_elements);
  ASSERT_NE(device_output, nullptr);
  ASSERT_NE(device_x, nullptr);
  ASSERT_NE(device_y, nullptr);

  float host_x[4] = {1.5f, 2.5f, 3.5f, 4.5f};
  float host_y[4] = {10.0f, 20.0f, 30.0f, 40.0f};
  float host_output[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  xla_memcpy(&runtime, device_output, host_output, kSizeInBytes,
             kMemcpyHostToDevice);
  xla_memcpy(&runtime, device_x, host_x, kSizeInBytes, kMemcpyHostToDevice);
  xla_memcpy(&runtime, device_y, host_y, kSizeInBytes, kMemcpyHostToDevice);

  static constexpr const char *kLinearCombinationMlir = R"mlir(
    func.func @main(%out: tensor<?xf32>, %x: tensor<?xf32>, %y: tensor<?xf32>)
        -> (tensor<?xf32>, tensor<?xf32>, tensor<?xf32>) {
      %doubled = stablehlo.add %x, %x : tensor<?xf32>
      %sum = stablehlo.add %doubled, %y : tensor<?xf32>
      return %sum, %x, %y : tensor<?xf32>, tensor<?xf32>, tensor<?xf32>
    }
  )mlir";

  void *arguments[3] = {device_output, device_x, device_y};
  xla_exec(&runtime, kLinearCombinationMlir, /*num_arguments=*/3, arguments,
           /*num_constants=*/0, /*constants=*/nullptr);

  xla_memcpy(&runtime, host_output, device_output, kSizeInBytes,
             kMemcpyDeviceToHost);
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_FLOAT_EQ(host_output[i], 2.0f * host_x[i] + host_y[i]);
  }

  xla_free(&runtime, device_output);
  xla_free(&runtime, device_x);
  xla_free(&runtime, device_y);
  xla_deinit(&runtime);
  EXPECT_EQ(runtime, nullptr);

  auto context_create = resolveSymbol<MlirContext (*)()>("mlirContextCreate");
  auto context_destroy =
      resolveSymbol<void (*)(MlirContext)>("mlirContextDestroy");
  auto registry_create =
      resolveSymbol<MlirDialectRegistry (*)()>("mlirDialectRegistryCreate");
  auto registry_destroy = resolveSymbol<void (*)(MlirDialectRegistry)>(
      "mlirDialectRegistryDestroy");
  auto context_append_registry =
      resolveSymbol<void (*)(MlirContext, MlirDialectRegistry)>(
          "mlirContextAppendDialectRegistry");
  auto initialize_registry =
      resolveSymbol<void (*)(MlirDialectRegistry)>("InitializeRegistry");
  auto register_dialects =
      resolveSymbol<void (*)(MlirContext)>("RegisterDialects");
  auto initialize_passes =
      resolveSymbol<void (*)(MlirDialectRegistry)>("InitializePasses");
  auto module_parse = resolveSymbol<MlirModule (*)(MlirContext, MlirStringRef)>(
      "mlirModuleCreateParse");
  auto module_destroy =
      resolveSymbol<void (*)(MlirModule)>("mlirModuleDestroy");
  auto convert_mlir_to_hlo =
      resolveSymbol<void *(*)(MlirModule)>("convertMlirModuleToHloModule");
  auto hlo_get_entry_computation =
      resolveSymbol<void *(*)(void *)>("hloModuleGetEntryComputation");
  auto hlo_instruction_count =
      resolveSymbol<int64_t (*)(void *)>("hloComputationInstructionCount");
  auto free_hlo_module = resolveSymbol<void (*)(void *)>("FreeHloModule");

  MlirDialectRegistry registry = registry_create();
  initialize_registry(registry);
  initialize_passes(registry);

  MlirContext context = context_create();
  context_append_registry(context, registry);
  register_dialects(context);

  static constexpr const char *kExponentialModule = R"mlir(
    module {
      func.func @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
        %0 = stablehlo.exponential %arg0 : tensor<4xf32>
        return %0 : tensor<4xf32>
      }
    }
  )mlir";
  MlirStringRef module_ref{kExponentialModule, std::strlen(kExponentialModule)};
  MlirModule module = module_parse(context, module_ref);
  ASSERT_NE(module.ptr, nullptr);

  void *hlo_module = convert_mlir_to_hlo(module);
  ASSERT_NE(hlo_module, nullptr);
  void *entry_computation = hlo_get_entry_computation(hlo_module);
  ASSERT_NE(entry_computation, nullptr);
  EXPECT_GE(hlo_instruction_count(entry_computation), 2);

  free_hlo_module(hlo_module);
  module_destroy(module);
  context_destroy(context);
  registry_destroy(registry);
}

namespace {

// Models a foreign JIT callback (such as Julia @cfunction) lacking Clang
// CFI/kCFI type-hash metadata before its entry point.
class UninstrumentedTrampoline {
public:
  explicit UninstrumentedTrampoline(void *target) {
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
    int64_t page_size = sysconf(_SC_PAGESIZE);
    if (page_size <= 0)
      return;
    size_ = static_cast<size_t>(page_size);
    void *mem = mmap(nullptr, size_, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED)
      return;
    page_ = static_cast<uint8_t *>(mem);

    constexpr size_t kEntryOffset = 16;
    uint32_t bad_hash = 0xdeadbeefU;
    std::memcpy(page_ + kEntryOffset - sizeof(bad_hash), &bad_hash,
                sizeof(bad_hash));

    uint8_t *code = page_ + kEntryOffset;
    uintptr_t addr = reinterpret_cast<uintptr_t>(target);
#if defined(__x86_64__)
    // movabs $target, %r11; jmp *%r11
    code[0] = 0x49;
    code[1] = 0xbb;
    std::memcpy(code + 2, &addr, sizeof(addr));
    code[10] = 0x41;
    code[11] = 0xff;
    code[12] = 0xe3;
    constexpr size_t kCodeSize = 13;
#elif defined(__aarch64__)
    // ldr x16, #8; br x16; .quad target
    uint32_t ldr_x16 = 0x58000050U;
    uint32_t br_x16 = 0xd61f0200U;
    std::memcpy(code, &ldr_x16, sizeof(ldr_x16));
    std::memcpy(code + 4, &br_x16, sizeof(br_x16));
    std::memcpy(code + 8, &addr, sizeof(addr));
    constexpr size_t kCodeSize = 16;
#endif
    if (mprotect(page_, size_, PROT_READ | PROT_EXEC) != 0) {
      munmap(page_, size_);
      page_ = nullptr;
      return;
    }
    __builtin___clear_cache(reinterpret_cast<char *>(code),
                            reinterpret_cast<char *>(code + kCodeSize));
    entry_ = code;
#else
    entry_ = target;
#endif
  }

  ~UninstrumentedTrampoline() {
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
    if (page_ != nullptr)
      munmap(page_, size_);
#endif
  }

  UninstrumentedTrampoline(const UninstrumentedTrampoline &) = delete;
  UninstrumentedTrampoline &
  operator=(const UninstrumentedTrampoline &) = delete;

  template <typename Fn> Fn as() const { return reinterpret_cast<Fn>(entry_); }

  bool valid() const { return entry_ != nullptr; }

private:
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
  uint8_t *page_ = nullptr;
  size_t size_ = 0;
#endif
  void *entry_ = nullptr;
};

struct DiagnosticCallbackState {
  int handler_calls = 0;
  int delete_calls = 0;
  std::string printed_diagnostic;
  void (*diagnostic_print)(MlirDiagnostic, MlirStringCallback,
                           void *) = nullptr;
  MlirStringCallback trampoline = nullptr;
  MlirStringCallback string_callback = nullptr;
};

struct ExternalPassState {
  std::atomic<int> construct_calls{0};
  std::atomic<int> destruct_calls{0};
  std::atomic<int> initialize_calls{0};
  std::atomic<int> clone_calls{0};
  std::atomic<int> run_calls{0};
};

} // namespace

static void appendStringRef(MlirStringRef string_ref, void *user_data) {
  auto *output = static_cast<std::string *>(user_data);
  output->append(string_ref.data, string_ref.length);
}

static MlirLogicalResult recordDiagnostic(MlirDiagnostic diagnostic,
                                          void *user_data) {
  auto *state = static_cast<DiagnosticCallbackState *>(user_data);
  ++state->handler_calls;
  if (state->diagnostic_print != nullptr && state->trampoline != nullptr &&
      state->string_callback != nullptr) {
    ReactantMlirStringCallbackData data{state->string_callback,
                                        &state->printed_diagnostic};
    state->diagnostic_print(diagnostic, state->trampoline, &data);
  }
  return MlirLogicalResult{1};
}

static void deleteDiagnosticState(void *user_data) {
  auto *state = static_cast<DiagnosticCallbackState *>(user_data);
  ++state->delete_calls;
}

static void externalPassConstruct(void *user_data) {
  ++static_cast<ExternalPassState *>(user_data)->construct_calls;
}

static void externalPassDestruct(void *user_data) {
  ++static_cast<ExternalPassState *>(user_data)->destruct_calls;
}

static MlirLogicalResult externalPassInitialize(MlirContext /*context*/,
                                                void *user_data) {
  ++static_cast<ExternalPassState *>(user_data)->initialize_calls;
  return MlirLogicalResult{1};
}

static void *externalPassClone(void *user_data) {
  ++static_cast<ExternalPassState *>(user_data)->clone_calls;
  return user_data;
}

static void externalPassRun(MlirOperation /*operation*/,
                            MlirExternalPass /*pass*/, void *user_data) {
  ++static_cast<ExternalPassState *>(user_data)->run_calls;
}

TEST_F(DlopenAbiTest, WrappedMlirCallbacksDoNotTrap) {
  auto context_create = resolveSymbol<MlirContext (*)()>("mlirContextCreate");
  auto context_destroy =
      resolveSymbol<void (*)(MlirContext)>("mlirContextDestroy");
  auto register_dialects =
      resolveSymbol<void (*)(MlirContext)>("RegisterDialects");
  auto location_unknown_get =
      resolveSymbol<MlirLocation (*)(MlirContext)>("mlirLocationUnknownGet");
  auto emit_warning =
      resolveSymbol<void (*)(MlirLocation, const char *)>("mlirEmitWarning");
  auto diagnostic_print =
      resolveSymbol<void (*)(MlirDiagnostic, MlirStringCallback, void *)>(
          "mlirDiagnosticPrint");
  auto attach_diagnostic_handler = resolveSymbol<MlirDiagnosticHandlerID (*)(
      MlirContext, MlirDiagnosticHandler, void *, void (*)(void *))>(
      "reactant_mlir_context_attach_diagnostic_handler");
  auto detach_diagnostic_handler =
      resolveSymbol<void (*)(MlirContext, MlirDiagnosticHandlerID)>(
          "mlirContextDetachDiagnosticHandler");
  auto string_callback_trampoline = resolveSymbol<MlirStringCallback (*)()>(
      "reactant_mlir_string_callback_trampoline");
  auto module_parse = resolveSymbol<MlirModule (*)(MlirContext, MlirStringRef)>(
      "mlirModuleCreateParse");
  auto module_destroy =
      resolveSymbol<void (*)(MlirModule)>("mlirModuleDestroy");
  auto module_get_operation =
      resolveSymbol<MlirOperation (*)(MlirModule)>("mlirModuleGetOperation");
  auto operation_print =
      resolveSymbol<void (*)(MlirOperation, MlirStringCallback, void *)>(
          "mlirOperationPrint");
  auto stablehlo_get_current_version =
      resolveSymbol<void (*)(MlirStringCallback, void *)>(
          "stablehloGetCurrentVersion");
  auto type_id_allocator_create =
      resolveSymbol<MlirTypeIDAllocator (*)()>("mlirTypeIDAllocatorCreate");
  auto type_id_allocator_destroy = resolveSymbol<void (*)(MlirTypeIDAllocator)>(
      "mlirTypeIDAllocatorDestroy");
  auto type_id_allocate = resolveSymbol<MlirTypeID (*)(MlirTypeIDAllocator)>(
      "mlirTypeIDAllocatorAllocateTypeID");
  auto create_external_pass = resolveSymbol<MlirPass (*)(
      MlirTypeID, MlirStringRef, MlirStringRef, MlirStringRef, MlirStringRef,
      intptr_t, MlirDialectHandle *, MlirExternalPassCallbacks, void *)>(
      "reactant_mlir_create_external_pass");
  auto pass_manager_create =
      resolveSymbol<MlirPassManager (*)(MlirContext)>("mlirPassManagerCreate");
  auto pass_manager_destroy =
      resolveSymbol<void (*)(MlirPassManager)>("mlirPassManagerDestroy");
  auto pass_manager_get_nested_under =
      resolveSymbol<MlirOpPassManager (*)(MlirPassManager, MlirStringRef)>(
          "mlirPassManagerGetNestedUnder");
  auto op_pass_manager_add_owned_pass =
      resolveSymbol<void (*)(MlirOpPassManager, MlirPass)>(
          "mlirOpPassManagerAddOwnedPass");
  auto pass_manager_add_owned_pass =
      resolveSymbol<void (*)(MlirPassManager, MlirPass)>(
          "mlirPassManagerAddOwnedPass");
  auto pass_manager_run_on_op =
      resolveSymbol<MlirLogicalResult (*)(MlirPassManager, MlirOperation)>(
          "mlirPassManagerRunOnOp");

  MlirStringCallback print_trampoline = string_callback_trampoline();
  ASSERT_NE(print_trampoline, nullptr);

  UninstrumentedTrampoline string_stub(
      reinterpret_cast<void *>(&appendStringRef));
  UninstrumentedTrampoline diagnostic_handler_stub(
      reinterpret_cast<void *>(&recordDiagnostic));
  UninstrumentedTrampoline diagnostic_delete_stub(
      reinterpret_cast<void *>(&deleteDiagnosticState));
  UninstrumentedTrampoline pass_construct_stub(
      reinterpret_cast<void *>(&externalPassConstruct));
  UninstrumentedTrampoline pass_destruct_stub(
      reinterpret_cast<void *>(&externalPassDestruct));
  UninstrumentedTrampoline pass_initialize_stub(
      reinterpret_cast<void *>(&externalPassInitialize));
  UninstrumentedTrampoline pass_clone_stub(
      reinterpret_cast<void *>(&externalPassClone));
  UninstrumentedTrampoline pass_run_stub(
      reinterpret_cast<void *>(&externalPassRun));

  ASSERT_TRUE(string_stub.valid());
  ASSERT_TRUE(diagnostic_handler_stub.valid());
  ASSERT_TRUE(diagnostic_delete_stub.valid());
  ASSERT_TRUE(pass_construct_stub.valid());
  ASSERT_TRUE(pass_destruct_stub.valid());
  ASSERT_TRUE(pass_initialize_stub.valid());
  ASSERT_TRUE(pass_clone_stub.valid());
  ASSERT_TRUE(pass_run_stub.valid());

  MlirContext context = context_create();
  register_dialects(context);

  // Diagnostic handler, diagnostic print, and foreign deleteUserData.
  DiagnosticCallbackState diagnostic_state;
  diagnostic_state.diagnostic_print = diagnostic_print;
  diagnostic_state.trampoline = print_trampoline;
  diagnostic_state.string_callback = string_stub.as<MlirStringCallback>();
  MlirDiagnosticHandlerID handler_id = attach_diagnostic_handler(
      context, diagnostic_handler_stub.as<MlirDiagnosticHandler>(),
      &diagnostic_state, diagnostic_delete_stub.as<void (*)(void *)>());
  emit_warning(location_unknown_get(context), "foreign-callback-test");
  detach_diagnostic_handler(context, handler_id);
  EXPECT_EQ(diagnostic_state.handler_calls, 1);
  EXPECT_EQ(diagnostic_state.delete_calls, 1);
  EXPECT_NE(diagnostic_state.printed_diagnostic.find("foreign-callback-test"),
            std::string::npos);

  // Diagnostic handler with null deleteUserData (matches Reactant.jl).
  DiagnosticCallbackState noop_delete_state;
  MlirDiagnosticHandlerID noop_handler_id = attach_diagnostic_handler(
      context, diagnostic_handler_stub.as<MlirDiagnosticHandler>(),
      &noop_delete_state, nullptr);
  emit_warning(location_unknown_get(context), "null-deleter-test");
  detach_diagnostic_handler(context, noop_handler_id);
  EXPECT_EQ(noop_delete_state.handler_calls, 1);
  EXPECT_EQ(noop_delete_state.delete_calls, 0);

  // String printing across MLIR and StableHLO C APIs.
  static constexpr const char *kSimpleModule = R"mlir(
    module {
      func.func @f0() { return }
      func.func @f1() { return }
    }
  )mlir";
  MlirStringRef module_ref{kSimpleModule, std::strlen(kSimpleModule)};
  MlirModule module = module_parse(context, module_ref);
  ASSERT_NE(module.ptr, nullptr);
  MlirOperation module_operation = module_get_operation(module);

  std::string printed_operation;
  ReactantMlirStringCallbackData op_print_data{
      string_stub.as<MlirStringCallback>(), &printed_operation};
  operation_print(module_operation, print_trampoline, &op_print_data);
  EXPECT_NE(printed_operation.find("module"), std::string::npos);

  std::string stablehlo_version;
  ReactantMlirStringCallbackData version_data{
      string_stub.as<MlirStringCallback>(), &stablehlo_version};
  stablehlo_get_current_version(print_trampoline, &version_data);
  EXPECT_FALSE(stablehlo_version.empty());

  // External pass lifecycle callbacks (all populated on nested func.func to
  // exercise clone under multithreading, plus optional nulls on module).
  ExternalPassState pass_state;
  MlirTypeIDAllocator allocator = type_id_allocator_create();
  MlirTypeID pass_id = type_id_allocate(allocator);
  MlirStringRef pass_name{"foreign_pass", 12};
  MlirStringRef func_op_name{"func.func", 9};
  MlirStringRef empty_ref{"", 0};
  MlirExternalPassCallbacks pass_callbacks{
      pass_construct_stub.as<void (*)(void *)>(),
      pass_destruct_stub.as<void (*)(void *)>(),
      pass_initialize_stub.as<MlirLogicalResult (*)(MlirContext, void *)>(),
      pass_clone_stub.as<void *(*)(void *)>(),
      pass_run_stub.as<void (*)(MlirOperation, MlirExternalPass, void *)>(),
  };
  MlirPass external_pass = create_external_pass(
      pass_id, pass_name, pass_name, pass_name, func_op_name, 0, nullptr,
      pass_callbacks, &pass_state);
  ASSERT_NE(external_pass.ptr, nullptr);

  ExternalPassState minimal_pass_state;
  MlirTypeID minimal_pass_id = type_id_allocate(allocator);
  MlirStringRef minimal_pass_name{"minimal_pass", 12};
  MlirExternalPassCallbacks minimal_callbacks{
      nullptr,
      nullptr,
      nullptr,
      pass_clone_stub.as<void *(*)(void *)>(),
      pass_run_stub.as<void (*)(MlirOperation, MlirExternalPass, void *)>(),
  };
  MlirPass minimal_pass = create_external_pass(
      minimal_pass_id, minimal_pass_name, minimal_pass_name, minimal_pass_name,
      empty_ref, 0, nullptr, minimal_callbacks, &minimal_pass_state);
  ASSERT_NE(minimal_pass.ptr, nullptr);

  MlirPassManager pass_manager = pass_manager_create(context);
  MlirOpPassManager nested_pm =
      pass_manager_get_nested_under(pass_manager, func_op_name);
  op_pass_manager_add_owned_pass(nested_pm, external_pass);
  pass_manager_add_owned_pass(pass_manager, minimal_pass);
  MlirLogicalResult pass_result =
      pass_manager_run_on_op(pass_manager, module_operation);
  EXPECT_NE(pass_result.value, 0);
  pass_manager_destroy(pass_manager);
  type_id_allocator_destroy(allocator);

  EXPECT_GE(pass_state.construct_calls.load(), 1);
  EXPECT_EQ(pass_state.construct_calls.load(),
            pass_state.destruct_calls.load());
  EXPECT_GE(pass_state.initialize_calls.load(), 1);
  EXPECT_EQ(pass_state.run_calls.load(), 2);
  EXPECT_EQ(minimal_pass_state.construct_calls.load(), 0);
  EXPECT_EQ(minimal_pass_state.destruct_calls.load(), 0);
  EXPECT_EQ(minimal_pass_state.initialize_calls.load(), 0);
  EXPECT_GE(minimal_pass_state.run_calls.load(), 1);

  module_destroy(module);
  context_destroy(context);
}
