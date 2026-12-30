// Unit tests for PJRT and IFRT CPU client, buffer, compilation, and execution
// C ABI entry points in API.cpp.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/enzyme_ad/jax/ReactantExtra/test/reactant_extra_test.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include <gmock/gmock.h>
#include <gtest/gtest.h>

using ::reactant_test::makeStringRef;
using ::reactant_test::ScopedErrorHandler;
using ::reactant_test::XlaPrimitiveType;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

static constexpr const char *kAddMultiplyModule = R"mlir(
module @reactant_pjrt_ifrt_test {
  func.func @main(%arg0: tensor<4xf32>, %arg1: tensor<4xf32>)
      -> (tensor<4xf32>, tensor<4xf32>) {
    %sum = stablehlo.add %arg0, %arg1 : tensor<4xf32>
    %product = stablehlo.multiply %arg0, %arg1 : tensor<4xf32>
    return %sum, %product : tensor<4xf32>, tensor<4xf32>
  }
}
)mlir";

TEST(PjRtCpuTest, ClientAndDeviceQueries) {
  ScopedErrorHandler error_guard;
  InitializeLogs();

  void *client = MakeCPUClient(/*asynchronous=*/1, /*node_id=*/0);
  ASSERT_NE(client, nullptr);
  EXPECT_TRUE(ScopedErrorHandler::error().empty());

  int num_devices = ClientNumDevices(client);
  int num_addressable_devices = ClientNumAddressableDevices(client);
  EXPECT_GT(num_devices, 0);
  EXPECT_EQ(num_devices, num_addressable_devices);
  EXPECT_EQ(ClientProcessIndex(client), 0);

  const char *platform_name = ClientGetPlatformName(client);
  ASSERT_NE(platform_name, nullptr);
  EXPECT_GT(std::string(platform_name).size(), 0u);
  free(const_cast<char *>(platform_name));

  std::vector<void *> devices(num_devices, nullptr);
  std::vector<void *> addressable_devices(num_addressable_devices, nullptr);
  ClientGetDevices(client, devices.data());
  ClientGetAddressableDevices(client, addressable_devices.data());
  ASSERT_NE(devices[0], nullptr);
  EXPECT_EQ(devices[0], addressable_devices[0]);

  void *device = ClientGetAddressableDevice(client, 0);
  ASSERT_EQ(device, devices[0]);
  int64_t global_id = PjRtDeviceGetGlobalDeviceId(device);
  EXPECT_EQ(ClientGetDevice(client, static_cast<int>(global_id)), device);
  EXPECT_EQ(DeviceToClient(device), client);
  EXPECT_TRUE(pjrt_device_is_addressable(device));
  EXPECT_EQ(pjrt_device_process_index(device), 0);
  EXPECT_GE(PjRtDeviceGetLocalDeviceId(device), 0);
  EXPECT_GE(PjRtDeviceGetLocalHardwareId(device), 0);

  EXPECT_EQ(pjrt_device_get_attributes_size(device), 0u);
  EXPECT_EQ(pjrt_device_get_attributes(device, nullptr, 0), 0u);
  PJRT_NamedValue missing_attr{};
  EXPECT_FALSE(pjrt_device_get_attribute(device, "coords", 6, &missing_attr));
  EXPECT_FALSE(pjrt_device_get_attribute(device, "coords", 6, nullptr));

  void *remote_client = MakeCPUClient(/*asynchronous=*/1, /*node_id=*/3);
  ASSERT_NE(remote_client, nullptr);
  void *remote_device = ClientGetAddressableDevice(remote_client, 0);
  ASSERT_NE(remote_device, nullptr);
  EXPECT_EQ(pjrt_device_process_index(remote_device), 3);
  FreeClient(remote_client);

  const char *device_kind = DeviceGetKind(device);
  ASSERT_NE(device_kind, nullptr);
  EXPECT_GT(std::string(device_kind).size(), 0u);
  free(const_cast<char *>(device_kind));

  char *target_triple = GetDefaultTargetTriple();
  ASSERT_NE(target_triple, nullptr);
  EXPECT_GT(std::string(target_triple).size(), 0u);
  free(target_triple);

  FreeClient(client);
}

TEST(PjRtCpuTest, CpuPluginCApiClient) {
  ScopedErrorHandler error_guard;
  InitializeLogs();

  const PJRT_Api *api = GetCpuPjrtApi();
  ASSERT_NE(api, nullptr);

  const char *error = nullptr;
  void *client = MakeClientFromApi(api, "cpu_c_api", "cpu_c_api", &error);
  if (error != nullptr) {
    std::string error_message(error);
    free(const_cast<char *>(error));
    FAIL() << "MakeClientFromApi failed: " << error_message;
  }
  ASSERT_NE(client, nullptr);
  EXPECT_GT(ClientNumDevices(client), 0);
  void *device = ClientGetAddressableDevice(client, 0);
  ASSERT_NE(device, nullptr);
  EXPECT_EQ(pjrt_device_process_index(device), 0);
  EXPECT_EQ(pjrt_device_get_attributes_size(device), 0u);
  EXPECT_EQ(pjrt_device_get_attributes(device, nullptr, 0), 0u);
  EXPECT_FALSE(pjrt_device_get_attribute(device, "coords", 6, nullptr));

  FreeClient(client);
}

static PJRT_NamedValue MakeNamedValue(const char *name,
                                      PJRT_NamedValue_Type type) {
  PJRT_NamedValue named{};
  named.struct_size = PJRT_NamedValue_STRUCT_SIZE;
  named.name = name;
  named.name_size = std::strlen(name);
  named.type = type;
  named.value_size = 1;
  return named;
}

static PJRT_NamedValue MakeStringNamedValue(const char *name,
                                            const char *value) {
  PJRT_NamedValue named = MakeNamedValue(name, PJRT_NamedValue_kString);
  named.string_value = value;
  named.value_size = std::strlen(value);
  return named;
}

static PJRT_NamedValue MakeInt64NamedValue(const char *name, int64_t value) {
  PJRT_NamedValue named = MakeNamedValue(name, PJRT_NamedValue_kInt64);
  named.int64_value = value;
  return named;
}

static PJRT_NamedValue
MakeInt64ListNamedValue(const char *name, const int64_t *values, size_t count) {
  PJRT_NamedValue named = MakeNamedValue(name, PJRT_NamedValue_kInt64List);
  named.int64_array_value = values;
  named.value_size = count;
  return named;
}

static PJRT_NamedValue MakeBoolNamedValue(const char *name, bool value) {
  PJRT_NamedValue named = MakeNamedValue(name, PJRT_NamedValue_kBool);
  named.bool_value = value;
  return named;
}

static void NoopAttributesDeleter(PJRT_Device_Attributes *) {}

static PJRT_Error *
FakeDeviceGetAttributes(PJRT_Device_GetAttributes_Args *args) {
  // PjRtCApiDevice accepts string, int64, int64_list, and bool device
  // attributes (DeviceAttributesFromPjRtValues aborts on kFloat).
  static constexpr int64_t kCoords[] = {2, 0, 1};
  static const PJRT_NamedValue kAttributes[] = {
      MakeStringNamedValue("device_label", "test_chip"),
      MakeStringNamedValue("empty_label", ""),
      MakeInt64ListNamedValue("coords", kCoords, std::size(kCoords)),
      MakeInt64ListNamedValue("empty_list", nullptr, 0),
      MakeInt64NamedValue("core_on_chip", 1),
      MakeBoolNamedValue("is_xos", true),
      MakeBoolNamedValue("dma_buf_supported", false),
  };
  args->attributes = kAttributes;
  args->num_attributes = std::size(kAttributes);
  args->device_attributes = nullptr;
  args->attributes_deleter = &NoopAttributesDeleter;
  return nullptr;
}

static void ExpectStringAttr(const PJRT_NamedValue &attr, const char *name,
                             const char *expected) {
  EXPECT_EQ(attr.struct_size, PJRT_NamedValue_STRUCT_SIZE);
  ASSERT_NE(attr.name, nullptr);
  EXPECT_EQ(std::string(attr.name, attr.name_size), name);
  EXPECT_EQ(attr.type, PJRT_NamedValue_kString);
  EXPECT_EQ(attr.value_size, std::strlen(expected));
  ASSERT_NE(attr.string_value, nullptr);
  EXPECT_EQ(std::string(attr.string_value, attr.value_size), expected);
}

static void ExpectMarshalledAttributes(const PJRT_NamedValue *attributes,
                                       size_t num_attributes) {
  ASSERT_EQ(num_attributes, 7u);
  ASSERT_NE(attributes, nullptr);

  std::unordered_map<std::string, const PJRT_NamedValue *> by_name;
  for (size_t i = 0; i < num_attributes; ++i) {
    EXPECT_EQ(attributes[i].struct_size, PJRT_NamedValue_STRUCT_SIZE);
    ASSERT_NE(attributes[i].name, nullptr);
    std::string key(attributes[i].name, attributes[i].name_size);
    EXPECT_TRUE(by_name.emplace(key, &attributes[i]).second)
        << "Duplicate attribute key: " << key;
  }

  ASSERT_TRUE(by_name.count("device_label"));
  ExpectStringAttr(*by_name["device_label"], "device_label", "test_chip");

  ASSERT_TRUE(by_name.count("empty_label"));
  ExpectStringAttr(*by_name["empty_label"], "empty_label", "");

  ASSERT_TRUE(by_name.count("coords"));
  const PJRT_NamedValue *coords = by_name["coords"];
  EXPECT_EQ(coords->type, PJRT_NamedValue_kInt64List);
  EXPECT_EQ(coords->value_size, 3u);
  ASSERT_NE(coords->int64_array_value, nullptr);
  EXPECT_THAT(
      std::vector<int64_t>(coords->int64_array_value,
                           coords->int64_array_value + coords->value_size),
      ElementsAre(2, 0, 1));

  ASSERT_TRUE(by_name.count("empty_list"));
  const PJRT_NamedValue *empty_list = by_name["empty_list"];
  EXPECT_EQ(empty_list->type, PJRT_NamedValue_kInt64List);
  EXPECT_EQ(empty_list->value_size, 0u);
  EXPECT_EQ(empty_list->int64_array_value, nullptr);

  ASSERT_TRUE(by_name.count("core_on_chip"));
  const PJRT_NamedValue *core_on_chip = by_name["core_on_chip"];
  EXPECT_EQ(core_on_chip->type, PJRT_NamedValue_kInt64);
  EXPECT_EQ(core_on_chip->value_size, 1u);
  EXPECT_EQ(core_on_chip->int64_value, 1);

  ASSERT_TRUE(by_name.count("is_xos"));
  const PJRT_NamedValue *is_xos = by_name["is_xos"];
  EXPECT_EQ(is_xos->type, PJRT_NamedValue_kBool);
  EXPECT_EQ(is_xos->value_size, 1u);
  EXPECT_TRUE(is_xos->bool_value);

  ASSERT_TRUE(by_name.count("dma_buf_supported"));
  const PJRT_NamedValue *dma_buf = by_name["dma_buf_supported"];
  EXPECT_EQ(dma_buf->type, PJRT_NamedValue_kBool);
  EXPECT_EQ(dma_buf->value_size, 1u);
  EXPECT_FALSE(dma_buf->bool_value);
}

using GetAttributesSizeFn = size_t (*)(void *);
using GetAttributesFn = size_t (*)(void *, PJRT_NamedValue *, size_t);
using GetAttributeFn = bool (*)(void *, const char *, size_t,
                                PJRT_NamedValue *);

static void ExpectDeviceAttributeApi(void *device, GetAttributesSizeFn get_size,
                                     GetAttributesFn get_all,
                                     GetAttributeFn get_one) {
  size_t size = get_size(device);
  ASSERT_EQ(size, 7u);

  // Null / zero capacity reports the total count without writing.
  EXPECT_EQ(get_all(device, nullptr, 0), 7u);
  PJRT_NamedValue zero_sentinel{};
  zero_sentinel.struct_size = 1234;
  EXPECT_EQ(get_all(device, &zero_sentinel, 0), 7u);
  EXPECT_EQ(zero_sentinel.struct_size, 1234u);

  // Truncated buffer fills only `max_attributes` entries and reports total.
  std::vector<PJRT_NamedValue> partial(4);
  partial[3].struct_size = 5678;
  EXPECT_EQ(get_all(device, partial.data(), 3), 7u);
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(partial[i].struct_size, PJRT_NamedValue_STRUCT_SIZE);
    EXPECT_NE(partial[i].name, nullptr);
  }
  EXPECT_EQ(partial[3].struct_size, 5678u);

  // Over-sized buffer fills all 7 entries and leaves trailing slots untouched.
  std::vector<PJRT_NamedValue> full(size + 1);
  full[size].struct_size = 9012;
  EXPECT_EQ(get_all(device, full.data(), size + 1), 7u);
  EXPECT_EQ(full[size].struct_size, 9012u);
  ExpectMarshalledAttributes(full.data(), size);

  // By-name lookup for every attribute kind, existence-only checks, and errors.
  PJRT_NamedValue attr{};
  EXPECT_TRUE(get_one(device, "device_label", 12, &attr));
  ExpectStringAttr(attr, "device_label", "test_chip");

  EXPECT_TRUE(get_one(device, "empty_label", 11, &attr));
  ExpectStringAttr(attr, "empty_label", "");

  // Respects explicit `name_size` instead of scanning to NUL.
  EXPECT_TRUE(get_one(device, "coords_extra", 6, &attr));
  EXPECT_EQ(attr.type, PJRT_NamedValue_kInt64List);
  EXPECT_THAT(std::vector<int64_t>(attr.int64_array_value,
                                   attr.int64_array_value + attr.value_size),
              ElementsAre(2, 0, 1));

  EXPECT_TRUE(get_one(device, "empty_list", 10, &attr));
  EXPECT_EQ(attr.type, PJRT_NamedValue_kInt64List);
  EXPECT_EQ(attr.value_size, 0u);
  EXPECT_EQ(attr.int64_array_value, nullptr);

  EXPECT_TRUE(get_one(device, "core_on_chip", 12, &attr));
  EXPECT_EQ(attr.type, PJRT_NamedValue_kInt64);
  EXPECT_EQ(attr.int64_value, 1);

  EXPECT_TRUE(get_one(device, "is_xos", 6, &attr));
  EXPECT_EQ(attr.type, PJRT_NamedValue_kBool);
  EXPECT_TRUE(attr.bool_value);

  EXPECT_TRUE(get_one(device, "dma_buf_supported", 17, &attr));
  EXPECT_EQ(attr.type, PJRT_NamedValue_kBool);
  EXPECT_FALSE(attr.bool_value);

  EXPECT_TRUE(get_one(device, "coords", 6, nullptr));
  EXPECT_FALSE(get_one(device, "missing", 7, nullptr));

  PJRT_NamedValue untouched{};
  untouched.struct_size = 4321;
  EXPECT_FALSE(get_one(device, "missing", 7, &untouched));
  EXPECT_EQ(untouched.struct_size, 4321u);
  EXPECT_FALSE(get_one(device, nullptr, 1, &untouched));
  EXPECT_FALSE(get_one(device, nullptr, 0, &untouched));
}

TEST(PjRtIfrtAttributesTest, MarshalsAllAttributeKindsThroughPjRtAndIfrt) {
  ScopedErrorHandler error_guard;
  InitializeLogs();

  const PJRT_Api *base_api = GetCpuPjrtApi();
  ASSERT_NE(base_api, nullptr);
  static PJRT_Api custom_api = *base_api;
  custom_api.PJRT_Device_GetAttributes = &FakeDeviceGetAttributes;

  const char *error = nullptr;
  void *pjrt_client = MakeClientFromApi(&custom_api, "cpu_attrs_test",
                                        "cpu_attrs_test", &error);
  if (error != nullptr) {
    std::string error_message(error);
    free(const_cast<char *>(error));
    FAIL() << "MakeClientFromApi failed: " << error_message;
  }
  ASSERT_NE(pjrt_client, nullptr);

  void *pjrt_device = ClientGetAddressableDevice(pjrt_client, 0);
  ASSERT_NE(pjrt_device, nullptr);
  ExpectDeviceAttributeApi(pjrt_device, &pjrt_device_get_attributes_size,
                           &pjrt_device_get_attributes,
                           &pjrt_device_get_attribute);

  void *ifrt_client = ifrt_pjrt_make_client_with_default_kv_store(
      pjrt_client, /*node_id=*/0, /*num_nodes=*/1,
      /*distributed_runtime_client=*/nullptr, &error, /*key_prefix=*/"");
  if (error != nullptr) {
    std::string error_message(error);
    free(const_cast<char *>(error));
    FAIL() << "ifrt_pjrt_make_client_with_default_kv_store failed: "
           << error_message;
  }
  ASSERT_NE(ifrt_client, nullptr);

  void *ifrt_device = ifrt_ClientGetAddressableDevice(ifrt_client, 0);
  ASSERT_NE(ifrt_device, nullptr);
  ExpectDeviceAttributeApi(ifrt_device, &ifrt_DeviceGetAttributesSize,
                           &ifrt_DeviceGetAttributes, &ifrt_DeviceGetAttribute);

  ifrt_FreeClient(ifrt_client);
}

TEST(PjRtCpuTest, BufferTransfersAndProperties) {
  ScopedErrorHandler error_guard;
  InitializeLogs();

  void *client = MakeCPUClient(/*asynchronous=*/1, /*node_id=*/0);
  ASSERT_NE(client, nullptr);
  void *device = ClientGetAddressableDevice(client, 0);
  ASSERT_NE(device, nullptr);

  float host_input[6] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  int64_t shape[2] = {2, 3};
  void *buffer = ArrayFromHostBuffer(client, host_input, XlaPrimitiveType::kF32,
                                     /*num_dimensions=*/2, shape, device);
  ASSERT_NE(buffer, nullptr);

  EXPECT_EQ(BufferNDimensions(buffer), 2);
  const int64_t *buffer_shape = BufferShape(buffer);
  ASSERT_NE(buffer_shape, nullptr);
  EXPECT_EQ(buffer_shape[0], 2);
  EXPECT_EQ(buffer_shape[1], 3);
  EXPECT_EQ(BufferPrimitiveType(buffer),
            static_cast<int32_t>(XlaPrimitiveType::kF32));
  EXPECT_NE(BufferOnCPU(buffer), 0u);
  EXPECT_EQ(BufferToDevice(buffer), device);
  EXPECT_EQ(BufferToClient(buffer), client);

  void *ready_future = PjRtBufferGetReadyFuture(buffer);
  ASSERT_NE(ready_future, nullptr);
  FutureAwait(ready_future);
  EXPECT_NE(FutureIsReady(ready_future), 0u);
  FreeFuture(ready_future);

  float host_output[6] = {0.0f};
  BufferToHost(buffer, host_output);
  EXPECT_THAT(host_output, ElementsAre(1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f));

  const float *unsafe_pointer =
      static_cast<const float *>(UnsafeBufferPointer(buffer));
  ASSERT_NE(unsafe_pointer, nullptr);
  EXPECT_FLOAT_EQ(unsafe_pointer[0], 1.0f);
  EXPECT_FLOAT_EQ(unsafe_pointer[5], 6.0f);

  uint64_t uninitialized_shape[1] = {4};
  void *uninitialized_buffer = UninitPJRTBuffer(
      client, device, XlaPrimitiveType::kF32, /*rank=*/1, uninitialized_shape);
  ASSERT_NE(uninitialized_buffer, nullptr);

  float patch_full[4] = {10.0f, 20.0f, 30.0f, 40.0f};
  CopyToBuffer(client, uninitialized_buffer, patch_full,
               /*offset_in_bytes=*/0, sizeof(patch_full),
               &uninitialized_buffer);
  float patch_middle[2] = {200.0f, 300.0f};
  CopyToBuffer(client, uninitialized_buffer, patch_middle,
               /*offset_in_bytes=*/sizeof(float), sizeof(patch_middle),
               &uninitialized_buffer);

  float read_full[4] = {0.0f};
  CopyFromBuffer(client, uninitialized_buffer, read_full,
                 /*offset_in_bytes=*/0, sizeof(read_full),
                 &uninitialized_buffer);
  EXPECT_THAT(read_full, ElementsAre(10.0f, 200.0f, 300.0f, 40.0f));

  float read_slice[2] = {0.0f};
  CopyFromBuffer(client, uninitialized_buffer, read_slice,
                 /*offset_in_bytes=*/sizeof(float), sizeof(read_slice),
                 &uninitialized_buffer);
  EXPECT_THAT(read_slice, ElementsAre(200.0f, 300.0f));

  void *copied_buffer = CopyBufferToDevice(uninitialized_buffer, device);
  ASSERT_NE(copied_buffer, nullptr);
  float copied_output[4] = {0.0f};
  BufferToHost(copied_buffer, copied_output);
  EXPECT_THAT(copied_output, ElementsAre(10.0f, 200.0f, 300.0f, 40.0f));

  PjRtBufferFree(copied_buffer);
  PjRtBufferFree(uninitialized_buffer);
  PjRtBufferFree(buffer);
  FreeClient(client);
}

TEST(PjRtCpuTest, CompileExecuteInspectAndSerialize) {
  ScopedErrorHandler error_guard;
  InitializeLogs();

  void *client = MakeCPUClient(/*asynchronous=*/1, /*node_id=*/0);
  ASSERT_NE(client, nullptr);
  void *device = ClientGetAddressableDevice(client, 0);
  ASSERT_NE(device, nullptr);

  MlirContext context = mlirContextCreate();
  RegisterDialects(context);
  MlirModule module =
      mlirModuleCreateParse(context, makeStringRef(kAddMultiplyModule));
  ASSERT_NE(module.ptr, nullptr);

  void *executable = ClientCompile(
      client, module, /*device_id=*/0, /*mesh_ids=*/nullptr,
      /*num_mesh_ids=*/0, /*xla_gpu_cuda_data_dir=*/"",
      /*use_shardy_partitioner=*/false, /*num_replicas=*/1,
      /*num_partitions=*/1, /*use_spmd_partitioning=*/false,
      /*kernel_cache_enabled=*/false, /*kernel_cache_path=*/"",
      /*autotune_cache_enabled=*/false, /*autotune_cache_path=*/"",
      /*process_id=*/0, /*enable_enzyme_comms=*/false);
  ASSERT_NE(executable, nullptr);
  EXPECT_TRUE(ScopedErrorHandler::error().empty());

  EXPECT_EQ(PjRtLoadedExecutableGetClient(executable), client);
  EXPECT_EQ(PjRtLoadedExecutableNumReplicas(executable), 1);
  EXPECT_EQ(PjRtLoadedExecutableNumPartitions(executable), 1);

  JLCompiledMemoryStats memory_statistics{};
  PjRtLoadedExecutableGetCompiledMemoryStats(executable, &memory_statistics);
  EXPECT_GE(memory_statistics.output_size_in_bytes +
                memory_statistics.host_output_size_in_bytes,
            0);

  void *hlo_modules[4] = {nullptr};
  int32_t num_modules = 0;
  PjRtLoadedExecutableGetHloModules(executable, hlo_modules, &num_modules);
  ASSERT_EQ(num_modules, 1);
  ASSERT_NE(hlo_modules[0], nullptr);
  const char *hlo_text = HloModuleToString(hlo_modules[0], /*print_options=*/0);
  ASSERT_NE(hlo_text, nullptr);
  EXPECT_THAT(std::string(hlo_text), HasSubstr("add"));
  EXPECT_THAT(std::string(hlo_text), HasSubstr("multiply"));
  free(const_cast<char *>(hlo_text));
  FreeHloModule(hlo_modules[0]);

  float input_a[4] = {2.0f, 3.0f, 4.0f, 5.0f};
  float input_b[4] = {10.0f, 20.0f, 30.0f, 40.0f};
  int64_t shape[1] = {4};
  void *buffer_a = ArrayFromHostBuffer(client, input_a, XlaPrimitiveType::kF32,
                                       /*num_dimensions=*/1, shape, device);
  void *buffer_b = ArrayFromHostBuffer(client, input_b, XlaPrimitiveType::kF32,
                                       /*num_dimensions=*/1, shape, device);

  void *arguments[2] = {buffer_a, buffer_b};
  uint8_t is_donatable[2] = {0, 0};
  void *sharded_results[2] = {nullptr, nullptr};
  uint8_t has_sharded_futures = 0;
  void *sharded_future_handles[2] = {nullptr, nullptr};
  XLAExecuteSharded(executable, /*num_arguments=*/2, arguments, device,
                    is_donatable, /*num_results=*/2, sharded_results,
                    &has_sharded_futures, sharded_future_handles);
  if (has_sharded_futures) {
    for (int i = 0; i < 2; ++i) {
      if (sharded_future_handles[i] != nullptr) {
        FutureAwait(sharded_future_handles[i]);
        FreeFuture(sharded_future_handles[i]);
      }
    }
  }
  float sum_output[4] = {0.0f};
  float product_output[4] = {0.0f};
  BufferToHost(sharded_results[0], sum_output);
  BufferToHost(sharded_results[1], product_output);
  EXPECT_THAT(sum_output, ElementsAre(12.0f, 23.0f, 34.0f, 45.0f));
  EXPECT_THAT(product_output, ElementsAre(20.0f, 60.0f, 120.0f, 200.0f));
  PjRtBufferFree(sharded_results[0]);
  PjRtBufferFree(sharded_results[1]);

  void *execution_results[2] = {nullptr, nullptr};
  uint8_t has_futures = 0;
  void *execution_future_handles[2] = {nullptr, nullptr};
  XLAExecute(executable, /*num_arguments=*/2, arguments, is_donatable,
             /*num_results=*/2, execution_results, &has_futures,
             execution_future_handles);
  if (has_futures) {
    for (int i = 0; i < 2; ++i) {
      if (execution_future_handles[i] != nullptr) {
        FutureAwait(execution_future_handles[i]);
        FreeFuture(execution_future_handles[i]);
      }
    }
  }
  BufferToHost(execution_results[0], sum_output);
  BufferToHost(execution_results[1], product_output);
  EXPECT_THAT(sum_output, ElementsAre(12.0f, 23.0f, 34.0f, 45.0f));
  EXPECT_THAT(product_output, ElementsAre(20.0f, 60.0f, 120.0f, 200.0f));
  PjRtBufferFree(execution_results[0]);
  PjRtBufferFree(execution_results[1]);

  size_t serialized_size_in_bytes = 0;
  uint8_t *serialized =
      PjRtLoadedExecutableSerialize(executable, &serialized_size_in_bytes);
  ASSERT_NE(serialized, nullptr);
  EXPECT_GT(serialized_size_in_bytes, 0u);

  void *reloaded_executable = PjRtClientLoadSerializedExecutable(
      client, serialized, serialized_size_in_bytes,
      /*compile_options_proto=*/nullptr, /*compile_options_proto_size=*/0);
  free(serialized);
  ASSERT_NE(reloaded_executable, nullptr);

  void *reloaded_results[2] = {nullptr, nullptr};
  uint8_t has_reloaded_futures = 0;
  void *reloaded_future_handles[2] = {nullptr, nullptr};
  XLAExecuteSharded(reloaded_executable, /*num_arguments=*/2, arguments, device,
                    is_donatable, /*num_results=*/2, reloaded_results,
                    &has_reloaded_futures, reloaded_future_handles);
  if (has_reloaded_futures) {
    for (int i = 0; i < 2; ++i) {
      if (reloaded_future_handles[i] != nullptr) {
        FutureAwait(reloaded_future_handles[i]);
        FreeFuture(reloaded_future_handles[i]);
      }
    }
  }
  BufferToHost(reloaded_results[0], sum_output);
  BufferToHost(reloaded_results[1], product_output);
  EXPECT_THAT(sum_output, ElementsAre(12.0f, 23.0f, 34.0f, 45.0f));
  EXPECT_THAT(product_output, ElementsAre(20.0f, 60.0f, 120.0f, 200.0f));
  PjRtBufferFree(reloaded_results[0]);
  PjRtBufferFree(reloaded_results[1]);

  MlirModule second_module =
      mlirModuleCreateParse(context, makeStringRef(kAddMultiplyModule));
  ASSERT_NE(second_module.ptr, nullptr);
  void *proto_executable = ClientCompileWithProto(
      client, second_module, /*compile_options_proto=*/nullptr,
      /*compile_options_proto_size=*/0);
  ASSERT_NE(proto_executable, nullptr);

  ExecutableFree(proto_executable);
  ExecutableFree(reloaded_executable);
  ExecutableFree(executable);
  PjRtBufferFree(buffer_a);
  PjRtBufferFree(buffer_b);
  mlirModuleDestroy(second_module);
  mlirModuleDestroy(module);
  mlirContextDestroy(context);
  FreeClient(client);
}

TEST(IfrtCpuTest, ClientDeviceAndMemoryQueries) {
  ScopedErrorHandler error_guard;
  InitializeLogs();

  const char *error = nullptr;
  void *client = ifrt_make_pjrt_cpu_client(
      /*asynchronous=*/1, /*node_id=*/0, /*num_nodes=*/1,
      /*distributed_runtime_client=*/nullptr, &error);
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(client, nullptr);

  int num_devices = ifrt_client_device_count(client);
  int num_addressable_devices = ifrt_client_addressable_device_count(client);
  EXPECT_GT(num_devices, 0);
  EXPECT_EQ(num_devices, num_addressable_devices);
  EXPECT_EQ(ifrt_ClientProcessIndex(client), 0);

  const char *platform_name = ifrt_ClientGetPlatformName(client);
  ASSERT_NE(platform_name, nullptr);
  EXPECT_GT(std::string(platform_name).size(), 0u);
  free(const_cast<char *>(platform_name));

  std::vector<void *> devices(num_devices, nullptr);
  std::vector<void *> addressable_devices(num_addressable_devices, nullptr);
  std::vector<void *> all_devices(num_devices, nullptr);
  ifrt_client_devices(client, devices.data());
  ifrt_client_addressable_devices(client, addressable_devices.data());
  ifrt_client_all_devices(client, all_devices.data());
  ASSERT_NE(devices[0], nullptr);
  EXPECT_EQ(devices[0], addressable_devices[0]);
  EXPECT_EQ(devices[0], all_devices[0]);

  void *device = ifrt_ClientGetAddressableDevice(client, 0);
  ASSERT_EQ(device, devices[0]);
  int64_t global_id = ifrt_DeviceGetGlobalDeviceId(device);
  int64_t local_hardware_id = ifrt_DeviceGetLocalHardwareId(device);
  EXPECT_EQ(ifrt_ClientGetDevice(client, static_cast<int>(global_id)), device);
  EXPECT_EQ(ifrt_client_lookup_device(client, static_cast<int>(global_id)),
            device);
  EXPECT_EQ(ifrt_client_lookup_addressable_device(
                client, static_cast<int>(local_hardware_id)),
            device);
  EXPECT_TRUE(ifrt_DeviceIsAddressable(device));
  EXPECT_EQ(ifrt_DeviceGetProcessIndex(device), 0);
  EXPECT_EQ(ifrt_DeviceToClient(device), client);

  EXPECT_EQ(ifrt_DeviceGetAttributesSize(device), 0u);
  EXPECT_EQ(ifrt_DeviceGetAttributes(device, nullptr, 0), 0u);
  PJRT_NamedValue missing_attr{};
  EXPECT_FALSE(ifrt_DeviceGetAttribute(device, "coords", 6, &missing_attr));
  EXPECT_FALSE(ifrt_DeviceGetAttribute(device, "coords", 6, nullptr));

  const char *device_kind = ifrt_DeviceGetKind(device);
  ASSERT_NE(device_kind, nullptr);
  EXPECT_GT(std::string(device_kind).size(), 0u);
  free(const_cast<char *>(device_kind));

  void *default_memory = ifrt_DeviceGetDefaultMemory(device);
  ASSERT_NE(default_memory, nullptr);
  int32_t num_memories = 0;
  void **memories = ifrt_DeviceGetMemories(device, &num_memories);
  ASSERT_NE(memories, nullptr);
  EXPECT_GT(num_memories, 0);

  const char *memory_string = ifrt_MemoryToString(default_memory);
  ASSERT_NE(memory_string, nullptr);
  EXPECT_GT(std::string(memory_string).size(), 0u);
  free(const_cast<char *>(memory_string));

  void *memory_kind = ifrt_MemoryGetMemoryKind(default_memory);
  ASSERT_NE(memory_kind, nullptr);
  const char *memory_kind_string = ifrt_MemoryKindToString(memory_kind);
  ASSERT_NE(memory_kind_string, nullptr);
  EXPECT_STREQ(memory_kind_string, "device");

  void *memory_kind_from_string =
      ifrt_memory_kind_from_string(memory_kind_string);
  EXPECT_TRUE(ifrt_MemoryKindsAreEqual(memory_kind, memory_kind_from_string));
  free(const_cast<char *>(memory_kind_string));

  void *pinned_memory_kind = ifrt_memory_kind_from_string("pinned_host");
  ASSERT_NE(pinned_memory_kind, nullptr);
  EXPECT_TRUE(ifrt_memory_kind_has_value(pinned_memory_kind));
  EXPECT_FALSE(ifrt_MemoryKindsAreEqual(memory_kind, pinned_memory_kind));

  void *optional_memory_kind = ifrt_memory_kind_with_optional_memory_space();
  ASSERT_NE(optional_memory_kind, nullptr);
  EXPECT_FALSE(ifrt_memory_kind_has_value(optional_memory_kind));
  EXPECT_TRUE(ifrt_MemoryKindsAreEqual(memory_kind, optional_memory_kind));
  const char *optional_memory_kind_string =
      ifrt_MemoryKindToString(optional_memory_kind);
  ASSERT_NE(optional_memory_kind_string, nullptr);
  EXPECT_STREQ(optional_memory_kind_string, "device");
  free(const_cast<char *>(optional_memory_kind_string));

  free_ifrt_memory_kind(optional_memory_kind);
  free_ifrt_memory_kind(pinned_memory_kind);
  free_ifrt_memory_kind(memory_kind_from_string);
  free_ifrt_memory_kind(memory_kind);
  ifrt_FreeClient(client);
}

TEST(IfrtCpuTest, ArrayCreationShardingCompileExecuteAndSerialize) {
  ScopedErrorHandler error_guard;
  InitializeLogs();

  const char *error = nullptr;
  void *client = ifrt_make_pjrt_cpu_client(
      /*asynchronous=*/1, /*node_id=*/0, /*num_nodes=*/1,
      /*distributed_runtime_client=*/nullptr, &error);
  ASSERT_EQ(error, nullptr);
  ASSERT_NE(client, nullptr);

  void *device = ifrt_ClientGetAddressableDevice(client, 0);
  ASSERT_NE(device, nullptr);
  void *default_memory = ifrt_DeviceGetDefaultMemory(device);
  void *memory_kind = ifrt_MemoryGetMemoryKind(default_memory);

  float input_a[4] = {1.5f, 2.5f, 3.5f, 4.5f};
  float input_b[4] = {2.0f, 4.0f, 6.0f, 8.0f};
  int64_t shape[1] = {4};
  void *array_a = ifrt_client_make_single_shard_array_from_host_buffer(
      client, input_a, static_cast<int>(XlaPrimitiveType::kF32),
      /*num_dimensions=*/1, shape, /*semantics=*/0, device, memory_kind);
  void *array_b = ifrt_client_make_single_shard_array_from_host_buffer(
      client, input_b, static_cast<int>(XlaPrimitiveType::kF32),
      /*num_dimensions=*/1, shape, /*semantics=*/0, device, memory_kind);
  ASSERT_NE(array_a, nullptr);
  ASSERT_NE(array_b, nullptr);

  EXPECT_EQ(ifrt_array_ndims(array_a), 1);
  int64_t *array_shape = ifrt_array_shape(array_a);
  ASSERT_NE(array_shape, nullptr);
  EXPECT_EQ(array_shape[0], 4);
  delete[] array_shape;
  EXPECT_EQ(ifrt_array_to_client(array_a), client);

  void *sharding = ifrt_array_to_sharding(array_a);
  ASSERT_NE(sharding, nullptr);
  EXPECT_TRUE(ifrt_sharding_is_single_device_sharding(sharding));
  EXPECT_TRUE(ifrt_sharding_is_fully_replicated(sharding));
  EXPECT_EQ(ifrt_sharding_devices_size(sharding), 1);
  void *sharding_devices[1] = {nullptr};
  ifrt_sharding_to_device_list(sharding, sharding_devices);
  EXPECT_EQ(sharding_devices[0], device);
  const char *sharding_string = ifrt_sharding_to_string(sharding);
  ASSERT_NE(sharding_string, nullptr);
  EXPECT_GT(std::string(sharding_string).size(), 0u);
  free(const_cast<char *>(sharding_string));
  free_ifrt_sharding(sharding);

  void *copied_array = ifrt_copy_array(array_a);
  ASSERT_NE(copied_array, nullptr);
  int32_t num_shards = 0;
  void **shards = ifrt_array_disassemble_into_single_device_arrays(
      copied_array, /*semantics=*/0, /*single_device_shard_semantics=*/0,
      &num_shards);
  ASSERT_EQ(num_shards, 1);
  float shard_output[4] = {0.0f};
  ifrt_array_copy_to_host_buffer(shards[0], shard_output);
  EXPECT_THAT(shard_output, ElementsAre(1.5f, 2.5f, 3.5f, 4.5f));
  ifrt_free_array(shards[0]);
  delete[] shards;
  ifrt_free_array(copied_array);

  MlirContext context = mlirContextCreate();
  RegisterDialects(context);
  MlirModule module =
      mlirModuleCreateParse(context, makeStringRef(kAddMultiplyModule));
  ASSERT_NE(module.ptr, nullptr);

  void *executable =
      ifrt_compile(client, module, /*device_id=*/0, /*mesh_ids=*/nullptr,
                   /*num_mesh_ids=*/0, /*xla_gpu_cuda_data_dir=*/"",
                   /*use_shardy_partitioner=*/false, /*num_replicas=*/1,
                   /*num_partitions=*/1, /*use_spmd_partitioning=*/false,
                   /*kernel_cache_enabled=*/false, /*kernel_cache_path=*/"",
                   /*autotune_cache_enabled=*/false, /*autotune_cache_path=*/"",
                   /*process_id=*/0, /*xla_enable_enzyme_comms_opt=*/false);
  ASSERT_NE(executable, nullptr);
  EXPECT_EQ(ifrt_loaded_executable_client(executable), client);
  EXPECT_EQ(ifrt_loaded_executable_num_devices(executable), 1);

  JLCompiledMemoryStats memory_statistics{};
  ifrt_loaded_executable_get_compiled_memory_stats(executable,
                                                   &memory_statistics);
  void *hlo_modules[4] = {nullptr};
  int32_t num_modules = 0;
  ifrt_loaded_executable_get_hlo_modules(executable, hlo_modules, &num_modules);
  ASSERT_EQ(num_modules, 1);
  FreeHloModule(hlo_modules[0]);

  void *arguments[2] = {array_a, array_b};
  uint8_t is_donatable[2] = {0, 0};
  void *results[2] = {nullptr, nullptr};
  uint8_t has_future = 0;
  void *status_future = nullptr;
  ifrt_loaded_executable_execute(executable, /*num_arguments=*/2, arguments,
                                 is_donatable, /*num_results=*/2, results,
                                 &has_future, &status_future);
  ASSERT_NE(has_future, 0u);
  ASSERT_NE(status_future, nullptr);
  ifrt_future_await(status_future);
  EXPECT_NE(ifrt_future_is_ready(status_future), 0u);
  ifrt_free_future(status_future);

  float sum_output[4] = {0.0f};
  float product_output[4] = {0.0f};
  ifrt_array_copy_to_host_buffer(results[0], sum_output);
  void *copy_future =
      ifrt_CopyArrayToHostBuffer(results[1], product_output, /*semantics=*/0);
  ifrt_future_await(copy_future);
  ifrt_free_future(copy_future);

  EXPECT_THAT(sum_output, ElementsAre(3.5f, 6.5f, 9.5f, 12.5f));
  EXPECT_THAT(product_output, ElementsAre(3.0f, 10.0f, 21.0f, 36.0f));
  ifrt_free_array(results[0]);
  ifrt_free_array(results[1]);

  size_t serialized_size_in_bytes = 0;
  uint8_t *serialized =
      ifrt_loaded_executable_serialize(executable, &serialized_size_in_bytes);
  ASSERT_NE(serialized, nullptr);
  EXPECT_GT(serialized_size_in_bytes, 0u);

  void *reloaded_executable = ifrt_client_load_serialized_executable(
      client, serialized, serialized_size_in_bytes,
      /*compile_options_proto=*/nullptr, /*compile_options_proto_size=*/0);
  free(serialized);
  ASSERT_NE(reloaded_executable, nullptr);

  void *reloaded_results[2] = {nullptr, nullptr};
  uint8_t reloaded_has_future = 0;
  void *reloaded_status = nullptr;
  ifrt_loaded_executable_execute(reloaded_executable, /*num_arguments=*/2,
                                 arguments, is_donatable, /*num_results=*/2,
                                 reloaded_results, &reloaded_has_future,
                                 &reloaded_status);
  ifrt_future_await(reloaded_status);
  ifrt_free_future(reloaded_status);
  ifrt_array_copy_to_host_buffer(reloaded_results[0], sum_output);
  ifrt_array_copy_to_host_buffer(reloaded_results[1], product_output);
  EXPECT_THAT(sum_output, ElementsAre(3.5f, 6.5f, 9.5f, 12.5f));
  EXPECT_THAT(product_output, ElementsAre(3.0f, 10.0f, 21.0f, 36.0f));
  ifrt_free_array(reloaded_results[0]);
  ifrt_free_array(reloaded_results[1]);

  ifrt_loaded_executable_dtor(reloaded_executable);
  ifrt_loaded_executable_dtor(executable);
  ifrt_free_array(array_a);
  ifrt_free_array(array_b);
  free_ifrt_memory_kind(memory_kind);
  mlirModuleDestroy(module);
  mlirContextDestroy(context);
  ifrt_FreeClient(client);
}
