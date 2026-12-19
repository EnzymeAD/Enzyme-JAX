// End-to-end 4-device CPU SPMD tests for batched EnzymeXLA JIT calls and
// LAPACK operations (regression test for EnzymeAD/Reactant.jl#3984).

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#ifdef _WIN32
#include <stdlib.h>
#endif

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "src/enzyme_ad/jax/ReactantExtra/test/reactant_extra_test.h"

using ::reactant_test::appendMlirStringRef;
using ::reactant_test::makeStringRef;
using ::reactant_test::ScopedErrorHandler;
using ::reactant_test::XlaPrimitiveType;
using ::testing::HasSubstr;
using ::testing::Not;

namespace {

std::atomic<int64_t> g_dgetrf_calls{0};
std::atomic<int64_t> g_scale_add_bias_calls{0};

// Reference Fortran-ABI column-major partial-pivoting LU factorization
// matching LAPACK's `dgetrf_`.
extern "C" void test_dgetrf_(const int64_t *m_ptr, const int64_t *n_ptr,
                             double *a, const int64_t *lda_ptr, int64_t *ipiv,
                             int64_t *info) {
  g_dgetrf_calls.fetch_add(1, std::memory_order_relaxed);
  const int64_t m = *m_ptr;
  const int64_t n = *n_ptr;
  const int64_t lda = *lda_ptr;
  const int64_t k_max = std::min(m, n);
  *info = 0;

  for (int64_t k = 0; k < k_max; ++k) {
    int64_t pivot_row = k;
    double max_val = std::abs(a[k + k * lda]);
    for (int64_t i = k + 1; i < m; ++i) {
      double v = std::abs(a[i + k * lda]);
      if (v > max_val) {
        max_val = v;
        pivot_row = i;
      }
    }
    ipiv[k] = pivot_row + 1;  // 1-based Fortran pivot index.
    if (max_val == 0.0) {
      if (*info == 0)
        *info = k + 1;
      continue;
    }
    if (pivot_row != k) {
      for (int64_t j = 0; j < n; ++j)
        std::swap(a[k + j * lda], a[pivot_row + j * lda]);
    }
    const double diag = a[k + k * lda];
    for (int64_t i = k + 1; i < m; ++i)
      a[i + k * lda] /= diag;
    for (int64_t j = k + 1; j < n; ++j) {
      const double u_kj = a[k + j * lda];
      for (int64_t i = k + 1; i < m; ++i)
        a[i + j * lda] -= a[i + k * lda] * u_kj;
    }
  }
}

// Kernel taking a 5-element input slice, a 5-element invariant bias vector,
// and a 5-element output slice: out[j] = 2 * in[j] + bias[j].
extern "C" void test_scale_add_bias(const double *in, const double *bias,
                                    double *out) {
  g_scale_add_bias_calls.fetch_add(1, std::memory_order_relaxed);
  for (int64_t j = 0; j < 5; ++j)
    out[j] = 2.0 * in[j] + bias[j];
}

// Unbatched kernel taking an 8-element vector and adding 1.0 to each element.
extern "C" void test_add_one_unbatched(const double *in, double *out) {
  for (int64_t i = 0; i < 8; ++i)
    out[i] = in[i] + 1.0;
}

void initRuntimeOnce() {
  static const bool initialized = []() {
    // Configure 4 host CPU devices before XLA parses XLA_FLAGS on first client
    // creation (avoids adding an `env` attribute in BUILD that would collide
    // with the OSS Copybara `env = {"LD_LIBRARY_PATH": ...}` rewrite).
#ifdef _WIN32
    _putenv_s("XLA_FLAGS", "--xla_force_host_platform_device_count=4");
#else
    setenv("XLA_FLAGS", "--xla_force_host_platform_device_count=4",
           /*overwrite=*/1);
#endif
    InitializeLogs();
    RegisterEnzymeXLACPUHandler();
    registerReactantXLAFFI();
    EnzymeJaXMapSymbol("enzymexla_lapack_dgetrf_",
                       reinterpret_cast<void *>(&test_dgetrf_));
    EnzymeJaXMapSymbol("test_scale_add_bias",
                       reinterpret_cast<void *>(&test_scale_add_bias));
    EnzymeJaXMapSymbol("test_add_one_unbatched",
                       reinterpret_cast<void *>(&test_add_one_unbatched));
    return true;
  }();
  (void)initialized;
}

// Builds a deterministic invertible `n x n` matrix for batch element `b` that
// requires non-trivial partial pivoting (row permutation).
void fillInvertibleMatrix(int64_t b, int64_t n, double *dst_row_major) {
  // Cyclic row shift by (b % n + 1) guarantees non-trivial pivoting while
  // strict diagonal dominance in the unshifted matrix guarantees nonsingularity
  // and good conditioning.
  const int64_t shift = (b % (n - 1)) + 1;
  for (int64_t r = 0; r < n; ++r) {
    const int64_t shifted_r = (r + shift) % n;
    for (int64_t c = 0; c < n; ++c) {
      double val = 0.25 * static_cast<double>((b + 1) * (r + 1) + (c + 1));
      if (shifted_r == c)
        val += 20.0 + static_cast<double>(b);
      dst_row_major[r * n + c] = val;
    }
  }
}

// Checks `P * A == L * U` for a single `n x n` matrix in row-major order.
void verifyLuFactorization(int64_t b, int64_t n, const double *a_orig,
                           const double *factors, const int32_t *perm,
                           int32_t info) {
  EXPECT_EQ(info, 0) << "batch " << b;

  std::vector<bool> seen(n, false);
  for (int64_t r = 0; r < n; ++r) {
    ASSERT_GE(perm[r], 1) << "batch " << b << " row " << r;
    ASSERT_LE(perm[r], n) << "batch " << b << " row " << r;
    EXPECT_FALSE(seen[perm[r] - 1]) << "duplicate perm entry in batch " << b;
    seen[perm[r] - 1] = true;
  }

  for (int64_t r = 0; r < n; ++r) {
    for (int64_t c = 0; c < n; ++c) {
      double lu_rc = 0.0;
      const int64_t k_lim = std::min(r, c);
      for (int64_t k = 0; k <= k_lim; ++k) {
        const double l_rk = (r == k) ? 1.0 : factors[r * n + k];
        const double u_kc = factors[k * n + c];
        lu_rc += l_rk * u_kc;
      }
      const double pa_rc = a_orig[(perm[r] - 1) * n + c];
      EXPECT_NEAR(lu_rc, pa_rc, 1e-10)
          << "batch=" << b << " r=" << r << " c=" << c;
    }
  }
}

// Runs a textual MLIR pass pipeline on `module`.
void runPipeline(MlirContext context, MlirModule module, const char *pipeline) {
  MlirPassManager pm = mlirPassManagerCreate(context);
  MlirOpPassManager op_pm = mlirPassManagerGetAsOpPassManager(pm);
  std::string parse_errors;
  MlirLogicalResult parsed = mlirParsePassPipeline(
      op_pm, makeStringRef(pipeline), &appendMlirStringRef, &parse_errors);
  ASSERT_NE(parsed.value, 0) << "Failed to parse pipeline '" << pipeline
                             << "': " << parse_errors;
  MlirLogicalResult ran =
      mlirPassManagerRunOnOp(pm, mlirModuleGetOperation(module));
  mlirPassManagerDestroy(pm);
  ASSERT_NE(ran.value, 0) << "Pass pipeline failed: " << pipeline;
}

// Returns the compiled HLO module text for `executable`.
std::string getCompiledHloString(void *executable) {
  void *hlo_modules[4] = {nullptr};
  int32_t num_modules = 0;
  ifrt_loaded_executable_get_hlo_modules(executable, hlo_modules, &num_modules);
  EXPECT_EQ(num_modules, 1);
  if (num_modules < 1 || hlo_modules[0] == nullptr)
    return "";
  const char *text = HloModuleToString(hlo_modules[0], /*print_options=*/0);
  std::string result = text ? std::string(text) : "";
  free(const_cast<char *>(text));
  FreeHloModule(hlo_modules[0]);
  return result;
}

struct Ifrt4DeviceEnv {
  void *client = nullptr;
  std::vector<void *> devices;
  void *memory_kind = nullptr;
  MlirDialectRegistry registry{nullptr};
  MlirContext context{nullptr};

  void setUp() {
    initRuntimeOnce();
    const char *error = nullptr;
    client = ifrt_make_pjrt_cpu_client(
        /*asynchronous=*/1, /*node_id=*/0, /*num_nodes=*/1,
        /*distributed_runtime_client=*/nullptr, &error);
    ASSERT_EQ(error, nullptr) << (error ? error : "");
    ASSERT_NE(client, nullptr);

    const int num_devices = ifrt_client_device_count(client);
    ASSERT_EQ(num_devices, 4)
        << "Expected 4 host CPU devices via XLA_FLAGS="
           "--xla_force_host_platform_device_count=4";

    devices.assign(num_devices, nullptr);
    ifrt_client_addressable_devices(client, devices.data());
    void *default_memory = ifrt_DeviceGetDefaultMemory(devices[0]);
    memory_kind = ifrt_MemoryGetMemoryKind(default_memory);

    registry = mlirDialectRegistryCreate();
    InitializeRegistry(registry);
    InitializePasses(registry);
    context = mlirContextCreate();
    mlirContextAppendDialectRegistry(context, registry);
    RegisterDialects(context);
  }

  void *makeIfrtSharding(const char *mesh_attr_str,
                         const char *sharding_attr_str) {
    MlirAttribute mesh_attr =
        mlirAttributeParseGet(context, makeStringRef(mesh_attr_str));
    MlirAttribute sharding_attr =
        mlirAttributeParseGet(context, makeStringRef(sharding_attr_str));
    EXPECT_NE(mesh_attr.ptr, nullptr);
    EXPECT_NE(sharding_attr.ptr, nullptr);
    void *hlo_sharding =
        hloShardingFromTensorShardingAttr(sharding_attr, mesh_attr);
    EXPECT_NE(hlo_sharding, nullptr);
    void *ifrt_sharding = ifrt_sharding_from_xla_hlo_sharding(
        client, devices.data(), static_cast<int32_t>(devices.size()),
        memory_kind, hlo_sharding);
    free_hlo_sharding(hlo_sharding);
    return ifrt_sharding;
  }

  template <typename T>
  void *makeShardedArray(const std::vector<int64_t> &global_shape,
                         const std::vector<int64_t> &shard_shape,
                         XlaPrimitiveType dtype, void *ifrt_sharding,
                         const std::vector<std::vector<T>> &shard_data) {
    std::vector<void *> single_shards(devices.size(), nullptr);
    for (size_t d = 0; d < devices.size(); ++d) {
      single_shards[d] = ifrt_client_make_single_shard_array_from_host_buffer(
          client, const_cast<T *>(shard_data[d].data()),
          static_cast<int>(dtype), static_cast<int>(shard_shape.size()),
          shard_shape.data(), /*semantics=*/0, devices[d], memory_kind);
      EXPECT_NE(single_shards[d], nullptr);
    }
    void *assembled = ifrt_client_assemble_array_from_single_shards(
        client, static_cast<int32_t>(global_shape.size()), global_shape.data(),
        ifrt_sharding, static_cast<int32_t>(single_shards.size()),
        single_shards.data(), /*semantics=*/0);
    for (void *s : single_shards)
      ifrt_free_array(s);
    return assembled;
  }

  template <typename T>
  std::vector<std::vector<T>> readShards(void *array,
                                         int64_t elements_per_shard) {
    int32_t num_shards = 0;
    void **shards = ifrt_array_disassemble_into_single_device_arrays(
        array, /*semantics=*/0, /*single_device_shard_semantics=*/0,
        &num_shards);
    EXPECT_TRUE(ScopedErrorHandler::error().empty())
        << "disassemble error: " << ScopedErrorHandler::error();
    EXPECT_EQ(num_shards, static_cast<int32_t>(devices.size()));
    std::vector<std::vector<T>> out(num_shards);
    for (int32_t d = 0; d < num_shards; ++d) {
      out[d].resize(elements_per_shard);
      ifrt_array_copy_to_host_buffer(shards[d], out[d].data());
      EXPECT_TRUE(ScopedErrorHandler::error().empty())
          << "copy shard " << d << " error: " << ScopedErrorHandler::error();
      ifrt_free_array(shards[d]);
    }
    delete[] shards;
    return out;
  }

  void tearDown() {
    if (context.ptr != nullptr)
      mlirContextDestroy(context);
    if (registry.ptr != nullptr)
      mlirDialectRegistryDestroy(registry);
    if (memory_kind != nullptr)
      free_ifrt_memory_kind(memory_kind);
    if (client != nullptr)
      ifrt_FreeClient(client);
  }
};

static constexpr const char *kCpuLapackToJitPipeline =
    "builtin.module("
    "lower-enzymexla-lapack{backend=cpu blas_int_width=64},"
    "enzyme-hlo-opt,"
    "lower-affine,"
    "convert-scf-to-cf,"
    "convert-polygeist-to-llvm{backend=cpu preserve-xla-funcs=true},"
    "lower-jit,"
    "symbol-dce)";

// Regression test for EnzymeAD/Reactant.jl#3984 (Shardy partitioner mode).
// 8x5x5 f64 batch sharded over 4 CPU devices must run local 2x5x5 `dgetrf_`
// calls per device with zero `all-gather`, 8 total LAPACK calls (not 32),
// sharded outputs, and exact LU results.
TEST(BatchPartitionerTest, GetrfBatched1DShardy) {
  ScopedErrorHandler error_guard;
  Ifrt4DeviceEnv env;
  ASSERT_NO_FATAL_FAILURE(env.setUp());

  static constexpr const char *kMlir = R"mlir(
module @issue_3984_shardy {
  sdy.mesh @mesh = <["batch"=4]>
  func.func @main(
      %arg0: tensor<8x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}, {}, {}]>})
      -> (tensor<8x5x5xf64>, tensor<8x5xi32>, tensor<8x5xi32>, tensor<8xi32>) {
    %0:4 = enzymexla.lapack.getrf %arg0
        : (tensor<8x5x5xf64>) -> (tensor<8x5x5xf64>, tensor<8x5xi32>, tensor<8x5xi32>, tensor<8xi32>)
    return %0#0, %0#1, %0#2, %0#3
        : tensor<8x5x5xf64>, tensor<8x5xi32>, tensor<8x5xi32>, tensor<8xi32>
  }
}
)mlir";

  MlirModule module = mlirModuleCreateParse(env.context, makeStringRef(kMlir));
  ASSERT_NE(module.ptr, nullptr);
  ASSERT_NO_FATAL_FAILURE(
      runPipeline(env.context, module, kCpuLapackToJitPipeline));

  const int64_t mesh_ids[4] = {0, 1, 2, 3};
  void *executable = ifrt_compile(
      env.client, module, /*device_id=*/-1, mesh_ids, /*num_mesh_ids=*/4,
      /*xla_gpu_cuda_data_dir=*/"", /*use_shardy_partitioner=*/true,
      /*num_replicas=*/1, /*num_partitions=*/4, /*use_spmd_partitioning=*/true,
      /*kernel_cache_enabled=*/false, /*kernel_cache_path=*/"",
      /*autotune_cache_enabled=*/false, /*autotune_cache_path=*/"",
      /*process_id=*/0, /*xla_enable_enzyme_comms_opt=*/false);
  ASSERT_NE(executable, nullptr) << ScopedErrorHandler::error();
  EXPECT_TRUE(ScopedErrorHandler::error().empty())
      << ScopedErrorHandler::error();

  std::string hlo = getCompiledHloString(executable);
  EXPECT_THAT(hlo, Not(HasSubstr("all-gather"))) << hlo;
  EXPECT_THAT(hlo, HasSubstr("custom_call_target=\"enzymexla_compile_cpu\""))
      << hlo;
  EXPECT_THAT(hlo, HasSubstr("f64[2,5,5]")) << hlo;
  EXPECT_THAT(hlo, Not(HasSubstr("f64[8,5,5]"))) << hlo;

  // Build 8 invertible 5x5 matrices split as 4 shards of 2x5x5.
  constexpr int64_t kBatch = 8;
  constexpr int64_t kN = 5;
  constexpr int64_t kLocalBatch = 2;
  std::vector<double> global_a(kBatch * kN * kN);
  for (int64_t b = 0; b < kBatch; ++b)
    fillInvertibleMatrix(b, kN, &global_a[b * kN * kN]);

  std::vector<std::vector<double>> shard_a(4);
  for (int d = 0; d < 4; ++d) {
    shard_a[d].assign(global_a.begin() + d * kLocalBatch * kN * kN,
                      global_a.begin() + (d + 1) * kLocalBatch * kN * kN);
  }

  void *in_sharding = env.makeIfrtSharding(
      "#sdy.mesh<[\"batch\"=4]>",
      "#sdy.sharding<@mesh, [{\"batch\"}, {}, {}]>");
  void *input_array =
      env.makeShardedArray({kBatch, kN, kN}, {kLocalBatch, kN, kN},
                           XlaPrimitiveType::kF64, in_sharding, shard_a);
  ASSERT_NE(input_array, nullptr);

  g_dgetrf_calls.store(0, std::memory_order_relaxed);
  void *args[1] = {input_array};
  uint8_t donatable[1] = {0};
  void *results[4] = {nullptr, nullptr, nullptr, nullptr};
  uint8_t has_future = 0;
  void *status_future = nullptr;
  ifrt_loaded_executable_execute(executable, /*num_arguments=*/1, args,
                                 donatable, /*num_results=*/4, results,
                                 &has_future, &status_future);
  if (has_future && status_future != nullptr) {
    ifrt_future_await(status_future);
    ifrt_free_future(status_future);
  }
  ASSERT_TRUE(ScopedErrorHandler::error().empty())
      << ScopedErrorHandler::error();

  // Exactly 8 LAPACK calls across all 4 devices (2 per device), not 32.
  EXPECT_EQ(g_dgetrf_calls.load(std::memory_order_relaxed), kBatch);

  // Every output must remain sharded across the 4 devices (not replicated).
  for (int r = 0; r < 4; ++r) {
    void *res_sharding = ifrt_array_to_sharding(results[r]);
    ASSERT_NE(res_sharding, nullptr);
    EXPECT_FALSE(ifrt_sharding_is_fully_replicated(res_sharding))
        << "result " << r << " unexpectedly replicated";
    free_ifrt_sharding(res_sharding);
  }

  auto factors_shards = env.readShards<double>(results[0], kLocalBatch * kN * kN);
  auto perm_shards = env.readShards<int32_t>(results[2], kLocalBatch * kN);
  auto info_shards = env.readShards<int32_t>(results[3], kLocalBatch);

  for (int d = 0; d < 4; ++d) {
    for (int64_t lb = 0; lb < kLocalBatch; ++lb) {
      const int64_t b = d * kLocalBatch + lb;
      verifyLuFactorization(b, kN, &global_a[b * kN * kN],
                            &factors_shards[d][lb * kN * kN],
                            &perm_shards[d][lb * kN], info_shards[d][lb]);
    }
  }

  for (void *res : results)
    ifrt_free_array(res);
  ifrt_free_array(input_array);
  free_ifrt_sharding(in_sharding);
  ifrt_loaded_executable_dtor(executable);
  mlirModuleDestroy(module);
  env.tearDown();
}

// Same 8x5x5 batch sharding through GSPMD (`use_shardy_partitioner=false`).
TEST(BatchPartitionerTest, GetrfBatched1DGspmd) {
  ScopedErrorHandler error_guard;
  Ifrt4DeviceEnv env;
  ASSERT_NO_FATAL_FAILURE(env.setUp());

  static constexpr const char *kMlir = R"mlir(
module @issue_3984_gspmd {
  sdy.mesh @mesh = <["batch"=4]>
  func.func @main(
      %arg0: tensor<8x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}, {}, {}]>})
      -> (tensor<8x5x5xf64>, tensor<8x5xi32>, tensor<8x5xi32>, tensor<8xi32>) {
    %0:4 = enzymexla.lapack.getrf %arg0
        : (tensor<8x5x5xf64>) -> (tensor<8x5x5xf64>, tensor<8x5xi32>, tensor<8x5xi32>, tensor<8xi32>)
    return %0#0, %0#1, %0#2, %0#3
        : tensor<8x5x5xf64>, tensor<8x5xi32>, tensor<8x5xi32>, tensor<8xi32>
  }
}
)mlir";

  MlirModule module = mlirModuleCreateParse(env.context, makeStringRef(kMlir));
  ASSERT_NE(module.ptr, nullptr);
  ASSERT_NO_FATAL_FAILURE(
      runPipeline(env.context, module, kCpuLapackToJitPipeline));
  ASSERT_NO_FATAL_FAILURE(runPipeline(
      env.context, module,
      "builtin.module(sdy-propagation-pipeline,sdy-close-shardings,"
      "xla-sdy-stablehlo-export-pipeline)"));

  const int64_t mesh_ids[4] = {0, 1, 2, 3};
  void *executable = ifrt_compile(
      env.client, module, /*device_id=*/-1, mesh_ids, /*num_mesh_ids=*/4,
      /*xla_gpu_cuda_data_dir=*/"", /*use_shardy_partitioner=*/false,
      /*num_replicas=*/1, /*num_partitions=*/4, /*use_spmd_partitioning=*/true,
      /*kernel_cache_enabled=*/false, /*kernel_cache_path=*/"",
      /*autotune_cache_enabled=*/false, /*autotune_cache_path=*/"",
      /*process_id=*/0, /*xla_enable_enzyme_comms_opt=*/false);
  ASSERT_NE(executable, nullptr) << ScopedErrorHandler::error();

  std::string hlo = getCompiledHloString(executable);
  EXPECT_THAT(hlo, Not(HasSubstr("all-gather"))) << hlo;
  EXPECT_THAT(hlo, HasSubstr("f64[2,5,5]")) << hlo;
  EXPECT_THAT(hlo, Not(HasSubstr("f64[8,5,5]"))) << hlo;

  constexpr int64_t kBatch = 8;
  constexpr int64_t kN = 5;
  constexpr int64_t kLocalBatch = 2;
  std::vector<double> global_a(kBatch * kN * kN);
  for (int64_t b = 0; b < kBatch; ++b)
    fillInvertibleMatrix(b + 10, kN, &global_a[b * kN * kN]);

  std::vector<std::vector<double>> shard_a(4);
  for (int d = 0; d < 4; ++d) {
    shard_a[d].assign(global_a.begin() + d * kLocalBatch * kN * kN,
                      global_a.begin() + (d + 1) * kLocalBatch * kN * kN);
  }

  void *in_sharding = env.makeIfrtSharding(
      "#sdy.mesh<[\"batch\"=4]>",
      "#sdy.sharding<@mesh, [{\"batch\"}, {}, {}]>");
  void *input_array =
      env.makeShardedArray({kBatch, kN, kN}, {kLocalBatch, kN, kN},
                           XlaPrimitiveType::kF64, in_sharding, shard_a);

  g_dgetrf_calls.store(0, std::memory_order_relaxed);
  void *args[1] = {input_array};
  uint8_t donatable[1] = {0};
  void *results[4] = {nullptr, nullptr, nullptr, nullptr};
  uint8_t has_future = 0;
  void *status_future = nullptr;
  ifrt_loaded_executable_execute(executable, /*num_arguments=*/1, args,
                                 donatable, /*num_results=*/4, results,
                                 &has_future, &status_future);
  if (has_future && status_future != nullptr) {
    ifrt_future_await(status_future);
    ifrt_free_future(status_future);
  }
  ASSERT_TRUE(ScopedErrorHandler::error().empty())
      << ScopedErrorHandler::error();
  EXPECT_EQ(g_dgetrf_calls.load(std::memory_order_relaxed), kBatch);

  auto factors_shards = env.readShards<double>(results[0], kLocalBatch * kN * kN);
  auto perm_shards = env.readShards<int32_t>(results[2], kLocalBatch * kN);
  auto info_shards = env.readShards<int32_t>(results[3], kLocalBatch);
  for (int d = 0; d < 4; ++d) {
    for (int64_t lb = 0; lb < kLocalBatch; ++lb) {
      const int64_t b = d * kLocalBatch + lb;
      verifyLuFactorization(b, kN, &global_a[b * kN * kN],
                            &factors_shards[d][lb * kN * kN],
                            &perm_shards[d][lb * kN], info_shards[d][lb]);
    }
  }

  for (void *res : results)
    ifrt_free_array(res);
  ifrt_free_array(input_array);
  free_ifrt_sharding(in_sharding);
  ifrt_loaded_executable_dtor(executable);
  mlirModuleDestroy(module);
  env.tearDown();
}

// 2D batch sharding: 4x6x5x5 sharded over a 2x2 device mesh <["x"=2, "y"=2]>.
TEST(BatchPartitionerTest, GetrfBatched2DShardy) {
  ScopedErrorHandler error_guard;
  Ifrt4DeviceEnv env;
  ASSERT_NO_FATAL_FAILURE(env.setUp());

  static constexpr const char *kMlir = R"mlir(
module @batched_2d_shardy {
  sdy.mesh @mesh = <["x"=2, "y"=2]>
  func.func @main(
      %arg0: tensor<4x6x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}, {"y"}, {}, {}]>})
      -> (tensor<4x6x5x5xf64>, tensor<4x6x5xi32>, tensor<4x6x5xi32>, tensor<4x6xi32>) {
    %0:4 = enzymexla.lapack.getrf %arg0
        : (tensor<4x6x5x5xf64>) -> (tensor<4x6x5x5xf64>, tensor<4x6x5xi32>, tensor<4x6x5xi32>, tensor<4x6xi32>)
    return %0#0, %0#1, %0#2, %0#3
        : tensor<4x6x5x5xf64>, tensor<4x6x5xi32>, tensor<4x6x5xi32>, tensor<4x6xi32>
  }
}
)mlir";

  MlirModule module = mlirModuleCreateParse(env.context, makeStringRef(kMlir));
  ASSERT_NE(module.ptr, nullptr);
  ASSERT_NO_FATAL_FAILURE(
      runPipeline(env.context, module, kCpuLapackToJitPipeline));

  const int64_t mesh_ids[4] = {0, 1, 2, 3};
  void *executable = ifrt_compile(
      env.client, module, /*device_id=*/-1, mesh_ids, /*num_mesh_ids=*/4,
      /*xla_gpu_cuda_data_dir=*/"", /*use_shardy_partitioner=*/true,
      /*num_replicas=*/1, /*num_partitions=*/4, /*use_spmd_partitioning=*/true,
      /*kernel_cache_enabled=*/false, /*kernel_cache_path=*/"",
      /*autotune_cache_enabled=*/false, /*autotune_cache_path=*/"",
      /*process_id=*/0, /*xla_enable_enzyme_comms_opt=*/false);
  ASSERT_NE(executable, nullptr) << ScopedErrorHandler::error();

  std::string hlo = getCompiledHloString(executable);
  EXPECT_THAT(hlo, Not(HasSubstr("all-gather"))) << hlo;
  EXPECT_THAT(hlo, HasSubstr("f64[2,3,5,5]")) << hlo;
  EXPECT_THAT(hlo, Not(HasSubstr("f64[4,6,5,5]"))) << hlo;

  constexpr int64_t kX = 4;
  constexpr int64_t kY = 6;
  constexpr int64_t kN = 5;
  constexpr int64_t kLocalX = 2;
  constexpr int64_t kLocalY = 3;
  std::vector<double> global_a(kX * kY * kN * kN);
  for (int64_t x = 0; x < kX; ++x) {
    for (int64_t y = 0; y < kY; ++y) {
      const int64_t b = x * kY + y;
      fillInvertibleMatrix(b + 30, kN, &global_a[b * kN * kN]);
    }
  }

  std::vector<std::vector<double>> shard_a(4);
  for (int dx = 0; dx < 2; ++dx) {
    for (int dy = 0; dy < 2; ++dy) {
      const int d = dx * 2 + dy;
      shard_a[d].resize(kLocalX * kLocalY * kN * kN);
      for (int64_t lx = 0; lx < kLocalX; ++lx) {
        for (int64_t ly = 0; ly < kLocalY; ++ly) {
          const int64_t gx = dx * kLocalX + lx;
          const int64_t gy = dy * kLocalY + ly;
          const int64_t gb = gx * kY + gy;
          const int64_t lb = lx * kLocalY + ly;
          std::copy_n(&global_a[gb * kN * kN], kN * kN,
                      &shard_a[d][lb * kN * kN]);
        }
      }
    }
  }

  void *in_sharding = env.makeIfrtSharding(
      "#sdy.mesh<[\"x\"=2, \"y\"=2]>",
      "#sdy.sharding<@mesh, [{\"x\"}, {\"y\"}, {}, {}]>");
  void *input_array =
      env.makeShardedArray({kX, kY, kN, kN}, {kLocalX, kLocalY, kN, kN},
                           XlaPrimitiveType::kF64, in_sharding, shard_a);

  g_dgetrf_calls.store(0, std::memory_order_relaxed);
  void *args[1] = {input_array};
  uint8_t donatable[1] = {0};
  void *results[4] = {nullptr, nullptr, nullptr, nullptr};
  uint8_t has_future = 0;
  void *status_future = nullptr;
  ifrt_loaded_executable_execute(executable, /*num_arguments=*/1, args,
                                 donatable, /*num_results=*/4, results,
                                 &has_future, &status_future);
  if (has_future && status_future != nullptr) {
    ifrt_future_await(status_future);
    ifrt_free_future(status_future);
  }
  ASSERT_TRUE(ScopedErrorHandler::error().empty())
      << ScopedErrorHandler::error();
  // 24 total matrices (6 per device), NOT 96.
  EXPECT_EQ(g_dgetrf_calls.load(std::memory_order_relaxed), kX * kY);

  auto factors_shards =
      env.readShards<double>(results[0], kLocalX * kLocalY * kN * kN);
  auto perm_shards = env.readShards<int32_t>(results[2], kLocalX * kLocalY * kN);
  auto info_shards = env.readShards<int32_t>(results[3], kLocalX * kLocalY);

  for (int dx = 0; dx < 2; ++dx) {
    for (int dy = 0; dy < 2; ++dy) {
      const int d = dx * 2 + dy;
      for (int64_t lx = 0; lx < kLocalX; ++lx) {
        for (int64_t ly = 0; ly < kLocalY; ++ly) {
          const int64_t gx = dx * kLocalX + lx;
          const int64_t gy = dy * kLocalY + ly;
          const int64_t gb = gx * kY + gy;
          const int64_t lb = lx * kLocalY + ly;
          verifyLuFactorization(gb, kN, &global_a[gb * kN * kN],
                                &factors_shards[d][lb * kN * kN],
                                &perm_shards[d][lb * kN], info_shards[d][lb]);
        }
      }
    }
  }

  for (void *res : results)
    ifrt_free_array(res);
  ifrt_free_array(input_array);
  free_ifrt_sharding(in_sharding);
  ifrt_loaded_executable_dtor(executable);
  mlirModuleDestroy(module);
  env.tearDown();
}

// Non-divisible batch dimension: 5x5x5 sharded across 4 CPU devices (padded
// shard size 2x5x5) must execute without gathering `f64` matrices or OOB
// reads/writes, verified via PJRT multi-device execution.
TEST(BatchPartitionerTest, GetrfBatchedNonDivisibleGspmd) {
  ScopedErrorHandler error_guard;
  initRuntimeOnce();

  void *pjrt_client = MakeCPUClient(/*asynchronous=*/1, /*node_id=*/0);
  ASSERT_NE(pjrt_client, nullptr);
  ASSERT_EQ(ClientNumDevices(pjrt_client), 4);
  std::vector<void *> pjrt_devices(4, nullptr);
  ClientGetAddressableDevices(pjrt_client, pjrt_devices.data());

  MlirDialectRegistry registry = mlirDialectRegistryCreate();
  InitializeRegistry(registry);
  InitializePasses(registry);
  MlirContext context = mlirContextCreate();
  mlirContextAppendDialectRegistry(context, registry);
  RegisterDialects(context);

  static constexpr const char *kMlir = R"mlir(
module @non_divisible_gspmd {
  sdy.mesh @mesh = <["batch"=4]>
  func.func @main(
      %arg0: tensor<5x5x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}, {}, {}]>})
      -> (tensor<5x5x5xf64>, tensor<5x5xi32>, tensor<5x5xi32>, tensor<5xi32>) {
    %0:4 = enzymexla.lapack.getrf %arg0
        : (tensor<5x5x5xf64>) -> (tensor<5x5x5xf64>, tensor<5x5xi32>, tensor<5x5xi32>, tensor<5xi32>)
    return %0#0, %0#1, %0#2, %0#3
        : tensor<5x5x5xf64>, tensor<5x5xi32>, tensor<5x5xi32>, tensor<5xi32>
  }
}
)mlir";

  MlirModule module = mlirModuleCreateParse(context, makeStringRef(kMlir));
  ASSERT_NE(module.ptr, nullptr);
  ASSERT_NO_FATAL_FAILURE(
      runPipeline(context, module, kCpuLapackToJitPipeline));
  ASSERT_NO_FATAL_FAILURE(runPipeline(
      context, module,
      "builtin.module("
      "sdy-propagation-pipeline{update-non-divisible-input-output-shardings=false},"
      "sdy-close-shardings,xla-sdy-stablehlo-export-pipeline)"));

  const int64_t mesh_ids[4] = {0, 1, 2, 3};
  void *executable = ClientCompile(
      pjrt_client, module, /*device_id=*/-1, mesh_ids, /*num_mesh_ids=*/4,
      /*xla_gpu_cuda_data_dir=*/"", /*use_shardy_partitioner=*/false,
      /*num_replicas=*/1, /*num_partitions=*/4, /*use_spmd_partitioning=*/true,
      /*kernel_cache_enabled=*/false, /*kernel_cache_path=*/"",
      /*autotune_cache_enabled=*/false, /*autotune_cache_path=*/"",
      /*process_id=*/0, /*enable_enzyme_comms=*/false);
  ASSERT_NE(executable, nullptr) << ScopedErrorHandler::error();

  void *hlo_modules[4] = {nullptr};
  int32_t num_modules = 0;
  PjRtLoadedExecutableGetHloModules(executable, hlo_modules, &num_modules);
  ASSERT_EQ(num_modules, 1);
  const char *hlo_text = HloModuleToString(hlo_modules[0], /*print_options=*/0);
  std::string hlo = hlo_text ? std::string(hlo_text) : "";
  free(const_cast<char *>(hlo_text));
  FreeHloModule(hlo_modules[0]);

  // Note: GSPMD's scatter partitioner inside the `ipiv -> perm` while loop may
  // emit an `s64[8,1] all-gather` to mask padded indices for non-divisible
  // batches, but `enzymexla_compile_cpu` itself must run locally on padded
  // `f64[2,5,5]` shards without gathering `f64` matrices.
  EXPECT_THAT(hlo, Not(HasSubstr("f64[8,5,5]"))) << hlo;
  EXPECT_THAT(hlo, Not(HasSubstr("f64[5,5,5]"))) << hlo;
  EXPECT_THAT(hlo, HasSubstr("custom_call_target=\"enzymexla_compile_cpu\""))
      << hlo;
  EXPECT_THAT(hlo, HasSubstr("f64[2,5,5]")) << hlo;

  constexpr int64_t kBatch = 5;
  constexpr int64_t kN = 5;
  constexpr int64_t kPaddedLocalBatch = 2;
  std::vector<double> global_a(kBatch * kN * kN);
  for (int64_t b = 0; b < kBatch; ++b)
    fillInvertibleMatrix(b + 50, kN, &global_a[b * kN * kN]);

  // Every partition receives a padded 2x5x5 shard; out-of-range slices are 0.
  std::vector<std::vector<double>> shard_a(
      4, std::vector<double>(kPaddedLocalBatch * kN * kN, 0.0));
  for (int64_t b = 0; b < kBatch; ++b) {
    const int d = static_cast<int>(b / kPaddedLocalBatch);
    const int64_t lb = b % kPaddedLocalBatch;
    std::copy_n(&global_a[b * kN * kN], kN * kN, &shard_a[d][lb * kN * kN]);
  }

  const int64_t shard_shape[3] = {kPaddedLocalBatch, kN, kN};
  void *in_buffers[4] = {nullptr, nullptr, nullptr, nullptr};
  for (int d = 0; d < 4; ++d) {
    in_buffers[d] = ArrayFromHostBuffer(
        pjrt_client, shard_a[d].data(), XlaPrimitiveType::kF64,
        /*num_dimensions=*/3, shard_shape, pjrt_devices[d]);
    ASSERT_NE(in_buffers[d], nullptr);
  }

  g_dgetrf_calls.store(0, std::memory_order_relaxed);
  uint8_t donatable[1] = {0};
  void *results[16] = {nullptr};
  uint8_t has_futures = 0;
  void *future_handles[16] = {nullptr};
  XLAExecute(executable, /*num_arguments=*/4, in_buffers, donatable,
             /*num_results=*/4, results, &has_futures, future_handles);
  if (has_futures) {
    for (int i = 0; i < 16; ++i) {
      if (future_handles[i] != nullptr) {
        FutureAwait(future_handles[i]);
        FreeFuture(future_handles[i]);
      }
    }
  }
  ASSERT_TRUE(ScopedErrorHandler::error().empty())
      << ScopedErrorHandler::error();
  // 4 devices x 2 padded slices = 8 local calls (NOT 4 x 5 = 20).
  EXPECT_EQ(g_dgetrf_calls.load(std::memory_order_relaxed), 8);

  std::vector<std::vector<double>> factors_shards(
      4, std::vector<double>(kPaddedLocalBatch * kN * kN));
  std::vector<std::vector<int32_t>> perm_shards(
      4, std::vector<int32_t>(kPaddedLocalBatch * kN));
  std::vector<std::vector<int32_t>> info_shards(
      4, std::vector<int32_t>(kPaddedLocalBatch));
  for (int d = 0; d < 4; ++d) {
    BufferToHost(results[d * 4 + 0], factors_shards[d].data());
    BufferToHost(results[d * 4 + 2], perm_shards[d].data());
    BufferToHost(results[d * 4 + 3], info_shards[d].data());
  }
  ASSERT_TRUE(ScopedErrorHandler::error().empty())
      << ScopedErrorHandler::error();

  for (int64_t b = 0; b < kBatch; ++b) {
    const int d = static_cast<int>(b / kPaddedLocalBatch);
    const int64_t lb = b % kPaddedLocalBatch;
    verifyLuFactorization(b, kN, &global_a[b * kN * kN],
                          &factors_shards[d][lb * kN * kN],
                          &perm_shards[d][lb * kN], info_shards[d][lb]);
  }

  for (void *res : results)
    PjRtBufferFree(res);
  for (void *buf : in_buffers)
    PjRtBufferFree(buf);
  ExecutableFree(executable);
  mlirModuleDestroy(module);
  mlirContextDestroy(context);
  mlirDialectRegistryDestroy(registry);
  FreeClient(pjrt_client);
}

// Batched `enzymexla.jit_call` with a rank-1 invariant operand (`tensor<5xf64>`
// bias alongside batched `tensor<8x5xf64>` input/output): invariant operand
// stays replicated while batched operands shard without `all-gather`.
TEST(BatchPartitionerTest, BatchedJitCallWithRank1InvariantOperand) {
  ScopedErrorHandler error_guard;
  Ifrt4DeviceEnv env;
  ASSERT_NO_FATAL_FAILURE(env.setUp());

  static constexpr const char *kMlir = R"mlir(
module @batched_jit_rank1_invariant {
  sdy.mesh @mesh = <["batch"=4]>
  llvm.func @test_scale_add_bias(!llvm.ptr, !llvm.ptr, !llvm.ptr)
  llvm.func private @scale_add_bias_wrapper(
      %arg0: !llvm.ptr {llvm.readonly},
      %arg1: !llvm.ptr {llvm.readonly},
      %arg2: !llvm.ptr {llvm.writeonly}) {
    llvm.call @test_scale_add_bias(%arg0, %arg1, %arg2)
        : (!llvm.ptr, !llvm.ptr, !llvm.ptr) -> ()
    llvm.return
  }

  func.func private @inner(%x: tensor<5xf64>) -> tensor<5xf64> {
    %bias = stablehlo.constant dense<[10.0, 20.0, 30.0, 40.0, 50.0]> : tensor<5xf64>
    %out = stablehlo.constant dense<0.0> : tensor<5xf64>
    %res = enzymexla.jit_call @scale_add_bias_wrapper (%x, %bias, %out) <
      operand_layouts = [dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>],
      output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 2, operand_tuple_indices = []>],
      xla_side_effect_free
    > : (tensor<5xf64>, tensor<5xf64>, tensor<5xf64>) -> tensor<5xf64>
    return %res : tensor<5xf64>
  }

  func.func @main(
      %x: tensor<8x5xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}, {}]>})
      -> tensor<8x5xf64> {
    %r = enzyme.batch @inner(%x) <{batch_shape = array<i64: 8>}>
        : (tensor<8x5xf64>) -> tensor<8x5xf64>
    return %r : tensor<8x5xf64>
  }
}
)mlir";

  MlirModule module = mlirModuleCreateParse(env.context, makeStringRef(kMlir));
  ASSERT_NE(module.ptr, nullptr);
  ASSERT_NO_FATAL_FAILURE(runPipeline(
      env.context, module,
      "builtin.module("
      "enzyme-batch,"
      "inline,"
      "lower-affine,"
      "convert-scf-to-cf,"
      "convert-polygeist-to-llvm{backend=cpu preserve-xla-funcs=true},"
      "lower-jit,"
      "symbol-dce)"));

  const int64_t mesh_ids[4] = {0, 1, 2, 3};
  void *executable = ifrt_compile(
      env.client, module, /*device_id=*/-1, mesh_ids, /*num_mesh_ids=*/4,
      /*xla_gpu_cuda_data_dir=*/"", /*use_shardy_partitioner=*/true,
      /*num_replicas=*/1, /*num_partitions=*/4, /*use_spmd_partitioning=*/true,
      /*kernel_cache_enabled=*/false, /*kernel_cache_path=*/"",
      /*autotune_cache_enabled=*/false, /*autotune_cache_path=*/"",
      /*process_id=*/0, /*xla_enable_enzyme_comms_opt=*/false);
  ASSERT_NE(executable, nullptr) << ScopedErrorHandler::error();

  std::string hlo = getCompiledHloString(executable);
  EXPECT_THAT(hlo, Not(HasSubstr("all-gather"))) << hlo;
  EXPECT_THAT(hlo, HasSubstr("f64[2,5]")) << hlo;
  EXPECT_THAT(hlo, HasSubstr("f64[5]")) << hlo;
  EXPECT_THAT(hlo, Not(HasSubstr("f64[8,5]"))) << hlo;

  std::vector<std::vector<double>> shard_x(4, std::vector<double>(2 * 5));
  for (int d = 0; d < 4; ++d) {
    for (int lb = 0; lb < 2; ++lb) {
      const int b = d * 2 + lb;
      for (int j = 0; j < 5; ++j)
        shard_x[d][lb * 5 + j] = static_cast<double>(b * 10 + j + 1);
    }
  }

  void *in_sharding = env.makeIfrtSharding(
      "#sdy.mesh<[\"batch\"=4]>", "#sdy.sharding<@mesh, [{\"batch\"}, {}]>");
  void *input_array = env.makeShardedArray({8, 5}, {2, 5},
                                           XlaPrimitiveType::kF64, in_sharding,
                                           shard_x);

  g_scale_add_bias_calls.store(0, std::memory_order_relaxed);
  void *args[1] = {input_array};
  uint8_t donatable[1] = {0};
  void *results[1] = {nullptr};
  uint8_t has_future = 0;
  void *status_future = nullptr;
  ifrt_loaded_executable_execute(executable, /*num_arguments=*/1, args,
                                 donatable, /*num_results=*/1, results,
                                 &has_future, &status_future);
  if (has_future && status_future != nullptr) {
    ifrt_future_await(status_future);
    ifrt_free_future(status_future);
  }
  ASSERT_TRUE(ScopedErrorHandler::error().empty())
      << ScopedErrorHandler::error();
  EXPECT_EQ(g_scale_add_bias_calls.load(std::memory_order_relaxed), 8);

  void *res_sharding = ifrt_array_to_sharding(results[0]);
  ASSERT_NE(res_sharding, nullptr);
  EXPECT_FALSE(ifrt_sharding_is_fully_replicated(res_sharding));
  free_ifrt_sharding(res_sharding);

  auto out_shards = env.readShards<double>(results[0], 2 * 5);
  const double bias[5] = {10.0, 20.0, 30.0, 40.0, 50.0};
  for (int d = 0; d < 4; ++d) {
    for (int lb = 0; lb < 2; ++lb) {
      const int b = d * 2 + lb;
      for (int j = 0; j < 5; ++j) {
        const double expected = 2.0 * static_cast<double>(b * 10 + j + 1) + bias[j];
        EXPECT_DOUBLE_EQ(out_shards[d][lb * 5 + j], expected)
            << "b=" << b << " j=" << j;
      }
    }
  }

  ifrt_free_array(results[0]);
  ifrt_free_array(input_array);
  free_ifrt_sharding(in_sharding);
  ifrt_loaded_executable_dtor(executable);
  mlirModuleDestroy(module);
  env.tearDown();
}

// Unbatched `enzymexla.jit_call` on 4 devices must fall back cleanly to
// XLA's default replication action and return exact results.
TEST(BatchPartitionerTest, UnbatchedJitCallFallback) {
  ScopedErrorHandler error_guard;
  Ifrt4DeviceEnv env;
  ASSERT_NO_FATAL_FAILURE(env.setUp());

  static constexpr const char *kMlir = R"mlir(
module @unbatched_jit_fallback {
  sdy.mesh @mesh = <["batch"=4]>
  llvm.func @test_add_one_unbatched(!llvm.ptr, !llvm.ptr)
  llvm.func private @add_one_wrapper(
      %arg0: !llvm.ptr {llvm.readonly},
      %arg1: !llvm.ptr {llvm.writeonly}) {
    llvm.call @test_add_one_unbatched(%arg0, %arg1)
        : (!llvm.ptr, !llvm.ptr) -> ()
    llvm.return
  }

  func.func @main(
      %x: tensor<8xf64> {sdy.sharding = #sdy.sharding<@mesh, [{"batch"}]>})
      -> tensor<8xf64> {
    %out = stablehlo.constant dense<0.0> : tensor<8xf64>
    %res = enzymexla.jit_call @add_one_wrapper (%x, %out) <
      operand_layouts = [dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>],
      output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [], operand_index = 1, operand_tuple_indices = []>],
      xla_side_effect_free
    > : (tensor<8xf64>, tensor<8xf64>) -> tensor<8xf64>
    return %res : tensor<8xf64>
  }
}
)mlir";

  MlirModule module = mlirModuleCreateParse(env.context, makeStringRef(kMlir));
  ASSERT_NE(module.ptr, nullptr);
  ASSERT_NO_FATAL_FAILURE(runPipeline(
      env.context, module,
      "builtin.module("
      "convert-polygeist-to-llvm{backend=cpu preserve-xla-funcs=true},"
      "lower-jit,"
      "symbol-dce)"));

  const int64_t mesh_ids[4] = {0, 1, 2, 3};
  void *executable = ifrt_compile(
      env.client, module, /*device_id=*/-1, mesh_ids, /*num_mesh_ids=*/4,
      /*xla_gpu_cuda_data_dir=*/"", /*use_shardy_partitioner=*/true,
      /*num_replicas=*/1, /*num_partitions=*/4, /*use_spmd_partitioning=*/true,
      /*kernel_cache_enabled=*/false, /*kernel_cache_path=*/"",
      /*autotune_cache_enabled=*/false, /*autotune_cache_path=*/"",
      /*process_id=*/0, /*xla_enable_enzyme_comms_opt=*/false);
  ASSERT_NE(executable, nullptr) << ScopedErrorHandler::error();

  std::vector<std::vector<double>> shard_x = {
      {1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}, {7.0, 8.0}};
  void *in_sharding = env.makeIfrtSharding(
      "#sdy.mesh<[\"batch\"=4]>", "#sdy.sharding<@mesh, [{\"batch\"}]>");
  void *input_array = env.makeShardedArray(
      {8}, {2}, XlaPrimitiveType::kF64, in_sharding, shard_x);

  void *args[1] = {input_array};
  uint8_t donatable[1] = {0};
  void *results[1] = {nullptr};
  uint8_t has_future = 0;
  void *status_future = nullptr;
  ifrt_loaded_executable_execute(executable, /*num_arguments=*/1, args,
                                 donatable, /*num_results=*/1, results,
                                 &has_future, &status_future);
  if (has_future && status_future != nullptr) {
    ifrt_future_await(status_future);
    ifrt_free_future(status_future);
  }
  ASSERT_TRUE(ScopedErrorHandler::error().empty())
      << ScopedErrorHandler::error();

  auto out_shards = env.readShards<double>(results[0], 8);
  for (int d = 0; d < 4; ++d) {
    for (int i = 0; i < 8; ++i)
      EXPECT_DOUBLE_EQ(out_shards[d][i], static_cast<double>(i + 2));
  }

  ifrt_free_array(results[0]);
  ifrt_free_array(input_array);
  free_ifrt_sharding(in_sharding);
  ifrt_loaded_executable_dtor(executable);
  mlirModuleDestroy(module);
  env.tearDown();
}

}  // namespace
