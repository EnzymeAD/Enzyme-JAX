**IMPORTANT**: for any work on this repository, apply /llvm-comment-hygiene,
/llvm-langref and /llvm-style-review skills as you work. You may also use
/llvm-coding-standards *as a reference*, in particular for discovering
recommended data types, but *follow file-local coding style* instead of the
general LLVM style.

---

# Fast Local Development Builds (Bazel Only)

> **Scope**: The instructions in this section apply **only when building with Bazel**. If you are using another build tool or internal build system, disregard this section.

Concise, repo-specific instructions for fast local Bazel builds and targeted iteration in Enzyme-JAX.

## 1. Fast Local Bazel Builds (Default Agent Workflow)

Naive `bazel build` / `bazel test` commands are slow in this repo because:
- Default `-c opt` optimizes very large files like `src/enzyme_ad/jax/Passes/EnzymeHLOOpt.cpp` (~50k lines).
- Default GNU `ld` is slow on large MLIR/LLVM/XLA binaries.
- Without `--remote_download_toplevel`, Bazel downloads all intermediate `.o`/`.a` files from the remote cache.
- Global `-c dbg` rebuilds all of `@llvm-project`, `@xla`, `@enzyme`, and `@stablehlo` from scratch in debug mode.

Use this `BAZEL_FAST_FLAGS` helper in your shell:

```bash
BAZEL_FAST_FLAGS=(
  --config=public_cache
  --remote_download_toplevel
  --experimental_remote_cache_compression
  # Keep third-party deps in -c opt for remote cache hits while compiling Enzyme-JAX fast
  --per_file_copt=^src/enzyme_ad/.*@-O0,-gmlt
)

# Use tmpfs for sandboxes when /dev/shm has >= 4096 MB free
SHM_FREE_MB=$(df -Pm /dev/shm 2>/dev/null | awk 'NR==2 {print $4}')
if [[ -n "$SHM_FREE_MB" && "$SHM_FREE_MB" -ge 4096 ]]; then
  BAZEL_FAST_FLAGS+=(--sandbox_base=/dev/shm)
fi

# Auto-detect fast linker (mold > lld)
if command -v mold >/dev/null 2>&1; then
  BAZEL_FAST_FLAGS+=(--linkopt=-fuse-ld=mold --host_linkopt=-fuse-ld=mold)
elif command -v ld.lld >/dev/null 2>&1; then
  BAZEL_FAST_FLAGS+=(--linkopt=-fuse-ld=lld --host_linkopt=-fuse-ld=lld)
fi

# On Linux, match CI's public_cache toolchain
if [[ "$(uname -s)" == "Linux" ]] && command -v clang >/dev/null 2>&1; then
  BAZEL_FAST_FLAGS+=(--repo_env=CC="$(command -v clang)")
fi
```

> **Cache hygiene**: Do **not** flip `--copt`, `--cxxopt`, or `--repo_env` between invocations—doing so invalidates Bazel's analysis and action caches.

## 2. Narrow Target & Test Discipline

Iterate on `//:enzymexlamlir-opt` and targeted tests first:

```bash
# Build just the optimizer driver
bazel build "${BAZEL_FAST_FLAGS[@]}" //:enzymexlamlir-opt

# Run a single lit test
bazel test "${BAZEL_FAST_FLAGS[@]}" --test_output=errors //test/lit_tests/<subdir>:<test_name>

# Run C++ unit tests
bazel test "${BAZEL_FAST_FLAGS[@]}" --test_output=errors //test/unit:all
```

**Optional dependency pruning** when not touching Triton/Perfify/Z3 code:
```bash
BAZEL_FAST_FLAGS+=(--define=enable_triton=false --define=enable_z3=false)
```
Keep them enabled whenever editing Triton, Perfify, or Z3-related code.

**Avoid during iteration:**
- Do **not** use the `-c dbg` command from `DEVDOCS.md` (rebuilds all of LLVM/MLIR/XLA/Enzyme in debug mode). If you need full debug symbols locally, use `--per_file_copt=^src/enzyme_ad/.*@-O0,-g` (and `--fission=yes` if supported).
- Do **not** build `//:wheel` (links `enzyme_call.so` with full Clang, XLA CPU, and `AllPassesAndDialects`) until ready to verify Python/JAX end-to-end.
- Do **not** run `bazel run //builddeps:requirements.update` unless editing `builddeps/requirements.in` (rewriting lockfiles invalidates pip repo rules and analysis cache).
- Do **not** run `bazel test //test/...` until targeted tests pass.

## 3. Resource Guardrails & Build Profiling

Large translation units (`src/enzyme_ad/jax/Passes/EnzymeHLOOpt.cpp` ~50k lines, `AffineCFG.cpp` ~10k lines) and linking can spike RAM. On machines with `<= 32 GiB` RAM, cap memory/parallelism if needed:
- `--local_ram_resources=HOST_RAM*0.75`
- `--jobs=<N>`

To profile slow builds or cache misses:
```bash
bazel build "${BAZEL_FAST_FLAGS[@]}" --profile=build-profile.json.gz --generate_json_trace_profile //:enzymexlamlir-opt
bazel analyze-profile build-profile.json.gz
```

## 4. References

- `DEVDOCS.md`: architecture, dialects, passes, and testing overview.
