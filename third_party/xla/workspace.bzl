"""Loads XLA."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
load("@jax_deps//:deps.bzl", "XLA_COMMIT", "XLA_INTEGRITY")
load("//:workspace.bzl", "XLA_PATCHES")
load("//third_party/grpc:workspace.bzl", "xla_grpc_repository")

# Temporary override ahead of JAX's next XLA roll (JAX cff0012e904c pins
# openxla/xla@792f8599be6d) to include openxla/xla@0ef6b1ff821c
# ([XLA:SPMD] Push unary operations through concatenated updates) and preceding
# SPMD/GPU comms fixes. Revert once JAX_COMMIT rolls past
# openxla/xla@0ef6b1ff821c.
TEMPORARY_XLA_OVERRIDE_COMMIT = "0ef6b1ff821c67766f258af215e0851b16b5418e"

def repo(extra_patches = [], override_commit = TEMPORARY_XLA_OVERRIDE_COMMIT):
    commit = XLA_COMMIT
    integrity = XLA_INTEGRITY
    if len(override_commit):
        commit = override_commit
        integrity = ""
    http_archive(
        name = "xla",
        integrity = integrity,
        type = "tar.gz",
        strip_prefix = "xla-{commit}".format(commit = commit),
        urls = ["https://github.com/openxla/xla/archive/{commit}.tar.gz".format(commit = commit)],
        patch_cmds = XLA_PATCHES + extra_patches,
        patches = ["//:patches/xla.patch", "//:patches/xla_win.patch", "//:patches/xla_trainium.patch", "//:patches/xla_mosaic.patch", "//:patches/xla_conv_backward_input_any_filter.patch", "//:patches/xla_conv_transposed_backward_filter.patch", "//:patches/xla_rocm_profiler.patch", "//:patches/xla_win_chkstk.patch", "//:patches/xla_gpu_fusion_scalar_constants.patch", "//:patches/xla_roc_mori_pair_ctad.patch", "//:patches/xla_roc_mori_global_b128.patch", "//:patches/xla_cpu_no_fuse_real_trig_reusing.patch", "//:patches/xla_gpu_while_loop_sink_broadcast_constants.patch"],
        patch_args = ["-p1"],
    )

    # XLA's workspace chain reaches google-cloud-cpp, which defines a gRPC of
    # its own under this name if nothing else has, too old to build against
    # this workspace's protobuf. Get in first, with the gRPC XLA itself uses.
    xla_grpc_repository(name = "com_github_grpc_grpc")
