"""Loads XLA."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
load("@jax_deps//:deps.bzl", "XLA_COMMIT", "XLA_INTEGRITY")
load("//:workspace.bzl", "XLA_PATCHES")
load("//third_party/grpc:workspace.bzl", "xla_grpc_repository")

# Temporary override ahead of JAX's next daily XLA roll so Shardy includes
# openxla/shardy@512237924d35 (update-non-divisible-input-output-shardings on
# sdy-propagation-pipeline) and recent SPMD fixes. Revert once JAX_COMMIT rolls
# past openxla/xla@c2d779a05942.
TEMPORARY_XLA_OVERRIDE_COMMIT = "c2d779a05942112260e7e761eb2c1539a6911a5d"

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
        patches = ["//:patches/xla.patch", "//:patches/xla_win.patch", "//:patches/xla_trainium.patch", "//:patches/xla_mosaic.patch", "//:patches/xla_conv_backward_input_any_filter.patch", "//:patches/xla_conv_transposed_backward_filter.patch", "//:patches/xla_rocm_profiler.patch", "//:patches/xla_win_chkstk.patch", "//:patches/xla_buffer_cpu_impl.patch", "//:patches/xla_gpu_fusion_scalar_constants.patch", "//:patches/xla_roc_mori_pair_ctad.patch"],
        patch_args = ["-p1"],
    )

    # XLA's workspace chain reaches google-cloud-cpp, which defines a gRPC of
    # its own under this name if nothing else has, too old to build against
    # this workspace's protobuf. Get in first, with the gRPC XLA itself uses.
    xla_grpc_repository(name = "com_github_grpc_grpc")
