"""Loads XLA."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
load("@jax_deps//:deps.bzl", "XLA_COMMIT", "XLA_INTEGRITY")
load("//:workspace.bzl", "XLA_PATCHES")
load("//third_party/grpc:workspace.bzl", "xla_grpc_repository")

# Temporary override one commit past JAX 7f1f22d57bb7's XLA pin
# (openxla/xla@bf6a09fe0640) to openxla/xla@fc2f7df6d48a (which rolls back
# cl/1048924785 / openxla/xla@edbadb33a2af) so cl/1048924785 is carried
# explicitly in patches/ while relanding is worked out. Revert this override
# once JAX_COMMIT rolls past openxla/xla@fc2f7df6d48a (keeping
# xla_cpu_no_fuse_real_trig_reusing.patch until the reland is picked up).
TEMPORARY_XLA_OVERRIDE_COMMIT = "fc2f7df6d48a8c620d0c12ae2a9d009489c5ade7"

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
        patches = ["//:patches/xla.patch", "//:patches/xla_win.patch", "//:patches/xla_trainium.patch", "//:patches/xla_mosaic.patch", "//:patches/xla_conv_backward_input_any_filter.patch", "//:patches/xla_conv_transposed_backward_filter.patch", "//:patches/xla_rocm_profiler.patch", "//:patches/xla_win_chkstk.patch", "//:patches/xla_gpu_fusion_scalar_constants.patch", "//:patches/xla_roc_mori_pair_ctad.patch", "//:patches/xla_bfs_traversal_find_hero.patch", "//:patches/xla_gpu_cost_model_operand_lookup.patch", "//:patches/xla_cpu_no_fuse_real_trig_reusing.patch"],
        patch_args = ["-p1"],
    )

    # XLA's workspace chain reaches google-cloud-cpp, which defines a gRPC of
    # its own under this name if nothing else has, too old to build against
    # this workspace's protobuf. Get in first, with the gRPC XLA itself uses.
    xla_grpc_repository(name = "com_github_grpc_grpc")
