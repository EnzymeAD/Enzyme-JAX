"""Loads Poseidon."""

load("@bazel_tools//tools/build_defs/repo:http.bzl", "http_archive")
load("//:workspace.bzl", "OVERRIDE_POSEIDON_PATH", "POSEIDON_COMMIT", "POSEIDON_SHA256")

def repo():
    if len(OVERRIDE_POSEIDON_PATH) != 0:
        native.local_repository(
            name = "poseidon",
            path = OVERRIDE_POSEIDON_PATH,
        )
    else:
        http_archive(
            name = "poseidon",
            sha256 = POSEIDON_SHA256,
            strip_prefix = "Enzyme-" + POSEIDON_COMMIT + "/enzyme",
            urls = ["https://github.com/EnzymeAD/Enzyme/archive/{commit}.tar.gz".format(commit = POSEIDON_COMMIT)],
        )
