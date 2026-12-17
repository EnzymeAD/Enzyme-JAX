# -*clang- Python -*-

import inspect
import os
import platform
import re
import subprocess
import sys

import lit.formats
import lit.util

# Configuration file for the 'lit' test runner.

# name: The name of this test suite.
config.name = "Enzyme-JaX"

# testFormat: The test format to use to interpret tests.
#
# For now we require '&&' between commands, until they get globally killed and
# the test runner updated.
execute_external = platform.system() != "Windows"
_shtest_params = inspect.signature(lit.formats.ShTest.__init__).parameters
if "force_execute_external" in _shtest_params:
    config.test_format = lit.formats.ShTest(
        execute_external, force_execute_external=True
    )
elif "execute_external" in _shtest_params:
    config.test_format = lit.formats.ShTest(execute_external)
else:
    config.test_format = lit.formats.ShTest()

# suffixes: A list of file extensions to treat as test files.
config.suffixes = [".pyt", ".mlir"]

# test_source_root: The root path where tests are located.
config.test_source_root = os.path.dirname(__file__)

# test_exec_root: The root path where tests should be run.
config.test_exec_root = os.path.dirname(__file__)

# ToolSubst('%lli', FindTool('lli'), post='.', extra_args=lli_args),

# Tweak the PATH to include the tools dir and the scripts dir.
base_paths = [
    config.llvm_tools_dir,
    config.enzymexla_tools_dir,
    config.stablehlo_tools_dir,
    config.environment["PATH"],
]
path = os.path.pathsep.join(base_paths)  # + config.extra_paths)
config.environment["PATH"] = path
config.environment["ENZYME_TEST_NOWHEEL"] = "1"
# Match LLVM/MLIR (and google3): FileCheck variables are scoped to each
# CHECK-LABEL block unless they are global ($-prefixed).
config.environment["FILECHECK_OPTS"] = "-enable-var-scope"
if getattr(config, "enable_triton", True):
    config.available_features.add("triton")

if "PYTHONPATH" in os.environ:
    config.environment["PYTHONPATH"] = os.environ["PYTHONPATH"]
config.substitutions.append(("python", sys.executable))

# The Herbie that poseidon-rewrite runs in tests that need a real one.
if "POSEIDON_HERBIE" in os.environ:
    config.available_features.add("herbie")
    config.substitutions.append(("%herbie", os.environ["POSEIDON_HERBIE"]))
