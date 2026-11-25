#include "src/enzyme_ad/jax/Passes/Distributed/SearchLogging.h"

#include "llvm/ADT/SmallString.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

#include <cmath>
#include <string>

namespace mlir::enzyme::distributed {

void dumpSearchModule(llvm::StringRef header, ModuleOp module, bool pipelineOk,
                      uint64_t uid, std::optional<uint64_t> parentUid,
                      std::optional<double> score, llvm::StringRef note) {
  llvm::errs() << "// " << header << " (" << (pipelineOk ? "ok" : "FAILED");
  if (score)
    llvm::errs() << ", score=" << *score;
  llvm::errs() << "):\n";
  llvm::errs() << "// uid=" << uid;
  if (parentUid)
    llvm::errs() << " parent_uid=" << *parentUid;
  llvm::errs() << "\n";
  if (!note.empty()) {
    std::string commented = note.str();
    for (size_t at = commented.find('\n'); at != std::string::npos;
         at = commented.find('\n', at + 4))
      commented.replace(at, 1, "\n// ");
    llvm::errs() << "// " << commented << "\n";
  }
  module.print(llvm::errs());
  llvm::errs() << "\n";
}

LogicalResult writeJsonAtomically(ModuleOp diagnosticModule,
                                  llvm::StringRef path,
                                  const llvm::json::Value &value) {
  std::string text;
  llvm::raw_string_ostream(text) << value;

  // Write to a sibling .tmp file, then rename over `path`.
  llvm::SmallString<128> tmpPath(path);
  tmpPath += ".tmp";
  std::error_code ec;
  {
    llvm::raw_fd_ostream os(tmpPath, ec, llvm::sys::fs::OF_None);
    if (ec)
      return diagnosticModule.emitError()
             << "distributed-search-strategies: failed to open '" << tmpPath
             << "' for writing: " << ec.message();
    os << text;
  }
  if (auto renameEc = llvm::sys::fs::rename(tmpPath, path))
    return diagnosticModule.emitError()
           << "distributed-search-strategies: failed to publish '" << path
           << "': " << renameEc.message();
  return success();
}

llvm::json::Value jsonDoubleOrNull(double value) {
  return std::isfinite(value) ? llvm::json::Value(value)
                              : llvm::json::Value(nullptr);
}

} // namespace mlir::enzyme::distributed
