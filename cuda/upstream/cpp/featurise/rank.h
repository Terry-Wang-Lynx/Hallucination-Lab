// Several GPUs on one fold: which rank this process is, and the run's id - no environment. af3's multigpu.cuh
// launch() forks a process a GPU and sets this in each (after the fork, before the standalone front end runs);
// cpp/featurise/standalone.h reads it (rank 0 alone featurises and fetches, into a directory named by the id).
// Set once at startup and never after. An inline function's static, so the port's nvcc-compiled objects and the
// g++-compiled standalone.o share the one value.
#pragma once
#include <string>

namespace lf::standalone {

struct MultiGpu {
  int rank = -1;          // -1: one GPU, no ranks
  std::string id;         // the run's id (rank 0's pid), the same in every rank
};
inline MultiGpu& multiGpu() { static MultiGpu m; return m; }

}  // namespace lf::standalone
