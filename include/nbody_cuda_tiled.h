#ifndef NBODY_CUDA_TILED_H
#define NBODY_CUDA_TILED_H

#include <vector>
#include "nbody.h"
#include "nbody_cuda.h"

#define NBODY_TILE 256

CudaBenchmarkResult runCudaSimulationTiled(
    std::vector<Particle>& particles,
    float G,
    float epsilon,
    float dt,
    int steps,
    bool fastMath
);

#endif
