
#ifndef NBODY_CUDA_H
#define NBODY_CUDA_H

#include <vector>
#include "nbody.h"

struct CudaBenchmarkResult {
    double kernelMs;
    double totalMs;
};

CudaBenchmarkResult runCudaSimulation(
    std::vector<Particle>& particles,
    float G,
    float epsilon,
    float dt,
    int steps
);

#endif

