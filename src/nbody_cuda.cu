
#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>

#include "nbody.h"
#include "nbody_cuda.h"

__global__ void calculateForcesCUDA(
    Particle* particles,
    int N,
    float G,
    float epsilon
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    float ax = 0.0f;
    float ay = 0.0f;
    float az = 0.0f;

    for (int j = 0; j < N; j++) {
        if (i == j) continue;

        float dx = particles[j].x - particles[i].x;
        float dy = particles[j].y - particles[i].y;
        float dz = particles[j].z - particles[i].z;

        float distSquared = dx * dx + dy * dy + dz * dz;

        float denominator =
            powf(distSquared + epsilon * epsilon, 1.5f);

        float factor = G * particles[j].mass / denominator;

        ax += factor * dx;
        ay += factor * dy;
        az += factor * dz;
    }

    particles[i].ax = ax;
    particles[i].ay = ay;
    particles[i].az = az;
}

__global__ void updateParticlesCUDA(
    Particle* particles,
    int N,
    float dt
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N) return;

    particles[i].vx += particles[i].ax * dt;
    particles[i].vy += particles[i].ay * dt;
    particles[i].vz += particles[i].az * dt;

    particles[i].x += particles[i].vx * dt;
    particles[i].y += particles[i].vy * dt;
    particles[i].z += particles[i].vz * dt;
}

CudaBenchmarkResult runCudaSimulation(
    std::vector<Particle>& particles,
    float G,
    float epsilon,
    float dt,
    int steps
) {
    CudaBenchmarkResult result{0.0, 0.0};

    int N = static_cast<int>(particles.size());

    if (N == 0 || steps <= 0) {
        return result;
    }

    auto totalStart = std::chrono::steady_clock::now();

    Particle* d_particles = nullptr;
    size_t bytes = N * sizeof(Particle);

    cudaError_t err = cudaMalloc(
        reinterpret_cast<void**>(&d_particles), bytes
    );

    if (err != cudaSuccess) {
        std::cerr << "GPU allocation failed: "
                  << cudaGetErrorString(err) << '\n';
        return result;
    }

    err = cudaMemcpy(
        d_particles,
        particles.data(),
        bytes,
        cudaMemcpyHostToDevice
    );

    if (err != cudaSuccess) {
        std::cerr << "Host-to-device copy failed: "
                  << cudaGetErrorString(err) << '\n';
        cudaFree(d_particles);
        return result;
    }

    int threadsPerBlock = 256;
    int blocksPerGrid =
        (N + threadsPerBlock - 1) / threadsPerBlock;

    cudaEvent_t startEvent, stopEvent;

    err = cudaEventCreate(&startEvent);
    if (err != cudaSuccess) {
        std::cerr << "CUDA event creation failed\n";
        cudaFree(d_particles);
        return result;
    }

    err = cudaEventCreate(&stopEvent);
    if (err != cudaSuccess) {
        std::cerr << "CUDA event creation failed\n";
        cudaEventDestroy(startEvent);
        cudaFree(d_particles);
        return result;
    }

    // Measure kernel execution only.
    cudaEventRecord(startEvent);

    for (int step = 0; step < steps; step++) {
        calculateForcesCUDA<<<blocksPerGrid, threadsPerBlock>>>(
            d_particles, N, G, epsilon
        );

        updateParticlesCUDA<<<blocksPerGrid, threadsPerBlock>>>(
            d_particles, N, dt
        );
    }

    err = cudaGetLastError();

    if (err == cudaSuccess) {
        err = cudaEventRecord(stopEvent);
    }

    if (err == cudaSuccess) {
        err = cudaEventSynchronize(stopEvent);
    }

    if (err == cudaSuccess) {
        float elapsed = 0.0f;
        err = cudaEventElapsedTime(
            &elapsed, startEvent, stopEvent
        );
        result.kernelMs = elapsed;
    }

    cudaEventDestroy(startEvent);
    cudaEventDestroy(stopEvent);

    if (err != cudaSuccess) {
        std::cerr << "CUDA kernel execution failed: "
                  << cudaGetErrorString(err) << '\n';
        cudaFree(d_particles);
        return result;
    }

    err = cudaMemcpy(
        particles.data(),
        d_particles,
        bytes,
        cudaMemcpyDeviceToHost
    );

    cudaFree(d_particles);

    if (err != cudaSuccess) {
        std::cerr << "Device-to-host copy failed: "
                  << cudaGetErrorString(err) << '\n';
        return result;
    }

    auto totalEnd = std::chrono::steady_clock::now();

    result.totalMs =
        std::chrono::duration<double, std::milli>(
            totalEnd - totalStart
        ).count();

    return result;
}
