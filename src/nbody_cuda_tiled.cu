#include <cuda_runtime.h>
#include <iostream>
#include <vector>
#include <chrono>

#include "nbody.h"
#include "nbody_cuda_tiled.h"

template <bool FAST>
__global__ void calculateForcesTiledCUDA(
    Particle* particles,
    int N,
    float G,
    float epsilon
) {
    __shared__ float4 tile[NBODY_TILE];

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    // no early return here, every thread has to reach __syncthreads()
    bool active = i < N;

    float px = active ? particles[i].x : 0.0f;
    float py = active ? particles[i].y : 0.0f;
    float pz = active ? particles[i].z : 0.0f;

    float ax = 0.0f;
    float ay = 0.0f;
    float az = 0.0f;

    float eps2 = epsilon * epsilon;

    for (int base = 0; base < N; base += NBODY_TILE) {
        int j = base + threadIdx.x;

        if (j < N) {
            tile[threadIdx.x] = make_float4(
                particles[j].x, particles[j].y, particles[j].z, particles[j].mass
            );
        } else {
            tile[threadIdx.x] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }

        __syncthreads();

        #pragma unroll 8
        for (int k = 0; k < NBODY_TILE; k++) {
            float4 q = tile[k];

            float dx = q.x - px;
            float dy = q.y - py;
            float dz = q.z - pz;

            float distSquared = dx * dx + dy * dy + dz * dz + eps2;

            float factor;
            if (FAST) {
                float inv = rsqrtf(distSquared);
                factor = G * q.w * inv * inv * inv;
            } else {
                factor = G * q.w / powf(distSquared, 1.5f);
            }

            ax += factor * dx;
            ay += factor * dy;
            az += factor * dz;
        }

        __syncthreads();
    }

    if (active) {
        particles[i].ax = ax;
        particles[i].ay = ay;
        particles[i].az = az;
    }
}

__global__ void updateParticlesTiledCUDA(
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

CudaBenchmarkResult runCudaSimulationTiled(
    std::vector<Particle>& particles,
    float G,
    float epsilon,
    float dt,
    int steps,
    bool fastMath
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

    int threadsPerBlock = NBODY_TILE;
    int blocksPerGrid =
        (N + threadsPerBlock - 1) / threadsPerBlock;

    cudaEvent_t startEvent, stopEvent;
    cudaEventCreate(&startEvent);
    cudaEventCreate(&stopEvent);

    cudaEventRecord(startEvent);

    for (int step = 0; step < steps; step++) {
        if (fastMath) {
            calculateForcesTiledCUDA<true><<<blocksPerGrid, threadsPerBlock>>>(
                d_particles, N, G, epsilon
            );
        } else {
            calculateForcesTiledCUDA<false><<<blocksPerGrid, threadsPerBlock>>>(
                d_particles, N, G, epsilon
            );
        }

        updateParticlesTiledCUDA<<<blocksPerGrid, threadsPerBlock>>>(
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
        err = cudaEventElapsedTime(&elapsed, startEvent, stopEvent);
        result.kernelMs = elapsed;
    }

    cudaEventDestroy(startEvent);
    cudaEventDestroy(stopEvent);

    if (err != cudaSuccess) {
        std::cerr << "Tiled kernel failed: "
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
