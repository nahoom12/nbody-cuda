#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <iomanip>
#include <algorithm>

#include "nbody.h"
#include "nbody_cuda.h"
#include "nbody_cuda_tiled.h"

void calculateForces(std::vector<Particle>& particles, int N, float G, float epsilon);
void updateParticles(std::vector<Particle>& particles, int N, float dt);

std::vector<Particle> makeParticles(int N, float G, float totalMass) {
    std::srand(42);

    std::vector<Particle> particles(N);

    float radius = 10.0f;
    float omega = std::sqrt(
        G * totalMass / (radius * radius * radius)
    );

    for (int i = 0; i < N; i++) {
        float r = 1.0f + (std::rand() % 9000) / 1000.0f;
        float theta = (std::rand() % 6283) / 1000.0f;

        particles[i].x = r * std::cos(theta);
        particles[i].y = r * std::sin(theta);
        particles[i].z =
            ((std::rand() % 100) - 50) * 0.002f;

        particles[i].vx = -omega * particles[i].y;
        particles[i].vy = omega * particles[i].x;
        particles[i].vz = 0.0f;

        particles[i].mass = totalMass / N;
    }

    return particles;
}

double maxDiff(const std::vector<Particle>& a, const std::vector<Particle>& b) {
    double m = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        m = std::max(m, (double)std::fabs(a[i].x - b[i].x));
        m = std::max(m, (double)std::fabs(a[i].y - b[i].y));
        m = std::max(m, (double)std::fabs(a[i].z - b[i].z));
    }
    return m;
}

int main(int argc, char** argv) {
    const int N = (argc > 1) ? std::atoi(argv[1]) : 1000;
    const int steps = (argc > 2) ? std::atoi(argv[2]) : 100;
    const int cpuMax = (argc > 3) ? std::atoi(argv[3]) : 5000;

    const float G = 1.0f;
    const float totalMass = 1.0f;
    const float epsilon = 0.1f;
    const float dt = 0.001f;

    std::vector<Particle> initial = makeParticles(N, G, totalMass);

    std::cout << "Warming up GPU...\n";
    {
        std::vector<Particle> a = initial, b = initial, c = initial;
        runCudaSimulation(a, G, epsilon, dt, 5);
        runCudaSimulationTiled(b, G, epsilon, dt, 5, false);
        runCudaSimulationTiled(c, G, epsilon, dt, 5, true);
    }

    std::vector<Particle> naive = initial;
    CudaBenchmarkResult rNaive = runCudaSimulation(naive, G, epsilon, dt, steps);

    std::vector<Particle> tiled = initial;
    CudaBenchmarkResult rTiled = runCudaSimulationTiled(tiled, G, epsilon, dt, steps, false);

    std::vector<Particle> fast = initial;
    CudaBenchmarkResult rFast = runCudaSimulationTiled(fast, G, epsilon, dt, steps, true);

    // the CPU version is too slow for large N
    double cpuMs = -1.0;
    double cpuDiff = -1.0;
    if (N <= cpuMax) {
        std::vector<Particle> cpu = initial;
        auto start = std::chrono::steady_clock::now();
        for (int step = 0; step < steps; step++) {
            calculateForces(cpu, N, G, epsilon);
            updateParticles(cpu, N, dt);
        }
        auto end = std::chrono::steady_clock::now();
        cpuMs = std::chrono::duration<double, std::milli>(end - start).count();
        cpuDiff = maxDiff(naive, cpu);
    }

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "\n===== TILED CUDA BENCHMARK =====\n";
    std::cout << "Particles: " << N << '\n';
    std::cout << "Steps: " << steps << '\n';

    if (cpuMs >= 0) std::cout << "CPU time: " << cpuMs << " ms\n";
    else            std::cout << "CPU time: skipped\n";

    std::cout << "Naive kernel time: " << rNaive.kernelMs << " ms\n";
    std::cout << "Tiled kernel time: " << rTiled.kernelMs << " ms\n";
    std::cout << "Tiled + rsqrtf kernel time: " << rFast.kernelMs << " ms\n";

    std::cout << std::scientific << std::setprecision(3);
    std::cout << "Diff tiled vs naive: " << maxDiff(tiled, naive) << '\n';
    std::cout << "Diff rsqrtf vs naive: " << maxDiff(fast, naive) << '\n';
    if (cpuDiff >= 0) std::cout << "Diff naive vs CPU: " << cpuDiff << '\n';
    std::cout << "================================\n";

    // one line the notebook can parse
    std::cout << std::fixed << std::setprecision(6)
              << "RESULT N=" << N
              << " cpu_ms=" << cpuMs
              << " naive_ms=" << rNaive.kernelMs
              << " naive_total_ms=" << rNaive.totalMs
              << " tiled_ms=" << rTiled.kernelMs
              << " tiled_total_ms=" << rTiled.totalMs
              << " fast_ms=" << rFast.kernelMs
              << " fast_total_ms=" << rFast.totalMs
              << std::scientific << std::setprecision(3)
              << " diff_tiled=" << maxDiff(tiled, naive)
              << " diff_fast=" << maxDiff(fast, naive)
              << '\n';

    return 0;
}
