
#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <iomanip>

#include "nbody.h"
#include "nbody_cuda.h"

int main(int argc, char** argv) {
    // N from the command line, default 1000
    const int N = (argc > 1) ? std::atoi(argv[1]) : 1000;
    const float G = 1.0f;
    const float totalMass = 1.0f;
    const float epsilon = 0.1f;
    const float dt = 0.001f;
    const int steps = 100;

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

    std::cout << "Warming up GPU...\n";

    // warm-up run, result is thrown away
    std::vector<Particle> warmupParticles = particles;
    runCudaSimulation(warmupParticles, G, epsilon, dt, 5);

    std::cout << "Starting CUDA benchmark...\n";

    CudaBenchmarkResult result =
        runCudaSimulation(particles, G, epsilon, dt, steps);

    std::cout << "\n===== NAIVE CUDA BENCHMARK =====\n";
    std::cout << "Particles: " << N << '\n';
    std::cout << "Steps: " << steps << '\n';

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "CUDA kernel time: "
              << result.kernelMs << " ms\n";

    std::cout << "CUDA total time: "
              << result.totalMs << " ms\n";

    std::cout << "First particle position: "
              << particles[0].x << ", "
              << particles[0].y << ", "
              << particles[0].z << '\n';

    std::cout << "================================\n";

    return 0;
}
