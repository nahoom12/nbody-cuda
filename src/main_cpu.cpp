// Sequential CPU benchmark, followed by a real-time OpenGL view of the simulation.
//
// Build (one file; the physics and visualization code are included below):
//   g++ -O2 -std=c++17 -Iinclude src/main_cpu.cpp -lglfw -lGL -o build/nbody_cpu
// Run:
//   ./build/nbody_cpu 1000            benchmark with N = 1000, then open the window
//   ./build/nbody_cpu 1000 --no-vis   benchmark only (no window)

#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <chrono>
#include <iomanip>
#include <cstring>

#include "nbody.h"
#include "nbody_cpu.cpp"        // calculateForces(), updateParticles()
#include "visualization.cpp"    // runVisualization()

int main(int argc, char** argv) {
    // N from the command line, default 500
    const int N = (argc > 1) ? std::atoi(argv[1]) : 500;
    const bool showWindow = !(argc > 2 && std::strcmp(argv[2], "--no-vis") == 0);
    const float G = 1.0f;
    const float totalMass = 100;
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

    // keep the starting state so the window shows the simulation from the beginning
    std::vector<Particle> initial = particles;

    std::cout << "Starting CPU benchmark...\n";

    auto start = std::chrono::steady_clock::now();

    for (int step = 0; step < steps; step++) {
        calculateForces(particles, N, G, epsilon);
        updateParticles(particles, N, dt);
    }

    auto end = std::chrono::steady_clock::now();

    double cpuTime =
        std::chrono::duration<double, std::milli>(
            end - start
        ).count();

    std::cout << "\n SEQUENTIAL CPU BENCHMARK \n";
    std::cout << "Particles: " << N << '\n';
    std::cout << "Steps: " << steps << '\n';

    std::cout << std::fixed << std::setprecision(4);

    std::cout << "CPU execution time: "
              << cpuTime << " ms\n";

    std::cout << "First particle position: "
              << particles[0].x << ", "
              << particles[0].y << ", "
              << particles[0].z << '\n';

    std::cout << "Done\n";

    if (showWindow) {
        std::cout << "Opening visualization (close the window to exit)...\n";
        runVisualization(initial);
    }

    return 0;
}
