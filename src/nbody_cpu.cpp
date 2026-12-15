#include <cmath>
#include <vector>
#include "nbody.h"

void calculateForces(
    std::vector<Particle>& particles,
    int N,
    float G,
    float epsilon
) {

    for (int i = 0; i < N; i++) {

        float ax = 0.0f;
        float ay = 0.0f;
        float az = 0.0f;

        for (int j = 0; j < N; j++) {

            if (i == j)
                continue;

            // Calculate distance between particles
            float dx = particles[j].x - particles[i].x;
            float dy = particles[j].y - particles[i].y;
            float dz = particles[j].z - particles[i].z;

            float distSquared =
                dx * dx + dy * dy + dz * dz;

            // Gravitational softening
            float denominator = pow(
                distSquared + epsilon * epsilon,
                1.5f
            );

            // Calculate acceleration
            float factor =
                G * particles[j].mass / denominator;

            ax += factor * dx;
            ay += factor * dy;
            az += factor * dz;
        }

        // Store acceleration
        particles[i].ax = ax;
        particles[i].ay = ay;
        particles[i].az = az;
    }
}
void updateParticles(
    std::vector<Particle>& particles,
    int N,
    float dt
) {
    for (int i = 0; i < N; i++) {

        // Update velocity
        particles[i].vx += particles[i].ax * dt;
        particles[i].vy += particles[i].ay * dt;
        particles[i].vz += particles[i].az * dt;

        // Update position
        particles[i].x += particles[i].vx * dt;
        particles[i].y += particles[i].vy * dt;
        particles[i].z += particles[i].vz * dt;
    }
}