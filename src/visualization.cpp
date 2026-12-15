
#include <GLFW/glfw3.h>
#include <iostream>
#include <vector>

#include "visualization.h"
#include "nbody.h"

// Physics function declarations
void calculateForces(
    std::vector<Particle>& particles,
    int N,
    float G,
    float epsilon
);

void updateParticles(
    std::vector<Particle>& particles,
    int N,
    float dt
);

// Called whenever the window is resized
void framebuffer_size_callback(
    GLFWwindow* window,
    int width,
    int height
) {
    if (height == 0) return;

    // Use the entire available window
    glViewport(0, 0, width, height);

    // Calculate window aspect ratio
    float aspect = static_cast<float>(width) / height;

    // Update projection
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();

    glOrtho(
        -30.0f * aspect,
         30.0f * aspect,
        -30.0f,
         30.0f,
        -100.0f,
         100.0f
    );

    glMatrixMode(GL_MODELVIEW);
}

// Main visualization function
void runVisualization(std::vector<Particle>& particles) {

    // Initialize GLFW
    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW\n";
        return;
    }

    // Create window
    GLFWwindow* window = glfwCreateWindow(
        1000,
        700,
        "CPU N-Body Simulation",
        nullptr,
        nullptr
    );

    if (!window) {
        std::cerr << "Failed to create window\n";
        glfwTerminate();
        return;
    }

    glfwMakeContextCurrent(window);

    // Register resize callback
    glfwSetFramebufferSizeCallback(
        window,
        framebuffer_size_callback
    );

    // Set initial viewport and projection
    int width, height;
    glfwGetFramebufferSize(window, &width, &height);

    framebuffer_size_callback(window, width, height);

    // Enable depth testing
    glEnable(GL_DEPTH_TEST);

    // Particle size
    glPointSize(5.0f);

    // Main rendering loop
    while (!glfwWindowShouldClose(window)) {

        // 1. Calculate gravitational forces
        calculateForces(
            particles,
            particles.size(),
            1.0f,
            0.1f
        );

        // 2. Update particle positions
        updateParticles(
            particles,
            particles.size(),
            0.01f
        );

        // 3. Clear previous frame
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);

        glClear(
            GL_COLOR_BUFFER_BIT |
            GL_DEPTH_BUFFER_BIT
        );

        // 4. Draw particles
        glLoadIdentity();

        glBegin(GL_POINTS);

        for (const Particle& p : particles) {

            glColor3f(0.2f, 0.7f, 1.0f);

            glVertex3f(
                p.x,
                p.y,
                p.z
            );
        }

        glEnd();

        // 5. Display frame
        glfwSwapBuffers(window);
        glfwPollEvents();
    }

    // Cleanup
    glfwDestroyWindow(window);
    glfwTerminate();
}

