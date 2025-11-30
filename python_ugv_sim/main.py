from utils import vehicles, environment
import numpy as np
import pygame

if __name__=='__main__':

    # Initialize pygame framework
    pygame.init()

    # Initialize robot parameters and simulation time step
    x_init = np.array([1, 1, np.pi/2])              # Initial state: [x, y, theta]
    robot = vehicles.DifferentialDrive(x_init)      # Create robot instance
    dt = 0.01                                       # Time step for simulation

    # Initialize and display environment
    env = environment.Environment(map_image_path="./maps/map_blank.png")

    running = True
    u = np.array([0., 0.])                          # Initial control inputs: [v, omega]

    # Main simulation loop
    while running:
        # Handle all pygame events
        for event in pygame.event.get():

            # Window close button pressed, exit simulation
            if event.type == pygame.QUIT:
                running = False

            # Update control input only when a key is pressed or released
            if event.type == pygame.KEYDOWN or event.type == pygame.KEYUP:
                u = robot.update_u(u, event)

        robot.move_step(u,dt)       # Integrate EOMs forward, i.e., move robot

        env.show_map()              # Draw background map
        env.show_robot(robot)       # Draw robot at updated position
        pygame.display.update()     # Update display