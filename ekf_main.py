'''
    EKF SLAM:

    Logic:
        - Prediction update:
            - Uses motion model + control inputs to update the robot pose estimate.
            - Landmark positions remain unchanged during prediction.
            - Prediction increases overall state uncertainty.

        - Observation update:
            - Uses range-bearing measurements to landmarks.
            - Combines predicted estimate and measurement information.
            - Produces a corrected estimate with reduced uncertainty.
'''
import numpy as np
import pygame
import pygame.gfxdraw
from python_ugv_sim.utils import environment, vehicles

# ------------------------- EKF SLAM Parameters ---------------------------------

# Robot state dimension
n_state = 3                 # Robot pose = (x, y, theta)
robot_fov = 3               # Robot field of view for landmark observations (meters)

# Landmark positions (fixed, known indices)
landmarks = [
                (4, 4),
                (4, 8),
                (8, 8),
                (12, 8),
                (16, 8),
                (16, 4),
                (12, 4),
                (8, 4)
            ]

n_landmarks = len(landmarks)        # Number of landmarks

# Process (motion) noise covariance
R = np.diag([0.002,0.002,0.0005])       # sigma_x, sigma_y, sigma_theta

# Measurement (observation) noise covariance
Q = np.diag([0.003,0.005])              # sigma_range, sigma_bearing

# EKF full state:
# mu = [x, y, theta, L1x, L1y, L2x, L2y, ..., Lnx, Lny]^T
mu = np.zeros((n_state + 2 * n_landmarks, 1)) 
sigma = np.zeros((n_state + 2 * n_landmarks, n_state + 2 * n_landmarks))

# Initialize state with NaNs (unknown landmark locations)
mu[:] = np.nan 
np.fill_diagonal(sigma,100)         # High initial uncertainty

# Helper matrix Fx that inserts robot update into full state vector
Fx = np.block([
                [np.eye(3), np.zeros((n_state, 2 * n_landmarks))]
            ])


# ------------------------- MEASUREMENT SIMULATION ---------------------------------

def sim_measurement(x, landmarks):
    '''
        Simulate range-bearing measurements from robot to visible landmarks.

        Arguments:
            x : np.ndarray (3x1) : Robot pose [x, y, theta].
            landmarks : list of (float, float) : Known landmark positions.

        Returns:
            zs : list of tuples : Each element is (range, bearing, landmark_index)
                                  Only returns landmarks within robot_fov.
    '''
    rx, ry, rtheta = x[0], x[1], x[2]       # Robot pose
    zs = []                                 # List to observe measurements

    # For each landmark, compute range and bearing
    for (lidx, landmark) in enumerate(landmarks):
        lx, ly = landmark

        # Compute Euclidean distance between robot and landmark
        dist = np.linalg.norm(np.array([lx-rx, ly-ry])) 

        # Compute bearing angle between robot heading and landmark, relative to robot frame
        phi = np.arctan2(ly-ry, lx-rx) - rtheta 
        phi = np.arctan2(np.sin(phi), np.cos(phi))  # Normalize angle to [-pi, pi]

        # If landmark is within robot field of view, add to list of observations
        if dist < robot_fov: 
            zs.append((dist, phi, lidx))

    return zs


# ------------------------- EKF PREDICTION STEP ---------------------------------

def prediction_update(mu, sigma, u, dt):
    '''
        This function performs the prediction step of the EKF. Using the linearized motion
        model, it updates both the state estimate mu and the state uncertainty sigma based
        on the control inputs that are applied to the robot.

        Arguments:
            mu : np.ndarray : State estimate (robot pose and landmark positions).
            sigma : np.ndarray : State uncertainty (covariance matrix).
            u : np.ndarray : Control inputs [v, omega].
            dt : float : Time step.

        Returns:
            mu : np.ndarray : Updated state estimate.
            sigma : np.ndarray : Updated state uncertainty.
    '''
    rx, py, theta = mu[0], mu[1], mu[2]         # Robot pose
    v, w = u[0], u[1]                           # Control inputs: forward velocity and angular velocity

    # ------------------------------------------------------------------------------------
    # Motion model update for robot pose (x, y, theta)
    state_model_mat = np.zeros((n_state,1))
    
    # Robot movement update:
    # If angular velocity is significant, use circular motion model
    if w > 0.01:                        
        state_model_mat[0] = -(v/w) * np.sin(theta) + (v/w) * np.sin(theta + w * dt) 
        state_model_mat[1] = (v/w) * np.cos(theta) - (v/w) * np.cos(theta + w * dt) 
    
    # If angular velocity is small, use straight line approximation
    else:                  
        state_model_mat[0] = v * np.cos(theta) * dt
        state_model_mat[1] = v * np.sin(theta) * dt
    
    # Update in robot heading 
    state_model_mat[2] = w * dt 

    # Insert robot motion update into full state vector 
    mu = mu + Fx.T @ state_model_mat

    # ------------------------------------------------------------------------------------
    # Compute Jacobian of the motion model - uncertainty update
    state_jacobian = np.zeros((3,3))                # Initialize Jacobian matrix

    # If angular velocity is significant, use circular motion model Jacobian
    if w>0.01:
        state_jacobian[0,2] = (v/w)*np.cos(theta) - (v/w)*np.cos(theta+w*dt) 
        state_jacobian[1,2] = (v/w)*np.sin(theta) - (v/w)*np.sin(theta+w*dt) 
    
    # If angular velocity is small, use straight line approximation Jacobian
    else:
        state_jacobian[0,2] = -v*np.sin(theta)*dt
        state_jacobian[1,2] = v*np.cos(theta)*dt
    
    # Update state uncertainty
    G = np.eye(sigma.shape[0]) + Fx.T @ state_jacobian @ Fx         # Full state Jacobian
    
    # Covariance update
    sigma = G @ sigma @ G.T + Fx.T @ R @ Fx

    return mu,sigma


# ------------------------- EKF MEASUREMENT STEP ---------------------------------
def measurement_update(mu, sigma, zs):
    '''
        This function performs the measurement update step of the EKF SLAM algorithm.
        It updates both the state estimate mu and the state uncertainty sigma based
        on the range-bearing measurements to landmarks.

        Arguments:
            mu : np.ndarray : State estimate (robot pose and landmark positions).
            sigma : np.ndarray : State uncertainty (covariance matrix).
            zs : list of tuples : Each element is (range, bearing, landmark_index).

        Returns:
            mu : np.ndarray : Updated state estimate.
            sigma : np.ndarray : Updated state uncertainty.
    '''
    rx, ry, theta = mu[0, 0], mu[1, 0], mu[2, 0]        # Robot pose

    # Storage for residuals, Jacobians, and Kalman gains
    delta_zs = [np.zeros((2, 1)) for _ in range(n_landmarks)]       # Measurement residuals
    Ks = [np.zeros((mu.shape[0], 2)) for _ in range(n_landmarks)]   # Kalman gains
    Hs = [np.zeros((2, mu.shape[0])) for _ in range(n_landmarks)]   # Observation Jacobians

    # Process each measurement
    for (dist, phi, lidx) in zs:

        # Extract landmark estimate
        mu_landmark = mu[n_state + lidx * 2 : n_state + lidx * 2 + 2]

        # Landmark first observation -> initialize
        if np.isnan(mu_landmark[0]):
            mu_landmark[0] = rx + dist * np.cos(phi + theta)
            mu_landmark[1] = ry + dist * np.sin(phi + theta)
            mu[n_state + lidx * 2 : n_state + lidx * 2 + 2] = mu_landmark

        # Compute expected measurement
        delta = mu_landmark - np.array([[rx], [ry]])        # Delta vector from robot to landmark
        q = np.linalg.norm(delta) ** 2                      # Squared distance

        dist_est = np.sqrt(q)                                       # Estimated range
        phi_est = np.arctan2(delta[1, 0], delta[0, 0]) - theta      # Estimated bearing
        phi_est = np.arctan2(np.sin(phi_est), np.cos(phi_est))      # Normalize angle to [-pi, pi]

        z_est_arr = np.array([[dist_est], [phi_est]])               # Estimated measurement
        z_act_arr = np.array([[dist], [phi]])                       # Actual measurement

        delta_zs[lidx] = z_act_arr - z_est_arr                      # Measurement residual

        # Observation Jacobian construction
        Fxj = np.block([
                            [Fx],
                            [np.zeros((2, Fx.shape[1]))]
                        ])
        # Insert landmark location into Fxj
        Fxj[n_state:n_state + 2, n_state + 2 * lidx:n_state + 2 * lidx + 2] = np.eye(2)

        # Compute Jacobian H
        H = np.array([
                        [-delta[0, 0] / np.sqrt(q), -delta[1, 0] / np.sqrt(q), 0,
                        delta[0, 0] / np.sqrt(q), delta[1, 0] / np.sqrt(q)],

                        [delta[1, 0] / q, -delta[0, 0] / q, -1,
                        -delta[1, 0] / q, delta[0, 0] / q]
                    ])
        H = H @ Fxj                             # Full state Jacobian

        Hs[lidx] = H
        Ks[lidx] = sigma @ H.T @ np.linalg.inv(H @ sigma @ H.T + Q)

    # Combine all updates
    mu_offset = np.zeros(mu.shape)                  # Initialize state update
    sigma_factor = np.eye(sigma.shape[0])           # Initialize uncertainty update

    for lidx in range(n_landmarks):
        mu_offset += Ks[lidx] @ delta_zs[lidx]      # Accumulate state updates
        sigma_factor -= Ks[lidx] @ Hs[lidx]         # Accumulate uncertainty updates

    mu = mu + mu_offset                             # Update state estimate
    sigma = sigma_factor @ sigma                    # Update state uncertainty

    return mu, sigma


# ------------------------- VISUALIZATION ---------------------------------

def show_robot_estimate(mu, sigma, env):
    '''
        Visualize estimated position and uncertainty of the robot.
    '''
    rx, ry = mu[0], mu[1]                       # Robot estimated position
    p_pixel = env.position2pixel((rx, ry))      # Transform robot position to pygame surface pixel coordinates

    # Get eigenvalues and rotation angle of covariance of robot
    eigenvals, angle = sigma2transform(sigma[0:2, 0:2]) 
    sigma_pixel = (env.dist2pixellen(eigenvals[0]),
                   env.dist2pixellen(eigenvals[1]))

    show_uncertainty_ellipse(env, p_pixel, sigma_pixel, angle)

    
def show_landmark_estimate(mu, sigma, env):
    '''
        Visualize estimated positions and uncertainties of landmarks
    '''
    # For each landmark
    for lidx in range(n_landmarks):
        # Extract landmark position estimate
        lx, ly = mu[n_state + 2 * lidx], mu[n_state + 2 * lidx + 1]     
        
        # Extract landmark covariance
        lsigma = sigma[n_state + 2 * lidx:n_state + 2 * lidx + 2,
                       n_state + 2 * lidx:n_state + 2 * lidx + 2]

        # Only if landmark has been initialized
        if ~np.isnan(lx):  
            p_pixel = env.position2pixel((lx, ly))          # Transform landmark position to pygame surface pixel coordinates
            eigenvals, angle = sigma2transform(lsigma)      # Get eigenvalues and rotation angle of covariance of landmark

            # Only show uncertainty ellipse if uncertainty is not too large
            if np.max(eigenvals) < 15:                      
                sigma_pixel = (
                                    max(env.dist2pixellen(eigenvals[0]), 5),
                                    max(env.dist2pixellen(eigenvals[1]), 5),
                                )
                show_uncertainty_ellipse(env, p_pixel, sigma_pixel, angle)


def show_landmark_location(landmarks, env):
    '''
        Visualize ground truth locations of landmarks on the map.
    '''
    for landmark in landmarks:
        lx_pix, ly_pix = env.position2pixel(landmark)       # Convert landmark position units from meters to pixels
        r_pix = env.dist2pixellen(0.2)                      # Landmark visualization radius in pixels

        pygame.gfxdraw.filled_circle(env.get_pygame_surface(),
                                     lx_pix, ly_pix, r_pix,
                                     (0, 255, 255))


def show_measurements(x, zs, env):
    '''
        Visualize range-bearing measurements from robot to landmarks.

        - Bearing = direction of the landmark relative to where the robot is facing.
        - Range = distance from robot to landmark.
    '''
    rx, ry = x[0], x[1]                                 # Robot position
    rx_pix, ry_pix = env.position2pixel((rx, ry))       # Convert robot position to pygame surface pixel coordinates

    for (range, bearing, _) in zs:
        lx = rx + range * np.cos(bearing + x[2])           # Landmark x position
        ly = ry + range * np.sin(bearing + x[2])           # Landmark y position
        lx_pix, ly_pix = env.position2pixel((lx, ly))

        pygame.gfxdraw.line(env.get_pygame_surface(),
                            rx_pix, ry_pix,
                            lx_pix, ly_pix,
                            (155, 155, 155))


def sigma2transform(sigma):
    '''
        Convert covariance matrix to eigenvalues and rotation angle for ellipse visualization.

        Arguments:
            sigma : np.ndarray (2x2) : Covariance matrix.

        Returns:
            eigenvals : np.ndarray (2,) : Eigenvalues of the covariance matrix.
    '''
    # Compute eigenvalues and eigenvectors
    [eigenvals, eigenvecs] = np.linalg.eig(sigma) 
    
    # Compute angle of rotation from first eigenvector
    angle = 180. * np.arctan2(eigenvecs[1][0], eigenvecs[0][0]) / np.pi 

    return eigenvals, angle


def show_uncertainty_ellipse(env, center, width, angle):
    '''
        Visualize uncertainty ellipse on pygame surface with given width/height and rotation.
    '''
    # Create target rectangle for ellipse
    target_rect = pygame.Rect(center[0] - int(width[0] / 2),
                              center[1] - int(width[1] / 2),
                              width[0], width[1])

    # Draw ellipse on transparent surface
    shape_surf = pygame.Surface(target_rect.size, pygame.SRCALPHA)
    pygame.draw.ellipse(shape_surf, env.red, (0, 0, *target_rect.size), 2)

    # Rotate ellipse and blit to main pygame surface
    rotated = pygame.transform.rotate(shape_surf, angle)
    env.get_pygame_surface().blit(rotated, rotated.get_rect(center=target_rect.center))


# ------------------------- MAIN LOOP ---------------------------------

if __name__ == '__main__':

    # Initialize pygame
    pygame.init()
    
    # Initialize robot and discretization time step
    x_init = np.array([1, 1, np.pi/2])                  # Initial state: [x, y, theta] 
    robot = vehicles.DifferentialDrive(x_init)          # Create robot instance
    dt = 0.01                                           # Time step for simulation

    # Initialize and display environment
    env = environment.Environment(map_image_path="./python_ugv_sim/maps/map_blank.png")

    # Initialize EKF SLAM state and uncertainty
    mu[0:3] = np.expand_dims(x_init, axis=1)            # Initialize robot pose
    sigma[0:3, 0:3] = 0.1 * np.eye(3)                   # Low initial uncertainty in robot pose
    sigma[2,2] = 0 

    running = True
    u = np.array([0.,0.])                    # Initial control inputs: [v, omega]

    # Main simulation loop
    while running:

        # Handle all pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:          # Window close button pressed, exit simulation
                running = False

            # Update control inputs from keyboard
            if event.type in [pygame.KEYUP, pygame.KEYDOWN]:
                u = robot.update_u(u, event)

        # True robot motion
        robot.move_step(u,dt)

        # Get measurements - Simulate measurements between robot and landmarks
        zs = sim_measurement(robot.get_pose(),landmarks) 

        # EKF SLAM updates
        mu, sigma = prediction_update(mu,sigma,u,dt)    # Perform EKF prediction update
        mu, sigma = measurement_update(mu,sigma,zs)     # Perform EKF measurement update

        # Plotting
        env.show_map()                                  # Draw background map
        show_measurements(robot.get_pose(),zs,env)      # Show measurements
        env.show_robot(robot)                           # Show true robot position        
        show_landmark_location(landmarks,env)           # Show ground truth landmark locations
        
        # Show estimates of robot and landmarks (estimate and uncertainty)
        show_robot_estimate(mu,sigma,env)
        show_landmark_estimate(mu,sigma,env)

        pygame.display.update()                         # Update display