# EKF-SLAM Simulation (Python + Pygame)

This project implements a **2D EKF-SLAM (Extended Kalman Filter Simultaneous Localization and Mapping)** system using:

- A differential-drive robot  
- Range–bearing landmark observations  
- EKF prediction + correction  
- Real-time 2D visualization using `pygame`

This simulation demonstrates the full SLAM pipeline:
- Robot motion using noisy controls  
- Landmark observation using range-bearing sensor  
- EKF state augmentation for jointly estimating robot pose and landmark positions  
- Real-time rendering of robot, ground truth landmarks, measurements, and uncertainty ellipses  

---

## Features

### EKF Prediction Step
- Applies differential drive motion model  
- Updates robot pose estimate  
- Expands covariance based on motion noise  

### EKF Measurement Step
- Computes expected measurement  
- Landmark initialization on first observation  
- Kalman gain update  
- Reduced uncertainty after observation  

### Visualization
- Robot true pose  
- Ground truth landmarks  
- Measurement rays  
- Estimated robot pose + covariance ellipse  
- Estimated landmark positions + covariance ellipses  

---

## EKF-SLAM Overview

### State Vector (mu)
```
[ x, y, theta, L1x, L1y, L2x, L2y, ... , Lnx, Lny ]ᵀ
```

### Covariance Matrix (sigma)
Represents uncertainty in each robot and landmark state.

### Prediction Update
Uses robot control input (v, ω) to update the belief.

### Measurement Update
Uses range-bearing measurements to refine the state.

---

## Running the Simulation

Install dependencies:

```bash
pip install pygame numpy
```

Run:

```bash
python3 ekf_main.py
```

Use keyboard inputs (arrow keys) to control the robot.

---

## Visualization Meaning

- **Blue robot** → true position  
- **Cyan circles** → ground truth landmarks  
- **Gray lines** → measurement beams  
- **Red ellipses** → uncertainty of estimate  
- **Robot ellipse** → uncertainty ellipse for robot  
- **Landmark ellipses** → uncertainty for each landmark estimate  

---

## Keyboard Controls

| Key | Action |
|-----|--------|
| ↑   | Move forward |
| ↓   | Move backward |
| ←   | Turn left |
| →   | Turn right |
| SPACE | Stop |

---

## License
This project is released for educational and research purposes.

---

## Acknowledgements
- Uses the `python_ugv_sim` package for robot kinematics and rendering.

- This project was inspired by: **EKF SLAM DEMO by Jacob Higgins**    
    - [Github](https://github.com/jacobhiggins/ekf_slam_demo)     
    - [YouTube Explanation](https://www.youtube.com/watch?v=17gfRYiW-D8)