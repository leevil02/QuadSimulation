# Autonomous Mobile Robot Path Planning and Collision Avoidance Simulation

A simulated quadcopter flies from start to goal while avoiding stationary and moving obstacles. The project starts from an ideal 2D world and is made more realistic step by step, ending with a 3D quadrotor that relies on noisy GPS, IMU and LiDAR measurements. Due to the size of the project, this was a great opportunity to apply AI-assisted development.

https://github.com/user-attachments/assets/eae25b12-06f1-4025-b705-18b170187247

*Red balls are the true obstacles, and the rings show where the robot thinks they are.*

## How it works

**path planner → controller → collision avoidance → robot**

- **Path planning:** RRT* and A*, with a straight line to the goal as a baseline
- **Control:** PID, LQR and MPC
- **Collision avoidance:** a Control Barrier Function safety filter (CBF-QP), which changes the commanded acceleration only when needed
- **State estimation:** an Extended Kalman Filter combining GPS and IMU
- **Obstacle detection:** obstacles are found and tracked from LiDAR points
- **Drone models:** a double integrator, later replaced with a quadrotor that has to tilt to accelerate

## Results

**The safety filter alone gets stuck behind larger obstacles.** RRT* and A* find a way around, with paths of almost equal length. In 2D, A* plans in about 0.05 s and RRT* in 0.2–0.4 s.

![Straight line, RRT* and A* in a U-shaped trap](results/planner_comparison.png)

**Planning alone is not enough with moving obstacles.** Out of 30 flights in each scene (2D, ideal conditions):

| Scene | Collisions without CBF | Collisions with CBF |
|---|---|---|
| Crossing ball | 15 | 0 |
| Random balls | 12 | 0 |
| Mixed | 20 | 0 |

**It also works with noisy sensors.** The quadrotor reached the goal without collisions in all 230 test flights in 2D and 3D, using A*, LQR and the CBF. The EKF position error was about 0.1 m.

![What the drone knows about the obstacles from LiDAR](results/lidar_perception.png)

![3D flights through a window and between moving balls](results/flights_3d.png)

**Safety is not guaranteed.** When several balls close in from different sides, there may be no safe acceleration left. This caused 1 collision in 200 extra flights with exact information. Wind and delays are not simulated yet.

The full report is in [report.pdf](report.pdf).

## Running the code

```
pip install numpy scipy matplotlib pillow opencv-python
cd QuadSimulation
python main.py                   # safety filter off and on
python compare_planners.py       # straight line, RRT* and A*
python animate.py                # 2D animation
python animate_chase_video.py    # 3D chase camera video
```

The scene, planner, controller, drone model and sensors are chosen in `scenario.py`.


