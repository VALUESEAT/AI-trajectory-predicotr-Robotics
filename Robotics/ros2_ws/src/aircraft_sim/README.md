# aircraft_sim (Marwa)
Replay node: reads a flight CSV (`Robotics/flights/trajectories`, columns `t,x,y,z,vx,vy,vz`), publishes `/aircraft/true` and a noisy `/aircraft/measured` (parameter `noise_sigma_m`, default 10), and shows the aircraft in RViz (marker + trail) / Gazebo.
`pan_tilt_bringup/stub_replay.py` is a 60-line stand-in you can start from or replace.
