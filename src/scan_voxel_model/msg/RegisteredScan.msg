# Deskewed scan handed from Layer 1 (LIO odometry) to Layer 2 (voxel model)
#
# header.stamp      scan end time, the instant every point was deskewed to
# header.frame_id   Layer 1 world frame (camera_init)
std_msgs/Header header

# Lidar pose in the world frame at scan end, sensor_origin is the raycast origin
geometry_msgs/Point sensor_origin
geometry_msgs/Quaternion sensor_orientation

# Deskewed points in the world frame, fields x y z intensity (float32)
sensor_msgs/PointCloud2 cloud
