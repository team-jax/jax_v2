# The cube on the table as vision_node sees it (docs/ARCHITECTURE.md §5.3).
# position: cube centre (m) in header.frame_id (base_link); robot_service converts it to the model README
#   document frame. header.stamp = image capture time.
# yaw_deg: rotation about the vertical axis, counter-clockwise seen from above, 0 when the faces are parallel to
#   the base axes (= document world axes, they differ by 90 deg), folded to [-45, 45).
# valid = false when no cube is seen (position / yaw_deg are then meaningless).
std_msgs/Header header
geometry_msgs/Point position
float64 yaw_deg
bool valid
float32 confidence
