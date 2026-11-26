# Latest feedback of all AK45 motors (motor frame).
std_msgs/Header header
uint8[] id
float64[] position_deg
float64[] speed_erpm
float64[] current_a
int8[] temperature_c
uint8[] error
float64[] age_s          # seconds since the last feedback frame, inf if none yet
bool[] commandable       # can_node would send a new command to this motor now
