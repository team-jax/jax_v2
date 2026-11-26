# Published by can_node once per MotorCommand.
std_msgs/Header header   # header of the MotorCommand
string target            # "ak45" | "servo"
bool accepted            # whole message passed format/range checks
uint8[] sent_id          # ids actually written to the bus
string reason            # rejection reason, or blocked ids and why ("" = all sent)
