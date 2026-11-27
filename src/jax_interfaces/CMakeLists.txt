cmake_minimum_required(VERSION 3.8)
project(jax_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/MotorCommand.msg"
  "msg/CommandResult.msg"
  "msg/Ak45Feedback.msg"
  "msg/PressureRaw.msg"
  "msg/Pressure.msg"
  "srv/SetPreset.srv"
  "srv/Init.srv"
  "srv/SimReset.srv"
  "srv/SimFault.srv"
  DEPENDENCIES std_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
