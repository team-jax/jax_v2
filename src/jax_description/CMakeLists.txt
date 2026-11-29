cmake_minimum_required(VERSION 3.8)
project(jax_description)
find_package(ament_cmake REQUIRED)

# Upstream robot model copied into the repo (models/robot_v3/SOURCE.md); installed unchanged so
# MuJoCo can read it, plus a generated xacro fragment with package:// mesh paths for ROS.
set(ROBOT_V3 ${CMAKE_CURRENT_SOURCE_DIR}/../../models/robot_v3)
set(BODY_XACRO ${CMAKE_CURRENT_BINARY_DIR}/jax_v3_body.xacro)
add_custom_command(
  OUTPUT ${BODY_XACRO}
  COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_body_xacro.py ${ROBOT_V3}/urdf/JAXV3_Assembly.urdf ${BODY_XACRO}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_body_xacro.py ${ROBOT_V3}/urdf/JAXV3_Assembly.urdf)
add_custom_target(jax_v3_body_xacro ALL DEPENDS ${BODY_XACRO})

# Neck and head from robot_v4 (models/robot_v4/SOURCE.md), as a xacro fragment; the arm stays robot_v3.
set(ROBOT_V4 ${CMAKE_CURRENT_SOURCE_DIR}/../../models/robot_v4)
set(HEAD_XACRO ${CMAKE_CURRENT_BINARY_DIR}/jax_v4_head.xacro)
add_custom_command(
  OUTPUT ${HEAD_XACRO}
  COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_head_xacro.py ${ROBOT_V4}/urdf/JAXV4_Assembly.urdf ${HEAD_XACRO}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_head_xacro.py ${ROBOT_V4}/urdf/JAXV4_Assembly.urdf)
add_custom_target(jax_v4_head_xacro ALL DEPENDS ${HEAD_XACRO})

install(FILES urdf/jax.urdf.xacro ${BODY_XACRO} ${HEAD_XACRO} DESTINATION share/${PROJECT_NAME}/urdf)
install(DIRECTORY ${ROBOT_V3}/urdf ${ROBOT_V3}/meshes DESTINATION share/${PROJECT_NAME}/robot_v3)
install(DIRECTORY ${ROBOT_V4}/urdf ${ROBOT_V4}/meshes DESTINATION share/${PROJECT_NAME}/robot_v4)
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_description test/test_description.py TIMEOUT 60)
endif()

ament_package()
