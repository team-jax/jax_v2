cmake_minimum_required(VERSION 3.8)
project(jax_can)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic -Werror)

find_package(ament_cmake REQUIRED)

# Pure C++ core (no ROS): protocol, guard, socket.
add_library(jax_can_core STATIC
  src/protocol.cpp
  src/ak45_guard.cpp
  src/socket_can.cpp
)
target_include_directories(jax_can_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
set_target_properties(jax_can_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

find_package(rclcpp REQUIRED)
find_package(jax_interfaces REQUIRED)
find_package(std_srvs REQUIRED)
find_package(diagnostic_msgs REQUIRED)

add_executable(can_node src/can_node.cpp)
target_link_libraries(can_node jax_can_core
  rclcpp::rclcpp
  ${jax_interfaces_TARGETS}
  ${std_srvs_TARGETS}
  ${diagnostic_msgs_TARGETS})
install(TARGETS can_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_protocol test/test_protocol.cpp)
  target_link_libraries(test_protocol jax_can_core)
  ament_add_gtest(test_ak45_guard test/test_ak45_guard.cpp)
  target_link_libraries(test_ak45_guard jax_can_core)
  ament_add_gtest(test_socket_can test/test_socket_can.cpp)
  target_link_libraries(test_socket_can jax_can_core)
  ament_add_gtest(test_handoff_queue test/test_handoff_queue.cpp)
  target_link_libraries(test_handoff_queue jax_can_core)
  ament_add_gtest(test_periodic_thread test/test_periodic_thread.cpp)
  target_link_libraries(test_periodic_thread jax_can_core)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_can_node_vcan test/test_can_node_vcan.py TIMEOUT 180)
  ament_add_pytest_test(test_can_node_dds_stall test/test_can_node_dds_stall.py TIMEOUT 180)
endif()

ament_package()
