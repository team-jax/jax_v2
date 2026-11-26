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

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_protocol test/test_protocol.cpp)
  target_link_libraries(test_protocol jax_can_core)
  ament_add_gtest(test_ak45_guard test/test_ak45_guard.cpp)
  target_link_libraries(test_ak45_guard jax_can_core)
  ament_add_gtest(test_socket_can test/test_socket_can.cpp)
  target_link_libraries(test_socket_can jax_can_core)
endif()

ament_package()
