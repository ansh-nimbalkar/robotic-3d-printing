cmake_minimum_required(VERSION 3.8)
project(atomslicer_bridge)
set(CMAKE_CXX_STANDARD 17)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)


add_executable(atomslicer_path_node
  src/atomslicer_path_node.cpp
)

ament_target_dependencies(
  atomslicer_path_node
  rclcpp
  geometry_msgs
  visualization_msgs
  tf2
  tf2_geometry_msgs
)

install(
  TARGETS
    atomslicer_path_node
  DESTINATION
    lib/${PROJECT_NAME}
)

ament_package()
