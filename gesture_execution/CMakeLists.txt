cmake_minimum_required(VERSION 3.8)
project(gesture_execution)

# Default to C++17
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(dec_common REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(dec_interfaces REQUIRED)
find_package(naoqi_bridge_msgs REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

# Library
add_library(${PROJECT_NAME}_lib
  src/gesture_execution_implementation.cpp
  src/gesture_pepper_kinematics.cpp
)
target_include_directories(${PROJECT_NAME}_lib PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(${PROJECT_NAME}_lib
  rclcpp
  rclcpp_action
  rclcpp_lifecycle
  std_msgs
  geometry_msgs
  nav_msgs
  sensor_msgs
  visualization_msgs
  dec_interfaces
  naoqi_bridge_msgs
  ament_index_cpp
  tf2
  tf2_ros
)
target_link_libraries(${PROJECT_NAME}_lib yaml-cpp)

# Executables — inherit all deps from ${PROJECT_NAME}_lib
add_executable(gesture_execution src/gesture_execution_application.cpp)
target_link_libraries(gesture_execution ${PROJECT_NAME}_lib dec_common::dec_common_runner)

add_executable(gesture_test_visualization src/gesture_test_visualization.cpp)
ament_target_dependencies(gesture_test_visualization rclcpp visualization_msgs geometry_msgs)

# Install
install(TARGETS
  gesture_execution
  gesture_test_visualization
  ${PROJECT_NAME}_lib
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY include/ DESTINATION include/)
install(DIRECTORY config/  DESTINATION share/${PROJECT_NAME}/config)
install(DIRECTORY data/    DESTINATION share/${PROJECT_NAME}/data)
install(DIRECTORY launch/  DESTINATION share/${PROJECT_NAME}/launch)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # headers are C++; left unset, cppcheck parses .h files as C
  set(ament_cmake_cppcheck_LANGUAGE "c++")
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # ROS 2 style; the .h headers are C++, which uncrustify must be told.
  set(ament_cmake_uncrustify_ADDITIONAL_ARGS LANGUAGE CPP)
  # cpplint runs manually below, without its copyright rule: license
  # headers are kept out of the source files on purpose (see LICENSE).
  list(APPEND AMENT_LINT_AUTO_EXCLUDE ament_cmake_cpplint)
  ament_lint_auto_find_test_dependencies()

  find_package(ament_cmake_cpplint REQUIRED)
  ament_cpplint(FILTERS "-legal/copyright")

  find_package(ament_cmake_gtest REQUIRED)
  # The kinematics helpers are pure math with no ROS dependencies, so the
  # test compiles the source directly instead of linking ${PROJECT_NAME}_lib.
  ament_add_gtest(test_pepper_kinematics
    test/test_pepper_kinematics.cpp
    src/gesture_pepper_kinematics.cpp
  )
  target_include_directories(test_pepper_kinematics PRIVATE include)

  # What gesture_duration means (header-only, no ROS).
  ament_add_gtest(test_gesture_timing test/test_gesture_timing.cpp)
  target_include_directories(test_gesture_timing PRIVATE include)

  # Nods and head shakes around the gaze, and which gestures hold overt_attention.
  ament_add_gtest(test_head_motion test/test_head_motion.cpp)
  target_include_directories(test_head_motion PRIVATE include)
endif()

ament_package()
