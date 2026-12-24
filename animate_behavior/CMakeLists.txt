cmake_minimum_required(VERSION 3.8)
project(animate_behavior)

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
find_package(std_srvs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(dec_interfaces REQUIRED)
find_package(naoqi_bridge_msgs REQUIRED)

# Executable
add_executable(animate_behavior
  src/animate_behavior_application.cpp
  src/animate_behavior_implementation.cpp
  src/animate_behavior_motion.cpp
)
target_include_directories(animate_behavior PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(animate_behavior
  rclcpp
  rclcpp_action
  rclcpp_lifecycle
  std_msgs
  std_srvs
  geometry_msgs
  nav_msgs
  sensor_msgs
  dec_interfaces
  naoqi_bridge_msgs
)
target_link_libraries(animate_behavior dec_common::dec_common_runner)

# Install
install(TARGETS animate_behavior
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY include/ DESTINATION include/)
install(DIRECTORY config/  DESTINATION share/${PROJECT_NAME}/config)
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
  # The motion helpers are pure math with no ROS dependencies, so the test
  # compiles the source directly rather than linking the node executable.
  ament_add_gtest(test_animate_behavior_motion
    test/test_animate_behavior_motion.cpp
    src/animate_behavior_motion.cpp
  )
  target_include_directories(test_animate_behavior_motion PRIVATE include)

  ament_add_gtest(test_animate_behavior_turn test/test_animate_behavior_turn.cpp)
  target_include_directories(test_animate_behavior_turn PRIVATE include)
endif()

ament_package()
