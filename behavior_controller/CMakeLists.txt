cmake_minimum_required(VERSION 3.8)
project(behavior_controller)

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
find_package(dec_interfaces REQUIRED)
find_package(behaviortree_cpp REQUIRED)
find_package(behaviortree_ros2 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(nav2_msgs REQUIRED)
find_package(naoqi_bridge_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(diagnostic_msgs REQUIRED)

# Library
add_library(${PROJECT_NAME}_lib
  src/behavior_controller_implementation.cpp
  src/behavior_controller_utilities.cpp
  src/behavior_controller_tree_monitor.cpp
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
  std_srvs
  geometry_msgs
  nav2_msgs
  naoqi_bridge_msgs
  dec_interfaces
  behaviortree_cpp
  behaviortree_ros2
  ament_index_cpp
  tf2_ros
  diagnostic_msgs
)
target_link_libraries(${PROJECT_NAME}_lib yaml-cpp)

# Executable — inherits all deps from ${PROJECT_NAME}_lib
add_executable(behavior_controller src/behavior_controller_application.cpp)
target_link_libraries(behavior_controller ${PROJECT_NAME}_lib dec_common::dec_common_runner)

# Install
install(TARGETS behavior_controller ${PROJECT_NAME}_lib
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY include/  DESTINATION include/)
install(DIRECTORY config/   DESTINATION share/${PROJECT_NAME}/config)
install(DIRECTORY data/     DESTINATION share/${PROJECT_NAME}/data)
# Live tree viewer: the node and the page it serves.
install(PROGRAMS scripts/bt_viewer.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY viewer/   DESTINATION share/${PROJECT_NAME}/viewer)

if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/launch)
  install(DIRECTORY launch/ DESTINATION share/${PROJECT_NAME}/launch)
endif()

# Export dependencies
ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME}_lib)
ament_export_dependencies(
  rclcpp
  rclcpp_action
  rclcpp_lifecycle
  std_msgs
  std_srvs
  geometry_msgs
  nav2_msgs
  naoqi_bridge_msgs
  dec_interfaces
  behaviortree_cpp
  behaviortree_ros2
  ament_index_cpp
  tf2_ros
)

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
  ament_add_gtest(test_tree_monitor test/test_tree_monitor.cpp)
  target_link_libraries(test_tree_monitor ${PROJECT_NAME}_lib)

  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_bt_viewer test/test_bt_viewer.py
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  # The tours' poses on the maps they are for (pepper_navigation/map).
  ament_add_pytest_test(test_knowledge_base_on_map test/test_knowledge_base_on_map.py
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})

  ament_add_gtest(test_behavior_controller_utilities
    test/test_behavior_controller_utilities.cpp
  )
  target_link_libraries(test_behavior_controller_utilities ${PROJECT_NAME}_lib)
  # Absolute path to the YAML fixtures, resolved at compile time so the test
  # binary can run from any working directory.
  target_compile_definitions(test_behavior_controller_utilities PRIVATE
    TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/fixtures"
  )

  # Behavior tree tests: in-process stub servers stand in for the rest of
  # the system (test/bt_test_harness.hpp). The isolated runner gives each
  # binary its own ROS_DOMAIN_ID, so a robot stack running on this machine
  # cannot answer them. Their main() initialises rclcpp.
  find_package(ament_cmake_ros REQUIRED)
  foreach(bt_test test_bt_nodes test_bt_scenarios)
    ament_add_ros_isolated_gtest(${bt_test} test/${bt_test}.cpp
      TIMEOUT 600
      SKIP_LINKING_MAIN_LIBRARIES
    )
    target_link_libraries(${bt_test} ${PROJECT_NAME}_lib)
    target_compile_definitions(${bt_test} PRIVATE
      TEST_FIXTURE_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/fixtures"
      TEST_PACKAGE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    )
  endforeach()
endif()

ament_package()