cmake_minimum_required(VERSION 3.8)
project(face_detection)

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
find_package(rclcpp_lifecycle REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(dec_interfaces REQUIRED)
find_package(dec_common REQUIRED)
find_package(message_filters REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED)
dec_find_onnxruntime()  # dec_common: onnxruntime_vendor, or ONNXRUNTIME_ROOT for the GPU

# Library
add_library(${PROJECT_NAME}_lib
  src/face_detection_implementation.cpp
)
target_include_directories(${PROJECT_NAME}_lib PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
)
ament_target_dependencies(${PROJECT_NAME}_lib
  rclcpp
  rclcpp_lifecycle
  std_msgs
  geometry_msgs
  sensor_msgs
  dec_interfaces
  dec_common
  message_filters
  cv_bridge
  ament_index_cpp
  onnxruntime_vendor
)
target_link_libraries(${PROJECT_NAME}_lib yaml-cpp ${OpenCV_LIBS})

# Executable
add_executable(face_detection src/face_detection_application.cpp)
target_link_libraries(face_detection ${PROJECT_NAME}_lib)

# age_gender_detection: separate library/executable in the same package
# (mirrors the two standalone scripts of the Python package — face_detection
# and age_detection — sharing models/ and config/ but otherwise independent).
add_library(${PROJECT_NAME}_age_gender_lib
  src/age_gender_detection_implementation.cpp
)
target_include_directories(${PROJECT_NAME}_age_gender_lib PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${OpenCV_INCLUDE_DIRS}
)
ament_target_dependencies(${PROJECT_NAME}_age_gender_lib
  rclcpp
  rclcpp_lifecycle
  std_msgs
  geometry_msgs
  sensor_msgs
  dec_interfaces
  dec_common
  cv_bridge
  ament_index_cpp
  onnxruntime_vendor
)
target_link_libraries(${PROJECT_NAME}_age_gender_lib ${OpenCV_LIBS})

add_executable(age_gender_detection src/age_gender_detection_application.cpp)
target_link_libraries(age_gender_detection ${PROJECT_NAME}_age_gender_lib)

# Install
install(TARGETS
  face_detection
  age_gender_detection
  ${PROJECT_NAME}_lib
  ${PROJECT_NAME}_age_gender_lib
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY include/  DESTINATION include/)
install(DIRECTORY config/   DESTINATION share/${PROJECT_NAME}/config)
install(DIRECTORY data/     DESTINATION share/${PROJECT_NAME}/data)
# models/ is git-ignored (large ONNX weights, not checked in) and so is
# absent on a fresh clone (e.g. CI) until manually downloaded - guard the
# install so that absence doesn't hard-fail the build.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/models")
  install(DIRECTORY models/ DESTINATION share/${PROJECT_NAME}/models)
endif()
install(DIRECTORY launch/   DESTINATION share/${PROJECT_NAME}/launch)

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
  # AgeGenderPersonProfile / AgeGenderBoundingBox live in
  # age_gender_detection_implementation.cpp, which is part of the age-gender lib.
  ament_add_gtest(test_age_gender_profile
    test/test_age_gender_profile.cpp
  )
  target_link_libraries(test_age_gender_profile ${PROJECT_NAME}_age_gender_lib)

  # GazeFilter (header-only): smoothing and hysteresis of mutual gaze.
  ament_add_gtest(test_gaze_filter test/test_gaze_filter.cpp)
  target_include_directories(test_gaze_filter PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

  # face_detection.launch.py's age_gender option: camera topic and nodes.
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_age_gender_launch test/test_age_gender_launch.py)

  # Replays the CSSR4Africa RealSense bags (scripts/fetch_test_bags.sh);
  # skips when the bags or the git-ignored models are missing.
  find_package(launch_testing_ament_cmake REQUIRED)
  add_launch_test(test/test_cssr4africa_bags_launch.py
    TIMEOUT 600
  )
endif()

ament_package()
