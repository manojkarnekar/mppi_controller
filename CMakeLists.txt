cmake_minimum_required(VERSION 3.8)
project(mppi_controller)

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclpy REQUIRED)

find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(flo_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)

ament_python_install_package(${PROJECT_NAME})

install(PROGRAMS
    mppi_controller/controller_node.py
    mppi_controller/scan_costmap_node.py
    DESTINATION lib/${PROJECT_NAME})

install(DIRECTORY config/
    DESTINATION share/${PROJECT_NAME}/config)

install(DIRECTORY launch/
    DESTINATION share/${PROJECT_NAME}/launch)

ament_package()
