cmake_minimum_required(VERSION 3.16)
project(darkspot CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc)

add_library(darkspot SHARED darkspot.cpp)
target_include_directories(darkspot PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(darkspot PRIVATE ${OpenCV_LIBS})

# Put the .so next to the Python package so darkspot.py can find it.
set_target_properties(darkspot PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../freshness/lib)
