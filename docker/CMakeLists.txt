# Replication build: same library sources and flags as the upstream CMakeLists.txt,
# but the executables are built from patched copies of main.cc (the tracked main.cc does
# not compile) and SPextractor.cc (null-pointer dereference); see patch_main.sh.
cmake_minimum_required(VERSION 3.10)
project(SemanticallyGuidedFeatureMatchingReplication CXX)

set(UPSTREAM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." CACHE PATH "upstream source tree")
set(PATCHED_DIR "${CMAKE_CURRENT_BINARY_DIR}/patched")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug)  # upstream hard-codes Debug
endif()
add_definitions(-w)

find_package(OpenCV REQUIRED)
find_package(Torch REQUIRED)

execute_process(
  COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/patch_main.sh ${UPSTREAM_DIR}/main.cc ${PATCHED_DIR}
  RESULT_VARIABLE patch_result)
if(NOT patch_result EQUAL 0)
  message(FATAL_ERROR "patch_main.sh failed")
endif()

include_directories(${UPSTREAM_DIR} ${UPSTREAM_DIR}/include)

add_library(SemanticallyGuidedFeatureMatching SHARED
  ${UPSTREAM_DIR}/src/ORBextractor.cc
  ${PATCHED_DIR}/SPextractor.cc  # patched copy, see patch_main.sh
  ${UPSTREAM_DIR}/src/SIFTextractor.cc
  ${UPSTREAM_DIR}/src/SuperPoint.cc
  ${UPSTREAM_DIR}/src/Frame.cc
  ${UPSTREAM_DIR}/src/Initializer.cc)
target_link_libraries(SemanticallyGuidedFeatureMatching ${OpenCV_LIBS} ${TORCH_LIBRARIES})

foreach(exe main_fixed main_pair)
  add_executable(${exe} ${PATCHED_DIR}/${exe}.cc)
  target_link_libraries(${exe} SemanticallyGuidedFeatureMatching)
  set_property(TARGET ${exe} PROPERTY CXX_STANDARD 17)
endforeach()

install(TARGETS SemanticallyGuidedFeatureMatching main_fixed main_pair
  RUNTIME DESTINATION bin LIBRARY DESTINATION lib)
