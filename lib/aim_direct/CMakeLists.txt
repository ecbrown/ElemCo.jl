cmake_minimum_required(VERSION 3.16)
project(elemco_aim_direct LANGUAGES C)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(AIM_DIRECT "Enable optional direct libaim 0.0.1 C17 bridge" OFF)
option(FETCHCONTENT_FULLY_DISCONNECTED "Disallow remote dependency downloads during configure" ON)

add_library(elemco_aim_direct SHARED
  aim_direct_bridge.c
)

target_compile_options(elemco_aim_direct PRIVATE
  -Wall
  -Wextra
  -Werror
)

target_include_directories(elemco_aim_direct PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}"
)

if(AIM_DIRECT)
  target_sources(elemco_aim_direct PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/amalgamation/aim.c"
  )
  target_compile_definitions(elemco_aim_direct PRIVATE
    ELEMCO_AIM_DIRECT=1
    AIM_BUILDING_DLL=1
  )
  find_package(Threads REQUIRED)
  target_link_libraries(elemco_aim_direct PRIVATE Threads::Threads m)

  find_package(HDF5 COMPONENTS C QUIET)
  if(HDF5_FOUND)
    target_compile_definitions(elemco_aim_direct PRIVATE AIM_HAS_HDF5=1)
    target_include_directories(elemco_aim_direct PRIVATE ${HDF5_INCLUDE_DIRS})
    target_link_libraries(elemco_aim_direct PRIVATE ${HDF5_LIBRARIES})
  endif()
else()
  target_compile_definitions(elemco_aim_direct PRIVATE
    ELEMCO_AIM_DIRECT=0
  )
endif()
