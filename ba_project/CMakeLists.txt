cmake_minimum_required(VERSION 3.6)

set(CMAKE_CONFIGURATION_TYPES Debug Release CACHE TYPE INTERNAL FORCE)

project(ba_project)

# Options
set(LIBRARY_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../Libs CACHE PATH "Path to lib folder")
set(Eigen3_DIR ${LIBRARY_DIR}/Eigen/share/eigen3/cmake CACHE PATH "Path to installed Eigen")
set(glog_DIR ${LIBRARY_DIR}/glog/lib/cmake/glog CACHE PATH "Path to installed glog")
set(Ceres_DIR ${LIBRARY_DIR}/Ceres/lib/cmake/Ceres CACHE PATH "Path to installed Ceres")
set(OpenCV_DIR ${LIBRARY_DIR}/opencv)
set(Flann_INCLUDE_DIR ${LIBRARY_DIR}/Flann-1.8.4/ CACHE PATH "Path to Flann source folder")


set(PCL_DIR ${LIBRARY_DIR}/PCL-1.12.0/cmake)
set(PCL_INCLUDE_DIR ${LIBRARY_DIR}/PCL-1.12.0/include/pcl-1.12/pcl)
set(PCL_LIBRARY_DIR ${LIBRARY_DIR}/PCL-1.12.0/lib)

# Use pre-compiled libraries on Windows
if(WIN32)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(FreeImage_INCLUDE_DIR ${LIBRARY_DIR}/FreeImage-3.18.0/Dist/x64/ CACHE PATH "Path to FreeImage header file")
        set(FreeImage_LIBRARY_DIR ${LIBRARY_DIR}/FreeImage-3.18.0/Dist/x64/ CACHE PATH "Path to FreeImage .lib/.dll folder")
    elseif(CMAKE_SIZEOF_VOID_P EQUAL 4)
        set(FreeImage_INCLUDE_DIR ${LIBRARY_DIR}/FreeImage-3.18.0/Dist/x32/ CACHE PATH "Path to FreeImage header file")
        set(FreeImage_LIBRARY_DIR ${LIBRARY_DIR}/FreeImage-3.18.0/Dist/x32/ CACHE PATH "Path to FreeImage .lib/.dll folder")
    endif()
endif(WIN32)

# Set C++ flags
set(CMAKE_CXX_STANDARD 14)

#find_package(nanoflann REQUIRED)
find_package(Ceres REQUIRED)
find_package(glog REQUIRED)
get_target_property(GLOG_DLL_PATH_DEBUG glog::glog IMPORTED_LOCATION_DEBUG)
get_target_property(GLOG_DLL_PATH_RELEASE glog::glog IMPORTED_LOCATION_RELEASE)
find_package(OpenCV REQUIRED)
find_package(PCL 1.12 REQUIRED) 

add_definitions("-D_DISABLE_EXTENDED_ALIGNED_STORAGE")

set(HEADER_FILES 
    src/Eigen.h 
    src/SimpleMesh.h 
    src/PointCloud.h 
    src/VirtualSensor.h 
    src/FreeImageHelper.h
    src/FeatureProcessor.h
    src/Frame.h
    src/MapPoint.h
    src/SceneMap.h
    src/Optimizer.h
    src/Initializer.h
    src/SfMHelper.h
    src/Visualizer.h
    src/ReconstructionError.h
)

set(SOURCE_FILES 
    src/FreeImageHelper.cpp
    src/FeatureProcessor.cpp
    src/Frame.cpp
    src/MapPoint.cpp
    src/SceneMap.cpp
    src/Initializer.cpp
    src/SfMHelper.cpp
    src/Optimizer.cpp
    src/Visualizer.cpp
    src/ReconstructionError.cpp
)
link_directories(${PCL_LIBRARY_DIR} ${FreeImage_LIBRARY_DIR})
add_executable(ba_project src/main.cpp ${HEADER_FILES} ${SOURCE_FILES})
target_link_libraries(ba_project ceres ${PCL_LIBRARIES} freeimage Eigen3::Eigen ${OpenCV_LIBS})
target_include_directories(ba_project PUBLIC ${PCL_INCLUDE_DIR} ${EIGEN3_INCLUDE_DIR} ${FreeImage_INCLUDE_DIR} ${Flann_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})

#set(OPENNI2_DLL_DIR )

# On Windows copy dll to executable folder
if(WIN32)
    # Visual Studio properties
    set_property(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PROPERTY VS_STARTUP_PROJECT ba_project)
    set_property(TARGET ba_project PROPERTY VS_DEBUGGER_WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/)

    # copies all files (.dll and .exe) to the build folder from "3dsmc_project\libs\PCL-1.12.0\bin" and "3dsmc_project\libs\PCL-1.12.0\3rdParty\VTK\bin"
    add_custom_command(
        TARGET ba_project POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${LIBRARY_DIR}/PCL-1.12.0/bin/"
                ${CMAKE_BINARY_DIR})
    add_custom_command(
        TARGET ba_project POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${LIBRARY_DIR}/PCL-1.12.0/3rdParty/VTK/bin/"
                ${CMAKE_BINARY_DIR})

    # On Windows copy dll to executable folder
    add_custom_command(TARGET ba_project POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${FreeImage_LIBRARY_DIR}/FreeImage.dll"
            ${CMAKE_BINARY_DIR})
    
    add_custom_command(TARGET ba_project POST_BUILD        
        COMMAND ${CMAKE_COMMAND} -E copy_if_different          
            ${GLOG_DLL_PATH_DEBUG}                       
            ${CMAKE_BINARY_DIR}
	)

    add_custom_command(TARGET ba_project POST_BUILD        
        COMMAND ${CMAKE_COMMAND} -E copy_if_different   
            $<IF:$<CONFIG:Release>,"${OpenCV_DIR}/x64/vc17/bin/opencv_world481.dll","${OpenCV_DIR}/x64/vc17/bin/opencv_world481d.dll">
            ${CMAKE_BINARY_DIR}
	)

    add_custom_command(TARGET ba_project POST_BUILD        
        COMMAND ${CMAKE_COMMAND} -E copy_if_different   
            "${OPENNI2_INCLUDE_DIR}/../Tools/OpenNI2.dll"
            ${CMAKE_BINARY_DIR}
	)

    
endif(WIN32)

# list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)
# include(googletest)