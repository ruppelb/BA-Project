#pragma once 

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/registration/icp.h>
#include <pcl/filters/voxel_grid.h>
#include<pcl/io/ply_io.h>
#include "SceneMap.h"

// class to compute reconstruction error between two point clouds
class ReconstructionError
{

public:
    // constructor
    ReconstructionError(){};

    // destructor
    ~ReconstructionError(){};

    double ReconstructionError::computeReconstructionErrorPCL(pcl::PointCloud<pcl::PointXYZ>::Ptr pclCloudEstimation, pcl::PointCloud<pcl::PointXYZ>::Ptr pclCloudTarget);

    // compute reconstruction error between two point clouds
    double computeReconstructionError(SceneMap* estimation, SceneMap* target);

    double computeReconstructionError(SceneMap* estimation, std::string gtMeshPath);

    double computeSelfReconstructionError(SceneMap* estimation);

};