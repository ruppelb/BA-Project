#pragma once

#include <pcl/point_types.h>
#include <pcl/point_cloud.h>
#include <pcl/registration/icp.h>
#include <pcl/filters/voxel_grid.h>
#include "../model/SceneMap.h"

// class to compute reconstruction error between two point clouds
class ReconstructionError
{

public:
    // constructor
    ReconstructionError(){};

    // destructor
    ~ReconstructionError(){};

    // compute reconstruction error between two point clouds
    double computeReconstructionError(SceneMap *estimation, SceneMap *target);
};