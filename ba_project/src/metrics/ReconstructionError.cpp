
#include "ReconstructionError.h"

double ReconstructionError::computeReconstructionError(SceneMap *estimation, SceneMap *target)
{

    // Convert SceneMap to PCL point cloud
    pcl::PointCloud<pcl::PointXYZ>::Ptr pclCloudEstimation(new pcl::PointCloud<pcl::PointXYZ>());
    pcl::PointCloud<pcl::PointXYZ>::Ptr pclCloudTarget(new pcl::PointCloud<pcl::PointXYZ>());

    for (const auto &point : estimation->getMapPoints())
    {
        Vector3f pos = point->getPosition();
        pclCloudEstimation->push_back(pcl::PointXYZ(pos.x(), pos.y(), pos.z()));
    }

    for (const auto &point : target->getMapPoints())
    {
        Vector3f pos = point->getPosition();
        pclCloudTarget->push_back(pcl::PointXYZ(pos.x(), pos.y(), pos.z()));
    }

    // Align the two point clouds
    pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
    icp.setInputSource(pclCloudEstimation);
    icp.setInputTarget(pclCloudTarget);
    pcl::PointCloud<pcl::PointXYZ> Final;
    icp.align(Final);

    // Check if the alignment has converged and print the transformation
    if (!icp.hasConverged())
    {
        std::cerr << "ICP did not converge." << std::endl;
        return std::numeric_limits<float>::max(); // Return max error
    }

    // Calculate the difference or error after alignment
    double score = icp.getFitnessScore();

    std::cout << "ICP has converged, score is " << score << std::endl;
    std::cout << icp.getFinalTransformation() << std::endl;

    return score;
}