
#include "ReconstructionError.h"

double ReconstructionError::computeSelfReconstructionError(SceneMap *estimation)
{

    return computeReconstructionError(estimation, estimation);
}

double ReconstructionError::computeReconstructionError(SceneMap *estimation, std::string gtMeshPath)
{

    // Convert SceneMap to PCL point cloud
    pcl::PointCloud<pcl::PointXYZ>::Ptr pclCloudEstimation(new pcl::PointCloud<pcl::PointXYZ>());
    pcl::PointCloud<pcl::PointXYZ>::Ptr pclCloudTarget(new pcl::PointCloud<pcl::PointXYZ>());

    for (const auto &point : estimation->getMapPoints())
    {
        Vector3f pos = point->getPosition();
        pclCloudEstimation->push_back(pcl::PointXYZ(pos.x(), pos.y(), pos.z()));
    }
    pcl::PLYReader Reader;
    if (Reader.read(gtMeshPath, *pclCloudTarget) == -1)
    {
        std::cout << "PLY file could not be read: " << gtMeshPath << std::endl;
    }
    pcl::io::savePLYFile(std::string("readin_room0_mesh.ply"), *pclCloudTarget);
    pcl::io::savePLYFile(std::string("estimated_room0_mesh.ply"), *pclCloudEstimation);

    return computeReconstructionErrorPCL(pclCloudEstimation, pclCloudTarget);
}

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

    return computeReconstructionErrorPCL(pclCloudEstimation, pclCloudTarget);
}

double ReconstructionError::computeReconstructionErrorPCL(pcl::PointCloud<pcl::PointXYZ>::Ptr pclCloudEstimation, pcl::PointCloud<pcl::PointXYZ>::Ptr pclCloudTarget)
{

    // Align the two point clouds
    pcl::IterativeClosestPoint<pcl::PointXYZ, pcl::PointXYZ> icp;
    icp.setInputSource(pclCloudEstimation);
    icp.setInputTarget(pclCloudTarget);
    pcl::PointCloud<pcl::PointXYZ> Final;
    icp.align(Final);

    // Create a new point cloud with color information
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr coloredCloud(new pcl::PointCloud<pcl::PointXYZRGB>);

    // Add points from the target cloud in red
    for (const auto &point : *pclCloudTarget)
    {
        pcl::PointXYZRGB coloredPoint;
        coloredPoint.x = point.x;
        coloredPoint.y = point.y;
        coloredPoint.z = point.z;
        coloredPoint.r = 255; // Red
        coloredPoint.g = 0;
        coloredPoint.b = 0;
        coloredCloud->push_back(coloredPoint);
    }

    // Add points from the aligned estimation cloud in green
    for (const auto &point : Final)
    {
        pcl::PointXYZRGB coloredPoint;
        coloredPoint.x = point.x;
        coloredPoint.y = point.y;
        coloredPoint.z = point.z;
        coloredPoint.r = 0;
        coloredPoint.g = 255; // Green
        coloredPoint.b = 0;
        coloredCloud->push_back(coloredPoint);
    }

    // Save the combined cloud to a file
    pcl::io::savePLYFile("combined_colored_cloud.ply", *coloredCloud);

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