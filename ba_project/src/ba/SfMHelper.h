#pragma once

#include <Eigen/Geometry>
#include <vector>
#include <map>
#include "Optimizer.h"
#include "../utils/Eigen.h"
#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>

enum EstimationType
{
    PNP,
    BA,
    EssentialOrHomography
};

class SfMHelper
{
public:

    static SfMHelper* getInstance();

    SfMHelper(SfMHelper const&) = delete;
    void operator=(SfMHelper const&) = delete;

    void setPoseEstimationType(EstimationType type);

    // Function to estimate the pose of the current frame, given the estimation type
    void estimatePose(Frame *frame, Frame* lastFrame, std::vector<cv::DMatch>* matches, SceneMap* map);

    // Estimate a pose based on 2D-2D correspondences
    bool recoverPose(Frame *frame1, Frame *frame2, std::vector<cv::DMatch> *matches, Matrix4f &pose);

    Eigen::Matrix4f convertToMatrix4f(cv::Mat R, cv::Mat t);

    // Triangulate points from two frames to create 3D points
    void triangulatePoints(Frame *frame1, Frame *frame2, std::vector<cv::DMatch> *matches, SceneMap *map, bool checkBaseline);

    cv::Mat getCVProjectionMatrix(Frame *frame);

    Eigen::Matrix4f setUpDebugCam(std::vector<cv::Point3f> p3d, std::vector<cv::Point2f> &points1, std::vector<cv::Point2f> &points2, cv::Mat &intr);
    
    void searchInNeighbors(Frame *frame, FeatureProcessor *fp, SceneMap *map);

    // Function to get initial pose from constant speed assumption
    Eigen::Matrix4f getPoseFromConstantSpeed(SceneMap *map);

    void cullRecentMapPoints(Frame *currentFrame, SceneMap *map);

    void cullRedundantKeyframes(Frame *currentFrame, SceneMap *map);

    void eraseOutlier(SceneMap *map, int currentFrameID);

private:
    static SfMHelper* inst_;   // The one, single instance

    SfMHelper() : estimation(EstimationType::BA){};

    //~SfMHelper();

    EstimationType estimation;
    std::vector<MapPoint *> m_recentlyAddedPoints;

    Eigen::Matrix4f estimatePoseUsingPnP(Frame *frame, std::map<int, int> pnp_to_frame_points, std::vector<cv::Point3f> &objectPoints,
                                         std::vector<cv::Point2f> &imagePoints,
                                         cv::Mat &cameraMatrix);
    void estimatePoseUsingBA(Frame *frame);
};
