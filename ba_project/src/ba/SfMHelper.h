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
    EssentialOrHomography,
    GT
};

class SfMHelper
{
public:

    static SfMHelper* getInstance();

    SfMHelper(SfMHelper const&) = delete;
    void operator=(SfMHelper const&) = delete;

    void setPoseEstimationType(EstimationType type);

    EstimationType getPoseEstimationType() { return estimation; };

    void setMap(SceneMap* map);

    // Function to estimate the pose of the current frame, given the estimation type
    void estimatePose(std::shared_ptr<Frame>frame, std::shared_ptr<Frame> lastFrame, std::vector<cv::DMatch>* matches);

    // Estimate a pose based on 2D-2D correspondences
    bool recoverPose(std::shared_ptr<Frame>frame1, std::shared_ptr<Frame>frame2, std::vector<cv::DMatch> *matches, Matrix4f &pose, std::vector<bool> &mask);

    Eigen::Matrix4f convertToMatrix4f(cv::Mat R, cv::Mat t);

    // Triangulate points from two frames to create 3D points
    int triangulatePoints(std::shared_ptr<Frame>frame1, std::shared_ptr<Frame>frame2, std::vector<cv::DMatch> *matches);

    Eigen::Matrix4f setUpDebugCam(std::vector<cv::Point3f> p3d, std::vector<cv::Point2f> &points1, std::vector<cv::Point2f> &points2, cv::Mat &intr);
    
    void createNewMapPoints(std::shared_ptr<Frame>frame);
    void searchInNeighbors(std::shared_ptr<Frame>frame, FeatureProcessor *fp, int numNeighbors);

    void cullRecentMapPoints(std::shared_ptr<Frame>currentFrame);

    void cullRedundantKeyframes(std::shared_ptr<Frame>currentFrame);

    void eraseOutlier(int currentKeyFrameID);

    void optimizePoseGraph(FeatureProcessor* fp);

    int associateLastFramePointsProjective(std::shared_ptr<Frame>currentFrame, std::shared_ptr<Frame> lastFrame);

    int associateLastFramePoints2D2D(std::shared_ptr<Frame>currentFrame, std::shared_ptr<Frame> lastFrame, std::vector<cv::DMatch>* matches);

    int associateLocalMapPoints(std::shared_ptr<Frame>currentFrame);

    void updateReferences(std::shared_ptr<Frame>currentFrame);

    bool needKeyframe(std::shared_ptr<Frame>currentFrame);

    Vector4f IterativeLinearLSTriangulation(Vector3d u0, Matrix4d P0, Vector3d u1, Matrix4d P1);

    void insertRecentlyAddedPoints(std::vector<std::shared_ptr<MapPoint>> points);

    bool checkEpipolarLineDistance(Vector2f p1, Vector2f p2, Matrix3f fundamental, int octave);

private:
    static SfMHelper* inst_;   // The one, single instance

    SfMHelper() : estimation(EstimationType::BA){};

    //~SfMHelper();

    EstimationType estimation;
    std::vector<std::shared_ptr<MapPoint>> m_recentlyAddedPoints;
    SceneMap* m_map;
    std::shared_ptr<Frame> m_referenceFrame;
    std::vector<std::shared_ptr<Frame>> m_localKeyframes;
    std::vector<std::shared_ptr<MapPoint>> m_localMapPoints;
    const float m_thHigh = 0.4;
    const float m_thLow = 0.2;


    void estimatePoseUsingPnP(std::shared_ptr<Frame> frame);
    void estimatePoseUsingBA(std::shared_ptr<Frame> frame);
    void estimatePoseUsingGT(std::shared_ptr<Frame> frame);
};
