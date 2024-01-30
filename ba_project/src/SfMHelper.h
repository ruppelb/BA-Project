#pragma once

#include <Eigen/Geometry>
#include <vector>
#include <map>
#include "Optimizer.h"
#include "Eigen.h"
#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>


enum EstimationType{PNP,BA};

class SfMHelper{
public:
    SfMHelper(EstimationType m_estimation = EstimationType::PNP) : estimation(m_estimation) {}

    void estimatePose(Frame* frame);

    Eigen::Vector3f triangulatePoint(cv::Mat projMatrix1,
                             cv::Mat projMatrix2,
                             cv::Point2f point1,
                             cv::Point2f point2);

    bool recoverPose(Frame* frame1, Frame* frame2, std::vector<cv::DMatch> *matches, Matrix4f& pose);

    Eigen::Matrix4f convertToMatrix4f(cv::Mat R, cv::Mat t);

    std::vector<Vector3f> triangulatePoints(Frame* frame1, Frame* frame2, std::vector<cv::DMatch> *matches);

    cv::Mat getCVProjectionMatrix(Frame* frame);

    Eigen::Matrix4f setUpDebugCam(std::vector < cv::Point3f> p3d, std::vector<cv::Point2f>& points1, std::vector<cv::Point2f>& points2, cv::Mat& intr);
    void searchInNeighbors(Frame* frame, FeatureProcessor* fp, SceneMap* map);

    // Function to get initial pose from constant speed assumption
    Eigen::Matrix4f getPoseFromConstantSpeed(SceneMap *map);
private:
    EstimationType estimation;

    Eigen::Matrix4f estimatePoseUsingPnP(Frame* frame, std::map<int, int> pnp_to_frame_points, std::vector<cv::Point3f>& objectPoints,
                                              std::vector<cv::Point2f>& imagePoints,
                                              cv::Mat& cameraMatrix);
    void estimatePoseUsingBA(Frame* frame);

};
