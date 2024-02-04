#pragma once

#include <Eigen/Geometry>
#include <vector>
#include <map>
#include "Optimizer.h"
#include "../utils/Eigen.h"
#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/eigen.hpp>

enum FrameToFrameEstimationType
{
    PNP,
    BA
};

class SfMHelper
{
public:
    SfMHelper(FrameToFrameEstimationType m_estimation = FrameToFrameEstimationType::PNP) : estimation(m_estimation) {}

    // estimate pose of the frame based on the estimation type
    void estimatePose(Frame *frame);

    // triangulate points from two frames, based on opencv::triangulatePoints
    bool triangulatePoint(Frame *frame1, Frame *frame2, cv::Point2f point1, cv::Point2f point2, Eigen::Vector3f &out);

    std::vector<Vector3f> triangulatePoints(Frame* frame1, Frame* frame2, std::vector<cv::DMatch> *matches, bool checkBaseline, std::vector<bool>& mask);

    // recover pose from two frames, used in the initialization
    bool recoverPose(Frame *frame1, Frame *frame2, std::vector<cv::DMatch> *matches, Matrix4f &pose);

    Eigen::Matrix4f convertToMatrix4f(cv::Mat R, cv::Mat t);

    // triangulate points from two frames, based on opencv::triangulatePoints
    std::vector<Vector3f> triangulatePoints(Frame *frame1, Frame *frame2, std::vector<cv::DMatch> *matches);

    cv::Mat getCVProjectionMatrix(Frame *frame);

    Eigen::Matrix4f setUpDebugCam(std::vector<cv::Point3f> p3d, std::vector<cv::Point2f> &points1, std::vector<cv::Point2f> &points2, cv::Mat &intr);

    void searchInNeighbors(Frame *frame, FeatureProcessor *fp, SceneMap *map);

    // Calculates pose based on constant speed assumption and the previous frames
    Eigen::Matrix4f getPoseFromConstantSpeed(SceneMap *map);

private:
    FrameToFrameEstimationType estimation;

    // estimate pose of the frame using PnP from opencv
    Eigen::Matrix4f estimatePoseUsingPnP(Frame *frame, std::map<int, int> pnp_to_frame_points, std::vector<cv::Point3f> &objectPoints,
                                         std::vector<cv::Point2f> &imagePoints,
                                         cv::Mat &cameraMatrix);
    // estimates pose using motion only BA
    void estimatePoseUsingBA(Frame *frame);
};
