#pragma once

#include "Eigen.h"
#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>
#include "Frame.h"
#include "SceneMap.h"
#include <vector>


enum EstimationType{PNP};

class SfMHelper{
public:
    SfMHelper(EstimationType m_estimation = EstimationType::PNP) : estimation(m_estimation) {}

    Eigen::Matrix4f estimatePose(std::vector<cv::Point3f>& objectPoints,
                                            std::vector<cv::Point2f>& imagePoints,
                                            cv::Mat& cameraMatrix);

    Eigen::Vector3f triangulatePoint(cv::Mat projMatrix1,
                             cv::Mat projMatrix2,
                             cv::Point2f point1,
                             cv::Point2f point2);

    bool recoverPose(Frame* frame1, Frame* frame2, std::vector<DMatch> *matches, Matrix4f& pose);

    Eigen::Matrix4f convertToMatrix4f(cv::Mat R, cv::Mat t);

    std::vector<Vector3f> triangulatePoints(Frame* frame1, Frame* frame2, std::vector<DMatch> *matches);

    cv::Mat getCVProjectionMatrix(Frame* frame);

    Eigen::Matrix4f setUpDebugCam(std::vector < cv::Point3f> p3d, std::vector<Point2f>& points1, std::vector<Point2f>& points2, cv::Mat& intr);
private:
    EstimationType estimation;

    Eigen::Matrix4f estimatePoseUsingPnP(std::vector<cv::Point3f>& objectPoints,
                                              std::vector<cv::Point2f>& imagePoints,
                                              cv::Mat& cameraMatrix);

};
