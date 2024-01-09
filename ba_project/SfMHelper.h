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
    SfMHelper(EstimationType m_estimation = EstimationType.PNP) : estimation(m_estimation) {}

    Eigen::Matrix4f estimatePose(std::vector<cv::Point3f>& objectPoints,
                                            std::vector<cv::Point2f>& imagePoints,
                                            cv::Mat& cameraMatrix);

    void triangulateNewPoint(cv::Mat& projMatrix1,
                             cv::Mat& projMatrix2,
                             cv::Point2f& point1,
                             cv::Point2f& point2,
                             cv::Point3d& outPoint);



private:
    EstimationType estimation;

    Eigen::Matrix4f estimatePoseUsingPnP(std::vector<cv::Point3f>& objectPoints,
                                              std::vector<cv::Point2f>& imagePoints,
                                              cv::Mat& cameraMatrix);
};
