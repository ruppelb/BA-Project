#include "SfMHelper.h"

#include <opencv2/core/eigen.hpp>

Eigen::Matrix4f SfMHelper::estimatePoseUsingPnP(std::vector<cv::Point3f>& objectPoints,
                                     std::vector<cv::Point2f>& imagePoints,
                                     cv::Mat& cameraMatrix) {
    if (objectPoints.empty() || imagePoints.empty()) {
        return false;
    }

    // SolvePnP
    cv::Mat distCoeffs;
    cv::Mat rvec, tvec;

    bool success = cv::solvePnP(objectPoints, imagePoints, cameraMatrix, distCoeffs, rvec, tvec);

    if(sucess){
        cv::Mat rotationMatrix;
        cv::Rodrigues(rvec, rotationMatrix);

        cv::Mat transformationMatrix = cv::Mat::eye(4, 4, rotationMatrix.type());

        rotationMatrix.copyTo(transformationMatrix(cv::Rect(0, 0, 3, 3)));

        tvec.copyTo(transformationMatrix(cv::Rect(3, 0, 1, 3)))

        Eigen::Matrix4f eigenMatrix;
        return cv::cv2eigen(transformationMatrix, eigenMatrix);
    }
    return nullptr;
}

void SfMHelper::triangulateNewPoint(cv::Mat& projMatrix1,
                                    cv::Mat& projMatrix2,
                                    cv::Point2f& point1,
                                    cv::Point2f& point2,
                                    cv::Point3d& outPoint) {

    std::vector<cv::Point2f> points1 = {point1};
    std::vector<cv::Point2f> points2 = {point2};

    cv::Mat points4D;
    cv::triangulatePoints(projMatrix1, projMatrix2, points1, points2, points4D);

    // Convert from homogeneous coordinates
    outPoint.x = points4D.at<float>(0, 0) / points4D.at<float>(3, 0);
    outPoint.y = points4D.at<float>(1, 0) / points4D.at<float>(3, 0);
    outPoint.z = points4D.at<float>(2, 0) / points4D.at<float>(3, 0);
}


Eigen::Matrix4f SfMHelper::estimatePose(std::vector<cv::Point3f>& objectPoints,
                                        std::vector<cv::Point2f>& imagePoints,
                                        cv::Mat& cameraMatrix) {
    Eigen::Matrix4f pose;
    switch (estimation)
    {
        case PNP:
            pose = estimatePoseUsingPnP(objectPoints, imagePoints, cameraMatrix);
            break;
        default:
            break;
    }
    return pose;
}