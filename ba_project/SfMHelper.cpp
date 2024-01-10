#include "SfMHelper.h"

#include <opencv2/core/eigen.hpp>

Eigen::Matrix4f SfMHelper::estimatePoseUsingPnP(std::vector<cv::Point3f>& objectPoints,
                                     std::vector<cv::Point2f>& imagePoints,
                                     cv::Mat& cameraMatrix) {
    Eigen::Matrix4f eigenMatrix;

    if (objectPoints.empty() || imagePoints.empty()) {
        return eigenMatrix;
    }

    // SolvePnP
    cv::Mat distCoeffs;
    cv::Mat rvec, tvec;

    bool success = cv::solvePnP(objectPoints, imagePoints, cameraMatrix, distCoeffs, rvec, tvec);

    if(success){
        cv::Mat rotationMatrix;
        cv::Rodrigues(rvec, rotationMatrix);

        cv::Mat transformationMatrix = cv::Mat::eye(4, 4, rotationMatrix.type());

        rotationMatrix.copyTo(transformationMatrix(cv::Rect(0, 0, 3, 3)));

        tvec.copyTo(transformationMatrix(cv::Rect(3, 0, 1, 3)));

        cv::cv2eigen(transformationMatrix, eigenMatrix);

        return eigenMatrix;
    }
    return eigenMatrix;
}

Vector3f SfMHelper::triangulatePoint(cv::Mat projMatrix1,
                                    cv::Mat projMatrix2,
                                    cv::Point2f point1,
                                    cv::Point2f point2) {
    cv::Point3d outPoint;

    std::vector<cv::Point2f> points1 = {point1};
    std::vector<cv::Point2f> points2 = {point2};

    cv::Mat points4D;
    cv::triangulatePoints(projMatrix1, projMatrix2, points1, points2, points4D);

    // Convert from homogeneous coordinates
    outPoint.x = points4D.at<float>(0, 0) / points4D.at<float>(3, 0);
    outPoint.y = points4D.at<float>(1, 0) / points4D.at<float>(3, 0);
    outPoint.z = points4D.at<float>(2, 0) / points4D.at<float>(3, 0);

    return Eigen::Vector3f(outPoint.x, outPoint.y, outPoint.z);;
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


Eigen::Matrix4f SfMHelper::recoverPose(Frame* frame1, Frame* frame2, std::vector<DMatch> *matches) {
    // Extract matched keypoints from both frames
    std::vector<KeyPoint> keypoints1 = frame1->getKeypoints();
    std::vector<KeyPoint> keypoints2 = frame2->getKeypoints();

    // Convert keypoints to Point2f for findEssentialMat
    std::vector<Point2f> points1, points2;
    for (auto& match : *matches) {
        points1.push_back(keypoints1[match.queryIdx].pt);
        points2.push_back(keypoints2[match.trainIdx].pt);
    }

    // Calculate the Essential Matrix
    cv::Mat essentialMat = cv::findEssentialMat(points1, points2, frame1->getIntrinsicsAsCVMat(), RANSAC);

    // Decompose Essential Matrix to get rotation and translation
    cv::Mat R, t;
    cv::recoverPose(essentialMat, points1, points2, frame1->getIntrinsicsAsCVMat(), R, t);

    // Convert R, t to a 4x4 transformation matrix (Matrix4f)
    Eigen::Matrix4f pose = convertToMatrix4f(R, t);

    return pose;
}

Eigen::Matrix4f SfMHelper::convertToMatrix4f(cv::Mat& R, cv::Mat& t) {
    // Create an identity matrix
    Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();

    // Copy rotation (RR from OpenCV Mat to Eigen Matrix
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            pose(i, j) = R.at<double>(i, j);
        }
    }

    // Copy translation t from OpenCV Mat to Eigen Matrix
    for (int i = 0; i < 3; ++i) {
        pose(i, 3) = t.at<double>(i);
    }

    return pose;
}

std::vector<Vector3f> SfMHelper::triangulatePoints(Frame* frame1, Frame* frame2, std::vector<DMatch> *matches) {
    std::vector<Vector3f> points3D;

    // Projection matrices for both frames
    cv::Mat projMatrix1 = getCVProjectionMatrix(frame1);
    cv::Mat projMatrix2 = getCVProjectionMatrix(frame2);

    std::vector<KeyPoint> keypoints1 = frame1->getKeypoints();
    std::vector<KeyPoint> keypoints2 = frame2->getKeypoints();

    // Convert matched keypoints to homogeneous coordinates
    std::vector<Point2f> points1, points2;
    for (auto& match : *matches) {
        points1.push_back(keypoints1[match.queryIdx].pt);
        points2.push_back(keypoints2[match.trainIdx].pt);
    }

    // Triangulate points
    cv::Mat points4D;
    cv::triangulatePoints(projMatrix1, projMatrix2, points1, points2, points4D);

    // Convert 4D points to 3D
    for (int i = 0; i < points4D.cols; ++i) {
        Point3d pt;
        pt.x = points4D.at<float>(0, i) / points4D.at<float>(3, i);
        pt.y = points4D.at<float>(1, i) / points4D.at<float>(3, i);
        pt.z = points4D.at<float>(2, i) / points4D.at<float>(3, i);
        points3D.push_back(Vector3f(pt.x, pt.y, pt.z));
    }

    return points3D;
}

cv::Mat SfMHelper::getCVProjectionMatrix(Frame* frame){

    // OpenCv projection matrix for point triangulation needs to be 3x4
    Eigen::Matrix4f pose = frame->getPose().inverse();
    cv::Mat intrinsicMatrix = frame->getIntrinsicsAsCVMat();

    cv::Mat R(3, 3, CV_32F);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            R.at<float>(i, j) = pose(i, j);
        }
    }

    // Extract translation
    cv::Mat t(3, 1, CV_32F);
    for (int i = 0; i < 3; ++i) {
        t.at<float>(i) = pose(i, 3);
    }

    // Combine intrinsic matrix, rotation, and translation
    cv::Mat projMatrix(3, 4, CV_32F);
    cv::Mat RT(3, 4, CV_32F);
    cv::hconcat(R, t, RT);
    projMatrix = intrinsicMatrix * RT;

    return projMatrix;
}