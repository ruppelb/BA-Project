#include "SfMHelper.h"

#include <opencv2/core/eigen.hpp>

Eigen::Matrix4f SfMHelper::estimatePoseUsingPnP(std::vector<cv::Point3f>& objectPoints,
                                     std::vector<cv::Point2f>& imagePoints,
                                     cv::Mat& cameraMatrix) {
    Eigen::Matrix4f eigenMatrix = Matrix4f::Identity();

    if (objectPoints.empty() || imagePoints.empty()) {
        return eigenMatrix;
    }

    std::cout << "Image Points: " << imagePoints.size() << "; Object Points: " << objectPoints.size() << " objectPoints." << std::endl;

    //TODO: initialize rvec and tvec based on inital pose of the frame that is aqcuired by constant speed assumption
    // SolvePnP
    cv::Mat distCoeffs;
    cv::Mat rvec, tvec;

    bool success = cv::solvePnP(objectPoints, imagePoints, cameraMatrix, distCoeffs, rvec, tvec);

    if(success){
        cv::Mat rotationMatrix;
        cv::Rodrigues(rvec, rotationMatrix);

        eigenMatrix = convertToMatrix4f(rotationMatrix, tvec);
        return eigenMatrix.inverse();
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


bool SfMHelper::recoverPose(Frame* frame1, Frame* frame2, std::vector<DMatch> *matches, Matrix4f& pose) {
    // Extract matched keypoints from both frames
    std::vector<KeyPoint> keypoints1 = frame1->getKeypoints();
    std::vector<KeyPoint> keypoints2 = frame2->getKeypoints();

    // Convert keypoints to Point2f for findEssentialMat
    std::vector<Point2f> points1, points2;
    for (int i = 0; i < matches->size(); i++) {
        DMatch match = (*matches)[i];
        points1.push_back(keypoints1[match.queryIdx].pt);
        points2.push_back(keypoints2[match.trainIdx].pt);
    }

    //mask indicates inliers/outliers for recovered pose
    cv::Mat intrinsicMatrix, mask;;
    cv::eigen2cv(frame1->getIntrinsics(), intrinsicMatrix);
    // Calculate the Essential Matrix
    cv::Mat essentialMat = cv::findEssentialMat(points1, points2, intrinsicMatrix, RANSAC, 0.999,1.0,mask);

    // Decompose Essential Matrix to get rotation and translation
    cv::Mat R, t;
    int inliers = cv::recoverPose(essentialMat, points1, points2, intrinsicMatrix, R, t, mask);

    cout << "#Inliers " << inliers << endl;
    if (inliers <= 0) {
        return false;
    }

    // Convert R, t to a 4x4 transformation matrix (Matrix4f)
    pose = convertToMatrix4f(R, t);

    //mark outlier points
    for (int i = 0; i < matches->size(); i++) {
        DMatch match = (*matches)[i];
        bool inlier = mask.at<bool>(i, 0);
        if (!inlier) {
            frame1->setOutlier(match.queryIdx,true);
            frame2->setOutlier(match.trainIdx, true);
        }
    }

    return true;
}

Eigen::Matrix4f SfMHelper::convertToMatrix4f(cv::Mat& R, cv::Mat& t) {
    // Create an identity matrix
    Eigen::Matrix4f combined = Eigen::Matrix4f::Identity();

    Eigen::Matrix3f rot;
    Eigen::Vector3f trans;
    cv2eigen(R, rot);
    cv2eigen(t, trans);
    combined.block(0, 0, 3, 3) = rot;
    combined.block(0, 3, 3, 1) = trans;

    return combined;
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
    for (int i = 0; i < matches->size(); i++) {
        DMatch match = (*matches)[i];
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
    Eigen::Matrix4f extr = frame->getPose().inverse();
    Matrix<float, 3, 4> proj = extr.block(0, 0, 3, 4);
    proj = frame->getIntrinsics() * proj;

    cv::Mat res;
    cv::eigen2cv(proj, res);

    return res;
}