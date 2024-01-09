#include "Initializer.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <opencv2/core/eigen.hpp>

Initializer::Initializer(Frame* refFrame, InitType type, SceneMap* sceneMap)
	:m_refFrame(refFrame),m_type(type),m_sceneMap(sceneMap)
{}

bool Initializer::initialize(Frame* currentFrame, std::vector<DMatch> matches)
{
	bool success = false;

	//initialize pose
	switch (m_type)
	{
	case Standard:
		success = initPose(currentFrame,matches);
		break;
	case GTPose:
		success = initPoseWithGT(currentFrame, matches);
		break;
	case GTDepth:
		return initWithGTDepth(currentFrame, matches);
		break;
	default:
		break;
	}

	if (success) {
		//initialize map
		initMap(currentFrame, matches);
		return true;
	}
	return false;
}

bool Initializer::initialize(Frame* frame1, Frame* frame2, SceneMap* map, std::vector<DMatch> *matches) {
    // Compute the relative pose between frame1 and frame2
    Matrix4f relativePose = computeInitialPose(frame1, frame2, matches);

    for (int i = 0; i < relativePose.rows(); ++i) {
        for (int j = 0; j < relativePose.cols(); ++j) {
            std::cout << relativePose(i, j);
            if (j < relativePose.cols() - 1) std::cout << ", ";
        }
        std::cout << std::endl;
    }

    // Set pose of second frame
    frame2->setPose(relativePose);

    // Triangulate initial 3D points
    std::vector<Vector3f> initialPoints = triangulatePoints(frame1, frame2, matches);

    // Add initial frames and points to the map
    map->addKeyFrame(frame1);
    map->addKeyFrame(frame2);

    for (size_t i = 0; i < initialPoints.size(); ++i) {
        Vector3f& point = initialPoints[i];
        DMatch& match = (*matches)[i];

        int frame1Index = match.queryIdx;
        int frame2Index = match.trainIdx;

        MapPoint* mapPoint = new MapPoint(point, frame1, frame1Index);
        map->addMapPoint(mapPoint);

        std::cout << "MapPoint Position: " << point.x() << ", " << point.y() << ", " << point.z() << ", index in frame1: " << frame1Index << ", index in frame2: " << frame2Index << std::endl;
    }
    return true;
}

Eigen::Matrix4f Initializer::computeInitialPose(Frame* frame1, Frame* frame2, std::vector<DMatch> *matches) {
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

Eigen::Matrix4f Initializer::convertToMatrix4f(cv::Mat& R, cv::Mat& t) {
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

std::vector<Vector3f> Initializer::triangulatePoints(Frame* frame1, Frame* frame2, std::vector<DMatch> *matches) {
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

cv::Mat Initializer::getCVProjectionMatrix(Frame* frame){

    // OpenCv projection matrix for point triangulation needs to be 3x4
    Eigen::Matrix4f pose = frame->getPose();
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

bool Initializer::initPoseWithGT(Frame* currentFrame, std::vector<DMatch> matches)
{
	//TODO: get GT Pose from virtual sensor
	return true;
}

bool Initializer::initWithGTDepth(Frame* currentFrame, std::vector<DMatch> matches)
{
	//initial pose is identity
	//initalize dense map using detected features in refFrame and the corresponding GT depth values
	std::vector<KeyPoint> refKeypoints = m_refFrame->getKeypoints();
	cv::Mat refDepth = m_refFrame->getDepth();
	Matrix3f invIntr = m_refFrame->getIntrinsics().inverse();
	Matrix4f pose = m_refFrame->getPose();//m_refFrame->getGTPose();

	for (int i = 0; i < refKeypoints.size(); i++) {
		KeyPoint p = refKeypoints[i];

		//get depth from depthMap
		//pixel coordinates are subpixel, so we have to extract subpixel value
		cv::Mat interpolated;
		cv::getRectSubPix(refDepth, cv::Size(1, 1), p.pt, interpolated);
		float depth = interpolated.at<float>(0, 0);

		//sort out points with invalid depth measurement
		if (depth == MINF) {
			continue;
		}

		//deproject point to camera coord
		Vector2f pixelCoords(p.pt.x, p.pt.y);
		Vector3f cameraSpace = (invIntr * pixelCoords.homogeneous()) * depth;

		//convert to world coordinates (could be omitted since initial pose is identity)
		Vector3f worldSpace = (pose * cameraSpace.homogeneous()).hnormalized();

		//Create Map point and associate with frame
		MapPoint* mapPoint = new MapPoint(worldSpace, m_refFrame, i);
		m_refFrame->addAssociatedMapPoint(i, mapPoint);

		//Add to SceneMap
		m_sceneMap->addMapPoint(mapPoint);
	}
	
	//perform pose estimation for source frame
	//initialize with identity and hope dense map helps to get a good pose estimate
	currentFrame->setPose(Matrix4f::Identity());

	std::vector<DMatch> noMapPointInRef;

	//add mappoint references based on matches with refframe
	for (DMatch m : matches) {
		int refIndex = m.queryIdx;
		int sourceIndex = m.trainIdx;

		MapPoint* point = m_refFrame->getMapPoint(refIndex);

		if (point != nullptr) {
			// add cross reference
			point->addObservation(currentFrame, sourceIndex);
			currentFrame->addAssociatedMapPoint(sourceIndex, point);
		}
		else {
			//triangulate after pose refinement
			noMapPointInRef.push_back(m);
		}
	}
	cout << "# matches: " << matches.size() << endl;
	cout << "# correspondences: " << matches.size() - noMapPointInRef.size() << endl;

	cout << "Initial Pose \n" << currentFrame->getPose() << endl;
	//optimize pose with motion only BA
	MotionOnlyBAOptimizer optimizer = MotionOnlyBAOptimizer();
	optimizer.optimizeCameraPose(currentFrame);
	cout << "Optimized Pose \n" << currentFrame->getPose() << endl;

	Matrix4f relPose = m_refFrame->getPose().inverse() * currentFrame->getPose();
	Matrix4f relGTPose = m_refFrame->getGTPose().inverse() * currentFrame->getGTPose();
	cout << "Relative Pose \n" << relPose << endl;
	cout << "Relative GT Pose \n" << relGTPose << endl;

    //triangulate remaining matches
    std::vector<Vector3f> remainingPoints = triangulatePoints(m_refFrame, currentFrame, &noMapPointInRef);
    for (int i = 0; i < remainingPoints.size(); i++) {
        // Create Map point and associate with frames
        DMatch m = noMapPointInRef[i];
        Vector3f p = remainingPoints[i];

        MapPoint * mapPoint = new MapPoint(p, m_refFrame, m.queryIdx);
        mapPoint->addObservation(currentFrame, m.trainIdx);

        m_refFrame->addAssociatedMapPoint(m.queryIdx, mapPoint);
        currentFrame->addAssociatedMapPoint(m.trainIdx, mapPoint);

        m_sceneMap->addMapPoint(mapPoint);
    }

	//add keyframes
	m_sceneMap->addKeyFrame(m_refFrame);
	m_sceneMap->addKeyFrame(currentFrame);

	return true;
}

bool Initializer::initPose(Frame* currentFrame, std::vector<DMatch> matches)
{
	return true;
}

void Initializer::initMap(Frame* currentFrame, std::vector<DMatch> matches)
{
	//Create keyframes
	//Add keyframes to map
	//Create Mappoints from triangulated correspondences
	//Add Mappoints to map
	//Global BAs
}
