#include "Initializer.h"

using namespace cv;

Initializer::Initializer(std::shared_ptr<Frame>refFrame, InitType type, SceneMap *sceneMap, SfMHelper *sfmHelper)
	: m_refFrame(refFrame), m_type(type), m_sceneMap(sceneMap), m_sfMHelper(sfmHelper)
{
}

bool Initializer::initialize(std::shared_ptr<Frame>currentFrame, std::vector<DMatch> matches)
{
	bool success = false;

	// initialize pose
	switch (m_type)
	{
	case Standard:
		success = initPose(currentFrame, matches);
		break;
	case GTDepth:
		return initWithGTDepth(currentFrame, matches);
		break;
	case GTPose:
		return initWithGTPose(currentFrame, matches);
		break;
	default:
		break;
	}

	if (success)
	{
		// initialize map
		return initMap(currentFrame, matches);
	}
	return false;
}

bool Initializer::initWithGTPose(std::shared_ptr<Frame> currentFrame, std::vector<cv::DMatch> matches)
{
	//set pose with gt
	Matrix4f pose_ = m_refFrame->getGTPose().inverse() * currentFrame->getGTPose();
	currentFrame->setPose(pose_);
	

	//since map initialization fails in some cases due to low parallax, deproject matches using gt depth
	std::vector<KeyPoint> keypoints1 = m_refFrame->getKeypoints();
	std::vector<KeyPoint> keypoints2 = currentFrame->getKeypoints();

	cv::Mat depth1 = m_refFrame->getDepth();
	Matrix3f invIntr1 = m_refFrame->getIntrinsics().inverse();
	Matrix4f pose1 = m_refFrame->getPose();

	cv::Mat depth2 = currentFrame->getDepth();
	Matrix3f invIntr2 = currentFrame->getIntrinsics().inverse();
	Matrix4f pose2 = currentFrame->getPose();


	for (int i = 0; i < matches.size(); i++)
	{
		DMatch match = matches[i];

		//deproject 3d point in frame 1
		KeyPoint p1 = keypoints1[match.queryIdx];
		// pixel coordinates are subpixel, so we have to extract subpixel value
		cv::Mat interpolated1;
		cv::getRectSubPix(depth1, cv::Size(1, 1), p1.pt, interpolated1);
		float depthPrecise1 = interpolated1.at<float>(0, 0);

		// sort out points with invalid depth measurement
		if (depthPrecise1 == MINF) 
			continue;

		// deproject point to 3D
		Vector3f worldSpace1 = (pose1 * ((invIntr1 * Vector3f(p1.pt.x, p1.pt.y,1.0)) * depthPrecise1).homogeneous()).hnormalized();

		//deproject 3d point in frame2
		KeyPoint p2 = keypoints2[match.trainIdx];
		// pixel coordinates are subpixel, so we have to extract subpixel value
		cv::Mat interpolated2;
		cv::getRectSubPix(depth2, cv::Size(1, 1), p2.pt, interpolated2);
		float depthPrecise2 = interpolated2.at<float>(0, 0);

		// sort out points with invalid depth measurement
		if (depthPrecise2 == MINF)
			continue;

		// deproject point to 3D
		Vector3f worldSpace2 = (pose2 * ((invIntr2 * Vector3f(p2.pt.x, p2.pt.y, 1.0)) * depthPrecise2).homogeneous()).hnormalized();

		//check if they are roughly the same. If so add map point
		if ((worldSpace1 - worldSpace2).norm() < .03) {
			// Add map point
			std::shared_ptr<MapPoint> newMapPoint = std::make_shared<MapPoint>(worldSpace2, m_refFrame, match.queryIdx);
			// Add other frame as observation
			newMapPoint->addObservation(currentFrame, match.trainIdx);

			// Add newMapPoint reference to both frames
			m_refFrame->addAssociatedMapPoint(match.queryIdx, newMapPoint);
			currentFrame->addAssociatedMapPoint(match.trainIdx, newMapPoint);

			m_sceneMap->addMapPoint(newMapPoint);
		}
	}

	// Add initial frames to the map
	m_sceneMap->addKeyFrame(m_refFrame);
	m_sceneMap->addKeyFrame(currentFrame);

	//Create Covisibility Graph
	m_refFrame->updateCovisibilityGraph();
	currentFrame->updateCovisibilityGraph();

	//scale everything, so that distance from first frame to points is one
	float depth = m_refFrame->getMedianMapPointDepth();
	float inverseDepth = 1.0 / depth;

	if (depth < 0) {
		//TODO reset map and frames
		cout << "FAILED: Negative Depth" << endl;
		return false;
	}

	//scale baseline
	Matrix4f pose = currentFrame->getPose();
	pose.block(0, 3, 3, 1) *= inverseDepth;
	currentFrame->setPose(pose);

	//scale points
	std::vector<std::shared_ptr<MapPoint>> points = m_refFrame->getMapPoints();
	for (int i = 0; i < points.size(); i++) {
		if (points[i]) {
			points[i]->setPosition(points[i]->getPosition() * inverseDepth);
		}
	}


	return true;
}

bool Initializer::initWithGTDepth(std::shared_ptr<Frame>currentFrame, std::vector<DMatch> matches)
{
	// initial pose is identity
	// initalize dense map using detected features in refFrame and the corresponding GT depth values
	std::vector<KeyPoint> refKeypoints = m_refFrame->getKeypoints();
	cv::Mat refDepth = m_refFrame->getDepth();
	Matrix3f invIntr = m_refFrame->getIntrinsics().inverse();
	Matrix4f pose = m_refFrame->getPose(); // m_refFrame->getGTPose();

	for (int i = 0; i < refKeypoints.size(); i++)
	{
		KeyPoint p = refKeypoints[i];

		// get depth from depthMap
		// pixel coordinates are subpixel, so we have to extract subpixel value
		cv::Mat interpolated;
		cv::getRectSubPix(refDepth, cv::Size(1, 1), p.pt, interpolated);
		float depth = interpolated.at<float>(0, 0);

		// sort out points with invalid depth measurement
		if (depth == MINF)
		{
			continue;
		}

		// deproject point to camera coord
		Vector2f pixelCoords(p.pt.x, p.pt.y);
		Vector3f cameraSpace = (invIntr * pixelCoords.homogeneous()) * depth;

		// convert to world coordinates (could be omitted since initial pose is identity)
		Vector3f worldSpace = (pose * cameraSpace.homogeneous()).hnormalized();

		// Create Map point and associate with frame
		std::shared_ptr<MapPoint>mapPoint = std::make_shared<MapPoint>(worldSpace, m_refFrame, i);
		m_refFrame->addAssociatedMapPoint(i, mapPoint);

		// Add to SceneMap
		m_sceneMap->addMapPoint(mapPoint);
	}

	// perform pose estimation for source frame
	// initialize with identity and hope dense map helps to get a good pose estimate
	currentFrame->setPose(Matrix4f::Identity());

	std::vector<DMatch> noMapPointInRef;

	// add mappoint references based on matches with refframe
	for (DMatch m : matches)
	{
		int refIndex = m.queryIdx;
		int sourceIndex = m.trainIdx;

		std::shared_ptr<MapPoint>point = m_refFrame->getMapPoint(refIndex);

		if (point != nullptr)
		{
			// add cross reference
			point->addObservation(currentFrame, sourceIndex);
			currentFrame->addAssociatedMapPoint(sourceIndex, point);
		}
		else
		{
			// triangulate after pose refinement
			noMapPointInRef.push_back(m);
		}
	}
	//cout << "# matches: " << matches.size() << endl;
	//cout << "# correspondences: " << matches.size() - noMapPointInRef.size() << endl;

	//cout << "Initial Pose \n" << currentFrame->getPose() << endl;
	// optimize pose with motion only BA
	MotionOnlyBAOptimizerAngles optimizer = MotionOnlyBAOptimizerAngles();
	optimizer.setNbOfIterations(4);
	optimizer.setNbOfMaxItPerBA(20);
	optimizer.optimizeCameraPose(currentFrame);
	//cout << "Optimized Pose \n" << currentFrame->getPose() << endl;

	Matrix4f relPose = m_refFrame->getPose().inverse() * currentFrame->getPose();
	Matrix4f relGTPose = m_refFrame->getGTPose().inverse() * currentFrame->getGTPose();
	//cout << "Relative Pose \n" << relPose << endl;
	//cout << "Relative GT Pose \n" << relGTPose << endl;

	// triangulate remaining matches
	//m_sfMHelper->triangulatePoints(m_refFrame, currentFrame, &noMapPointInRef, false);

	// add keyframes
	m_sceneMap->addKeyFrame(m_refFrame);
	m_sceneMap->addKeyFrame(currentFrame);

	return true;
}

bool Initializer::initPose(std::shared_ptr<Frame>currentFrame, std::vector<DMatch> matches)
{
	// Compute the relative pose between frame1 and frame2
	Matrix4f relativePose;
	if (m_sfMHelper->recoverPose(m_refFrame, currentFrame, &matches, relativePose, m_mask))
	{
		// Set pose of second frame
		currentFrame->setPose(relativePose);
		//cout << "Initial Pose: \n" << relativePose << endl;

		return true;
	}
	else
	{
		return false;
	}
}

bool Initializer::initMap(std::shared_ptr<Frame>currentFrame, std::vector<DMatch> matches)
{

	// Triangulate initial 3D points
	float  th = 4.0;
	std::vector<KeyPoint> keypoints1 = m_refFrame->getKeypoints();
	std::vector<KeyPoint> keypoints2 = currentFrame->getKeypoints();

	Matrix4f pose1 = m_refFrame->getPose();
	Matrix4f pose2 = currentFrame->getPose();

	Matrix3f intr1 = m_refFrame->getIntrinsics();
	Matrix3f intr2 = currentFrame->getIntrinsics();

	Matrix4f proj1 = Matrix4f::Identity();
	proj1.block(0, 0, 3, 3) = intr1 * pose1.inverse().block(0, 0, 3, 3);
	proj1.block(0, 3, 3, 1) = intr1 * pose1.inverse().block(0, 3, 3, 1);
	Matrix4f proj2 = Matrix4f::Identity();
	proj2.block(0, 0, 3, 3) = intr2 * pose2.inverse().block(0, 0, 3, 3);
	proj2.block(0, 3, 3, 1) = intr2 * pose2.inverse().block(0, 3, 3, 1);

	vector<Vector3f> points3D = vector<Vector3f>(matches.size(), Vector3f::Zero());
	vector<bool> goodTriangulation = vector<bool>(matches.size(),false);
	vector<float> parallaxValues;

	int validTriangulations = 0;
	for (int i = 0; i < matches.size(); i++)
	{

		if (m_mask[i])
		{
			DMatch match = matches[i];

			Point2f kp1 = keypoints1[match.queryIdx].pt;
			Point2f kp2 = keypoints2[match.trainIdx].pt;

			//Triangulate
			Vector4f point4d = m_sfMHelper->IterativeLinearLSTriangulation(Vector3d(kp1.x, kp1.y, 1.0), proj1.cast<double>(), Vector3d(kp2.x, kp2.y, 1.0), proj2.cast<double>());

			Vector3f point3dc1 = point4d.hnormalized().cast<float>();

			if (!isfinite(point3dc1.x()) || !isfinite(point3dc1.y()) || !isfinite(point3dc1.z()))
			{
				//discard match
				continue;
			}

			//check parallax
			Vector3f ray1 = point3dc1;
			Vector3f ray2 = point3dc1 - pose2.block(0,3,3,1);
			float cosParallaxRays = ray1.dot(ray2) / (ray1.norm() * ray2.norm());

			Vector3f point3Dc2 = (pose2.inverse() * point3dc1.homogeneous()).hnormalized();

			//check reprojection error
			Vector2f pixel1 = (intr1 * point3dc1).hnormalized();
			Vector2f pixel2 = (intr2 * point3Dc2).hnormalized();

			float squaredDist1 = (pixel1 - Vector2f(kp1.x, kp1.y)).squaredNorm();
			float squaredDist2 = (pixel2 - Vector2f(kp2.x, kp2.y)).squaredNorm();
			
			if (squaredDist1 > th || squaredDist2 > th) {
				//discard match
				continue;
			}

			points3D[i] = point3dc1;
			validTriangulations++;

			if (cosParallaxRays < 0.99998) {
				goodTriangulation[i] = true;
			}

			//save parallax
			parallaxValues.push_back(cosParallaxRays);
		}
	}
	
	if (validTriangulations < 50 || validTriangulations < static_cast<int>(0.8 * matches.size())) {
		cout << "Failed #triangulations. " << validTriangulations << endl;
		return false;
	}

	//assure that at least 50 (or all points if less) have a decent parallax value
	sort(parallaxValues.begin(), parallaxValues.end());
	size_t idx = min(50, int(parallaxValues.size() - 1));
	float parallax = acos(parallaxValues[idx]) * 180 / CV_PI;

	if (parallax < 1.0) {
		cout << "Failed parallax. " << parallax << endl;
		return false;
	}

	//initialize map
	for (int i = 0; i < matches.size(); i++)
	{
		if (goodTriangulation[i]) {
			// Add triangulated point
			std::shared_ptr<MapPoint> newMapPoint = std::make_shared<MapPoint>(points3D[i], m_refFrame, matches[i].queryIdx);
			// Add other frame as observation
			newMapPoint->addObservation(currentFrame, matches[i].trainIdx);

			// Add newMapPoint reference to both frames
			m_refFrame->addAssociatedMapPoint(matches[i].queryIdx, newMapPoint);
			currentFrame->addAssociatedMapPoint(matches[i].trainIdx, newMapPoint);

			m_sceneMap->addMapPoint(newMapPoint);
		}
	}


	// Add initial frames and points to the map
	m_sceneMap->addKeyFrame(m_refFrame);
	m_sceneMap->addKeyFrame(currentFrame);

	//Create Covisibility Graph
	m_refFrame->updateCovisibilityGraph();
	currentFrame->updateCovisibilityGraph();
	
	//initial BA
	// Global BA
	GlobalBAOptimizerAngles optimizer = GlobalBAOptimizerAngles();
	optimizer.optimizeCamerasAndMapPoints(m_sceneMap, false, 0);

	//scale everything, so that distance from first frame to points is one
	float depth = m_refFrame->getMedianMapPointDepth();
	float inverseDepth = 1.0 / depth;

	if (depth < 0) {
		//TODO reset map and frames
		cout << "FAILED: Negative Depth" << endl;
		return false;
	}

	//scale baseline
	Matrix4f pose = currentFrame->getPose();
	pose.block(0, 3, 3, 1) *= inverseDepth;
	currentFrame->setPose(pose);

	//scale points
	std::vector<std::shared_ptr<MapPoint>> points = m_refFrame->getMapPoints();
	for (int i = 0; i < points.size(); i++) {
		if (points[i]) {
			points[i]->setPosition(points[i]->getPosition()* inverseDepth);
		}
	}

	//add points to recently added points
	m_sfMHelper->insertRecentlyAddedPoints(m_sceneMap->getMapPoints());


	//cout << "Optimized Pose: \n" << currentFrame->getPose() << endl;
	return true;
}

/*
	// test points
	Vector3f front = (currentFrame->getPose() * Vector3f(0, 0, 0.1).homogeneous()).hnormalized();
	std::shared_ptr<MapPoint> newMapPoint = std::make_shared<MapPoint>(front, currentFrame, Vector4uc(0, 0, 255, 255));
	m_sceneMap->addMapPoint(newMapPoint);

	Vector3f frontProj = (currentFrame->getPose().inverse() * Vector3f(0, 0, 0.3).homogeneous()).hnormalized();
	std::shared_ptr<MapPoint> newMapPoint2 = std::make_shared<MapPoint>(frontProj, currentFrame, Vector4uc(0, 0, 127, 255));
	m_sceneMap->addMapPoint(newMapPoint2);

	Vector3f right = (currentFrame->getPose() * Vector3f(0.1, 0, 0).homogeneous()).hnormalized();
	std::shared_ptr<MapPoint> newMapPoint3 = std::make_shared<MapPoint>(right, currentFrame, Vector4uc(255, 0, 0, 255));
	m_sceneMap->addMapPoint(newMapPoint3);

	Vector3f rightProj = (currentFrame->getPose().inverse() * Vector3f(0.3, 0, 0).homogeneous()).hnormalized();
	std::shared_ptr<MapPoint> newMapPoint4 = std::make_shared<MapPoint>(rightProj, currentFrame, Vector4uc(127,0,0,255));
	m_sceneMap->addMapPoint(newMapPoint4);

	Vector3f up = (currentFrame->getPose() * Vector3f(0, 0.1, 0).homogeneous()).hnormalized();
	std::shared_ptr<MapPoint> newMapPoint5 = std::make_shared<MapPoint>(up, currentFrame, Vector4uc(0, 255, 0, 255));
	m_sceneMap->addMapPoint(newMapPoint5);

	Vector3f upProj = (currentFrame->getPose().inverse() * Vector3f(0, 0.3, 0).homogeneous()).hnormalized();
	std::shared_ptr<MapPoint> newMapPoint6 = std::make_shared<MapPoint>(upProj, currentFrame, Vector4uc(0, 127, 0, 255));
	m_sceneMap->addMapPoint(newMapPoint6);
	*/
