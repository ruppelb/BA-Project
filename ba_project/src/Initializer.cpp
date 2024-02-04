#include "Initializer.h"

using namespace cv;

Initializer::Initializer(Frame* refFrame, InitType type, SceneMap* sceneMap, SfMHelper* sfmHelper)
	:m_refFrame(refFrame),m_type(type),m_sceneMap(sceneMap), m_sfMHelper(sfmHelper)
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
	MotionOnlyBAOptimizerAngles optimizer = MotionOnlyBAOptimizerAngles();
	optimizer.setNbOfIterations(4);
	optimizer.optimizeCameraPose(currentFrame);
	cout << "Optimized Pose \n" << currentFrame->getPose() << endl;

	Matrix4f relPose = m_refFrame->getPose().inverse() * currentFrame->getPose();
	Matrix4f relGTPose = m_refFrame->getGTPose().inverse() * currentFrame->getGTPose();
	cout << "Relative Pose \n" << relPose << endl;
	cout << "Relative GT Pose \n" << relGTPose << endl;
     
    //triangulate remaining matches
	std::vector<bool> mask;
    std::vector<Vector3f> remainingPoints = m_sfMHelper->triangulatePoints(m_refFrame, currentFrame, &noMapPointInRef,false, mask);
    for (int i = 0; i < remainingPoints.size(); i++) {
		if (mask[i]) {
			// Create Map point and associate with frames
			DMatch m = noMapPointInRef[i];
			Vector3f p = remainingPoints[i];

			MapPoint* mapPoint = new MapPoint(p, m_refFrame, m.queryIdx);
			mapPoint->addObservation(currentFrame, m.trainIdx);

			m_refFrame->addAssociatedMapPoint(m.queryIdx, mapPoint);
			currentFrame->addAssociatedMapPoint(m.trainIdx, mapPoint);

			m_sceneMap->addMapPoint(mapPoint);
		}
    }

	//add keyframes
	m_sceneMap->addKeyFrame(m_refFrame);
	m_sceneMap->addKeyFrame(currentFrame);

	return true;
}

bool Initializer::initPose(Frame* currentFrame, std::vector<DMatch> matches) {
	// Compute the relative pose between frame1 and frame2
	Matrix4f relativePose;

	if (m_sfMHelper->recoverPose(m_refFrame, currentFrame, &matches, relativePose)) {

		cout << "Initial Pose: \n" << relativePose << endl;
		// Set pose of second frame
		currentFrame->setPose(relativePose);

		//relative pose of currentframe in refframe coordinate system
		Matrix4f relPose = m_refFrame->getPose().inverse() * currentFrame->getPose();
		Matrix4f relGTPose = m_refFrame->getGTPose().inverse() * currentFrame->getGTPose();
		//cout << "Relative Pose \n" << relPose << endl;
		cout << "Relative GT Pose \n" << relGTPose << endl;

		float dev = (relGTPose - relPose).block(0, 0, 3, 3).lpNorm<1>();
		cout << "Rotation Deviation: " << dev << endl;
		
		return true;
	}
	else {
		return false;
	}
}

void Initializer::initMap(Frame* currentFrame, std::vector<DMatch> matches)
{
	// Triangulate initial 3D points
	std::vector<bool> mask;
	std::vector<Vector3f> initialPoints = m_sfMHelper->triangulatePoints(m_refFrame, currentFrame, &matches, false, mask);
	
	// Add initial frames and points to the map
	m_sceneMap->addKeyFrame(m_refFrame);
	m_sceneMap->addKeyFrame(currentFrame);

	for (size_t i = 0; i < initialPoints.size(); ++i) {
		if (mask[i]) {
			Vector3f point = initialPoints[i];
			DMatch match = (matches)[i];

			int frame1Index = match.queryIdx;
			int frame2Index = match.trainIdx;

			//check for outliers
			if (!m_refFrame->isOutlier(frame1Index) && !currentFrame->isOutlier(frame2Index)) {
				MapPoint* mapPoint = new MapPoint(point, m_refFrame, frame1Index);
				m_sceneMap->addMapPoint(mapPoint);
				mapPoint->addObservation(currentFrame, frame2Index);

				m_refFrame->addAssociatedMapPoint(frame1Index, mapPoint);
				currentFrame->addAssociatedMapPoint(frame2Index, mapPoint);
			}

			//std::cout << "MapPoint Position: " << point.x() << ", " << point.y() << ", " << point.z() << ", index in frame1: " << frame1Index << ", index in frame2: " << frame2Index << std::endl;
		}
	}

	//Global BA
	GlobalBAOptimizerAngles optimizer = GlobalBAOptimizerAngles();
	optimizer.optimizeCamerasAndMapPoints(m_sceneMap);

	cout << "Optimized Pose: \n" << currentFrame->getPose() << endl;
}
