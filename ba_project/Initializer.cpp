#include "Initializer.h"

Initializer::Initializer(Frame* refFrame, InitType type, SceneMap* sceneMap)
	:m_refFrame(refFrame),m_type(type),m_sceneMap(sceneMap)
{}

bool Initializer::initialize(Frame* source_frame, std::vector<DMatch> matches)
{
	bool success = false;

	//initialize pose
	switch (m_type)
	{
	case Standard:
		success = initPose(source_frame,matches);
		break;
	case GTPose:
		success = initPoseWithGT(source_frame, matches);
		break;
	case GTDepth:
		return initWithGTDepth(source_frame, matches);
		break;
	default:
		break;
	}

	if (success) {
		//initialize map
		initMap(source_frame, matches);
		return true;
	}
	return false;
}

bool Initializer::initPoseWithGT(Frame* source_frame, std::vector<DMatch> matches)
{
	//TODO: get GT Pose from virtual sensor
	return true;
}

bool Initializer::initWithGTDepth(Frame* source_frame, std::vector<DMatch> matches)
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
	source_frame->setPose(Matrix4f::Identity());

	std::vector<DMatch> noMapPointInRef;

	//add mappoint references based on matches with refframe
	for (DMatch m : matches) {
		int refIndex = m.queryIdx;
		int sourceIndex = m.trainIdx;

		MapPoint* point = m_refFrame->getMapPoint(refIndex);

		if (point != nullptr) {
			// add cross reference
			point->addObservation(source_frame, sourceIndex);
			source_frame->addAssociatedMapPoint(sourceIndex, point);
		}
		else {
			//triangulate after pose refinement
			noMapPointInRef.push_back(m);
		}
	}
	cout << "# matches: " << matches.size() << endl;
	cout << "# correspondences: " << matches.size() - noMapPointInRef.size() << endl;

	cout << "Initial Pose \n" << source_frame->getPose() << endl;
	//optimize pose with motion only BA
	MotionOnlyBAOptimizer optimizer = MotionOnlyBAOptimizer();
	optimizer.optimizeCameraPose(source_frame);
	cout << "Optimized Pose \n" << source_frame->getPose() << endl;

	Matrix4f relPose = m_refFrame->getPose().inverse() * source_frame->getPose();
	Matrix4f relGTPose = m_refFrame->getGTPose().inverse() * source_frame->getGTPose();
	cout << "Relative Pose \n" << relPose << endl;
	cout << "Relative GT Pose \n" << relGTPose << endl;

	//add keyframes
	m_sceneMap->addKeyFrame(m_refFrame);
	m_sceneMap->addKeyFrame(source_frame);

	return true;
}

bool Initializer::initPose(Frame* source_frame, std::vector<DMatch> matches)
{
	return true;
}

void Initializer::initMap(Frame* source_frame, std::vector<DMatch> matches)
{
	//Create keyframes
	//Add keyframes to map
	//Create Mappoints from triangulated correspondences
	//Add Mappoints to map
	//Global BAs
}
