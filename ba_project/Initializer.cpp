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
		success = initPose();
		break;
	case GTPose:
		success = initPoseWithGT();
		break;
	case GTDepth:
		return initWithGTDepth();
		break;
	default:
		break;
	}

	if (success) {
		//initialize map
		initMap();
		return true;
	}
	return false;
}

bool Initializer::initPoseWithGT()
{
	//TODO: get GT Pose from virtual sensor
	return true;
}

bool Initializer::initWithGTDepth()
{
	//initial pose is identity
	//initalize dense map using detected matches in refFrame and the corresponding GT depth values
	return true;
}

bool Initializer::initPose()
{
	return true;
}

void Initializer::initMap()
{
	//Create keyframes
	//Add keyframes to map
	//Create Mappoints from triangulated correspondences
	//Add Mappoints to map
	//Global BAs
}
