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
