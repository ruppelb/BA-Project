#include "SceneMap.h"

void SceneMap::addKeyFrameAndMapPoints(Frame* frame)
{
	// TODO translation and rotation should depend on frame
	m_keyframes.push_back(frame);
}

std::vector<Frame*> SceneMap::getKeyFrames()
{
	return m_keyframes;
}

std::vector<float> SceneMap::getMutableCameraForFrame(Frame& frame)
{
	return std::vector<float>();
}

std::vector<float> SceneMap::getMutable3DPointForMapPoint(MapPoint& mapPoint)
{
	return std::vector<float>();
}


