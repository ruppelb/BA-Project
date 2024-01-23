#include "SceneMap.h"

SceneMap::SceneMap()
{
}

void SceneMap::addKeyFrame(Frame* frame)
{
	// TODO translation and rotation should depend on frame
	m_keyframes.push_back(frame);
}

void SceneMap::addMapPoint(MapPoint* point)
{
	m_mapPoints.push_back(point);
}

std::vector<Frame*> SceneMap::getKeyFrames()
{
	return m_keyframes;
}

std::vector<MapPoint*> SceneMap::getMapPoints()
{
	return m_mapPoints;
}

std::vector<float> SceneMap::getMutableCameraForFrame(Frame& frame)
{
	return std::vector<float>();
}

std::vector<float> SceneMap::getMutable3DPointForMapPoint(MapPoint& mapPoint)
{
	return std::vector<float>();
}

int SceneMap::getMapPointCount()
{
	return m_mapPoints.size();
}

int SceneMap::getKeyFrameCount()
{
	return m_keyframes.size();
}


