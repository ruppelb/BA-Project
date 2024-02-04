#include "SceneMap.h"

SceneMap::SceneMap()
{
}

void SceneMap::addKeyFrame(Frame *frame)
{
	m_keyframes.insert(frame);
}

void SceneMap::addMapPoint(MapPoint *point)
{
	m_mapPoints.insert(point);
}

void SceneMap::eraseMapPoint(MapPoint *point)
{
	m_mapPoints.erase(point);
}

std::vector<Frame *> SceneMap::getKeyFrames()
{
	return vector<Frame *>(m_keyframes.begin(), m_keyframes.end());
}

std::vector<MapPoint *> SceneMap::getMapPoints()
{
	return vector<MapPoint *>(m_mapPoints.begin(), m_mapPoints.end());
}

std::vector<float> SceneMap::getMutableCameraForFrame(Frame &frame)
{
	return std::vector<float>();
}

std::vector<float> SceneMap::getMutable3DPointForMapPoint(MapPoint &mapPoint)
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
