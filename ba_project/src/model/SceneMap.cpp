#include "SceneMap.h"

SceneMap::SceneMap()
{
}

void SceneMap::addKeyFrame(Frame *frame)
{
	frame->setKeyFrame();

	std::lock_guard<std::mutex> lock(m_frameMutex);
	m_keyframes.insert(frame);
}

void SceneMap::addMapPoint(MapPoint *point)
{
	std::lock_guard<std::mutex> lock(m_mapMutex);
	m_mapPoints.insert(point);
}

void SceneMap::eraseMapPoint(MapPoint *point)
{
	std::lock_guard<std::mutex> lock(m_mapMutex);
	m_mapPoints.erase(point);
}

void SceneMap::eraseKeyFrame(Frame *frame)
{
	std::lock_guard<std::mutex> lock(m_frameMutex);
	m_keyframes.erase(frame);
}

std::vector<Frame *> SceneMap::getKeyFrames()
{
	std::lock_guard<std::mutex> lock(m_frameMutex);
	return vector<Frame *>(m_keyframes.begin(), m_keyframes.end());
}

std::vector<MapPoint *> SceneMap::getMapPoints()
{
	std::lock_guard<std::mutex> lock(m_mapMutex);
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
	std::lock_guard<std::mutex> lock(m_mapMutex);
	return m_mapPoints.size();
}

int SceneMap::getKeyFrameCount()
{
	std::lock_guard<std::mutex> lock(m_frameMutex);
	return m_keyframes.size();
}
