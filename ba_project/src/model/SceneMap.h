#pragma once

#include <set>
#include "../utils/Eigen.h"
#include "MapPoint.h"
#include "Frame.h"
#include <thread>
#include <mutex>

using namespace std;

// holds all keyframes with poses and mappoints
class SceneMap
{
protected:
	struct cmp
	{
		bool operator()(Frame *a, Frame *b) const
		{
			return a->getID() < b->getID();
		}
	};

	std::set<Frame *, cmp> m_keyframes;
	std::set<MapPoint *> m_mapPoints;

public:
	SceneMap();
	// Getters and setters for scene map attributes
	void addKeyFrame(Frame *frame);
	void addMapPoint(MapPoint *point);
	void eraseMapPoint(MapPoint *point);
	std::vector<Frame *> getKeyFrames();
	std::vector<MapPoint *> getMapPoints();
	std::vector<float> getMutableCameraForFrame(Frame &frame);
	std::vector<float> getMutable3DPointForMapPoint(MapPoint &mapPoint);
	int getMapPointCount();
	int getKeyFrameCount();
	void eraseKeyFrame(Frame *frame);

private:
	std::mutex m_mapMutex;
	std::mutex m_frameMutex;
};