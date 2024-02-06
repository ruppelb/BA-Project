#pragma once

#include <thread>
#include <mutex>
#include <set>
#include "Eigen.h"
#include "MapPoint.h"
#include "Frame.h"


using namespace std;

//holds all keyframes (with cameras?) and mappoints
class SceneMap {
protected:
	struct cmp {
		bool operator() (Frame* a, Frame* b) const {
			return a->getID() < b->getID();
		}
	};

	std::set<Frame*,cmp> m_keyframes;
	std::set<MapPoint*> m_mapPoints;
public:
	SceneMap();
	void addKeyFrame(Frame* frame);
	void addMapPoint(MapPoint* point);
	void eraseMapPoint(MapPoint* point);
	void eraseKeyFrame(Frame* frame);
	std::vector<Frame*> getKeyFrames();
	std::vector<MapPoint*> getMapPoints();
	std::vector<float> getMutableCameraForFrame(Frame& frame);
	std::vector<float> getMutable3DPointForMapPoint(MapPoint& mapPoint);
	int getMapPointCount();
	int getKeyFrameCount();

private:
	std::mutex m_mapMutex;
	std::mutex m_frameMutex;
};