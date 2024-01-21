#pragma once

#include <vector>
#include "Eigen.h"
#include "MapPoint.h"
#include "Frame.h"

using namespace std;

//holds all keyframes (with cameras?) and mappoints
class SceneMap {
protected:
	vector<Frame*> m_keyframes;
	vector<MapPoint*> m_mapPoints;
public:
	SceneMap();
	void addKeyFrame(Frame* frame);
	void addMapPoint(MapPoint* point);
	std::vector<Frame*> getKeyFrames();
	std::vector<MapPoint*> getMapPoints();
	std::vector<float> getMutableCameraForFrame(Frame& frame);
	std::vector<float> getMutable3DPointForMapPoint(MapPoint& mapPoint);
	int getMapPointCount();
	int getKeyFrameCount();
};