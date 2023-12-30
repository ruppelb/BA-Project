#pragma once

#include <vector>
#include "Eigen.h"
#include "MapPoint.h"
#include "Frame.h"

using namespace std;

//holds all keyframes (with cameras?) and mappoints
class SceneMap {
protected:
	vector<Frame> keyframes;
	vector<MapPoint> mapPoints;
public:
	SceneMap() {

	}
	void addKeyFrameAndMapPoints(Frame frame) {
		// TODO translation and rotation should depend on frame
		Frame keyframe = Frame(Vector3f::Identity(), Vector3f::Identity());
		keyframe.keypoints = frame.keypoints;

		keyframes.push_back(keyframe);
	}
	std::vector<Frame>* getKeyFrames() {
		return &keyframes;
	 };
	std::vector<float>* getMutableCameraForFrame(Frame& frame) {

	 };
	std::vector<float>* getMutable3DPointForMapPoint(MapPoint& mapPoint) {

	 };
};