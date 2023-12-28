#pragma once

#include <vector>
#include "Eigen.h"
#include "opencv2/core.hpp"


struct Frame {
	cv::Mat color;
	cv::Mat depth;
	cv::Mat descriptors;
	std::vector<cv::KeyPoint> keypoints;

	//for corner detectors
	std::vector<cv::Point2f> corners;
};

class MapPoint {
public: 
	MapPoint() {

	};

	Vector2f getCorresponding2DKeyPointPositon();
};

class KeyFrame {
private:
	Vector3f m_translation;
	Vector3f m_rotation;
public:
	std::vector<cv::KeyPoint> keypoints;

	KeyFrame(Vector3f translation, Vector3f rotation) {
		m_translation = translation;
		m_rotation = rotation;
	}
	Vector3f getCameraTranslation() {
		return Vector3f::Identity();
	};
	Vector3f getCameraRotation() {
		return Vector3f::Identity();
	};
	std::vector<MapPoint>* get3DMapPoints() {
		return NULL;
	};
};

//holds all keyframes (with cameras?) and mappoints
class SceneMap {
protected:
	std::vector<KeyFrame> kf;
public:
	void initializeWithOneFrame(Frame initFrame) {
		//TODO insert first frame and set up global pose for that frame (how?)

	}
	void addKeyFrameAndMapPoints(Frame frame) {
		// TODO translation and rotation should depend on frame
		KeyFrame keyframe = KeyFrame(Vector3f::Identity(), Vector3f::Identity());
		keyframe.keypoints = frame.keypoints;

		kf.push_back(keyframe);
	}
	std::vector<KeyFrame>* getKeyFrames() {
		return &kf;
	 };
	std::vector<float>* getMutableCameraForFrame(KeyFrame& frame) {

	 };
	std::vector<float>* getMutable3DPointForMapPoint(MapPoint& mapPoint) {

	 };
};