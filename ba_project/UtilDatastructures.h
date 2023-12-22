#pragma once

#include <vector>



class MapPoint {
public: 
	MapPoint() {

	}

	Vector2f getCorresponding2DKeyPointPositon();
};

class KeyFrame {
public:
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
	std::vector<KeyFrame>* getKeyFrames() {

	 };
	std::vector<float>* getMutableCameraForFrame(KeyFrame& frame) {

	 };
	std::vector<float>* getMutable3DPointForMapPoint(MapPoint& mapPoint) {

	 };
};