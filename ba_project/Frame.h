#pragma once

#include <vector>
#include "Eigen.h"
#include "opencv2/core.hpp"

#include "MapPoint.h"
#include "Util.h"

using namespace std;
using namespace cv;

class Frame {
public:
	Frame() {

	}
	Frame(Vector3f translation, Vector3f rotation) {
		pose = Pose(translation, rotation);
	}

	Mat color;
	Mat depth;
	Mat descriptors;
	// indexes from keypoint and mapPoints should be connected
	vector<cv::KeyPoint> keypoints;
	vector<MapPoint*> mapPoints;

	Pose pose;

	//for corner detectors
	vector<cv::Point2f> corners;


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

//class KeyFrame : Frame {
//private:
//public:
//	std::vector<cv::KeyPoint> keypoints;
//
//	KeyFrame() {
//
//	}
//	KeyFrame(Vector3f translation, Vector3f rotation) {
//		pose = Pose(translation, rotation);
//	}
//
//	Vector3f getCameraTranslation() {
//		return Vector3f::Identity();
//	};
//	Vector3f getCameraRotation() {
//		return Vector3f::Identity();
//	};
//	std::vector<MapPoint>* get3DMapPoints() {
//		return NULL;
//	};
//};
