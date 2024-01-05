#pragma once

#include <vector>
#include "Eigen.h"
#include "opencv2/core.hpp"

#include "MapPoint.h"
#include "Pose.h"

using namespace std;
using namespace cv;

class Frame {
public:
	Frame(cv::Mat color,cv::Mat depth);

	void setPose(Pose pose);
	void setPose(Vector3f translation, Vector3f rotation);
	void setColor(cv::Mat color);
	void setDepth(cv::Mat depth);
	void setDescriptors(cv::Mat descriptors);
	void setKeypoints(vector<cv::KeyPoint> keypoints);
	void setCorners(vector<cv::Point2f> corners);
	void setMapPoints(std::vector<MapPoint*> mappoints);
	Vector3f getTranslation();
	Vector3f getRotation();
	Pose getPose();
	bool hasValidPose();
	std::vector<MapPoint*> getMapPoints();
	cv::Mat getColor();
	cv::Mat getDepth();
	cv::Mat getDescriptors();
	vector<cv::KeyPoint> getKeypoints();
	vector<cv::Point2f> getCorners();

	template <typename T>
	std::ostream& operator << (std::ostream& outs)
	{
		return outs << "(" << m_pose.getTranslation()  << ")";
	}

private:
	Mat m_color;
	Mat m_depth;
	Mat m_descriptors;
	// indexes from keypoint and mapPoints should be connected
	vector<cv::KeyPoint> m_keypoints;
	vector<MapPoint*> m_mapPoints;

	Pose m_pose;
	bool m_validPose = false;

	//for corner detectors
	vector<cv::Point2f> m_corners;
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
