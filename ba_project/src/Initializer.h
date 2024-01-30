#pragma once

#include "Optimizer.h"
#include <Eigen/Dense>
#include "SfMHelper.h"
#include <opencv2/core/eigen.hpp>
#include <opencv2/opencv.hpp>
#include <iostream>


enum InitType{Standard, GTPose, GTDepth};

class Initializer {
public:
	Initializer(Frame* refFrame, InitType type, SceneMap* sceneMap, SfMHelper* sfmHelper);

	bool initialize(Frame* currentFrame, std::vector<cv::DMatch> matches);

private:

    bool initPoseWithGT(Frame* currentFrame, std::vector<cv::DMatch> matches);

	bool initWithGTDepth(Frame* currentFrame, std::vector<cv::DMatch> matches);

	bool initPose(Frame* currentFrame, std::vector<cv::DMatch> matches);

	void initMap(Frame* currentFrame, std::vector<cv::DMatch> matches);

	InitType m_type;
	Frame* m_refFrame;
	SceneMap* m_sceneMap;
	SfMHelper *m_sfMHelper;
};