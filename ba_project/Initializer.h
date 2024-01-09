#pragma once

#include "Optimizer.h"
#include <Eigen/Dense>


enum InitType{Standard, GTPose, GTDepth};

class Initializer {
public:
	Initializer(Frame* refFrame, InitType type, SceneMap* sceneMap);

	bool initialize(Frame* currentFrame, std::vector<DMatch> matches);

    bool initialize(Frame* frame1, Frame* frame2, SceneMap* map, std::vector<DMatch> *matches);

private:
    Eigen::Matrix4f computeInitialPose(Frame* frame1, Frame* frame2, std::vector<DMatch> *matches);

    Eigen::Matrix4f convertToMatrix4f(cv::Mat& R, cv::Mat& t);

    std::vector<Vector3f> triangulatePoints(Frame* frame1, Frame* frame2, std::vector<DMatch> *matches);

    cv::Mat getCVProjectionMatrix(Frame* frame);

    bool initPoseWithGT(Frame* currentFrame, std::vector<DMatch> matches);

	bool initWithGTDepth(Frame* currentFrame, std::vector<DMatch> matches);

	bool initPose(Frame* currentFrame, std::vector<DMatch> matches);

	void initMap(Frame* currentFrame, std::vector<DMatch> matches);

	InitType m_type;
	Frame* m_refFrame;
	SceneMap* m_sceneMap;
};