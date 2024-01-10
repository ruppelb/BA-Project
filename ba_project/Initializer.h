#pragma once

#include "Optimizer.h"
#include <Eigen/Dense>
#include "SfMHelper.h"


enum InitType{Standard, GTPose, GTDepth};

class Initializer {
public:
    Initializer(SfMHelper* sfMHelper) : m_sfMHelper(sfMHelper) {};

	Initializer(Frame* refFrame, InitType type, SceneMap* sceneMap);

	bool initialize(Frame* currentFrame, std::vector<DMatch> matches);

    bool initialize(Frame* frame1, Frame* frame2, SceneMap* map, std::vector<DMatch> *matches);

private:

    bool initPoseWithGT(Frame* currentFrame, std::vector<DMatch> matches);

	bool initWithGTDepth(Frame* currentFrame, std::vector<DMatch> matches);

	bool initPose(Frame* currentFrame, std::vector<DMatch> matches);

	void initMap(Frame* currentFrame, std::vector<DMatch> matches);

	InitType m_type;
	Frame* m_refFrame;
	SceneMap* m_sceneMap;
	SfMHelper *m_sfMHelper;
};