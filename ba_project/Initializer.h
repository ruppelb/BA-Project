#pragma once

#include "Frame.h"
#include "SceneMap.h"

enum InitType{Standard, GTPose, GTDepth};

class Initializer {
public:
	Initializer(Frame* refFrame, InitType type, SceneMap* sceneMap);

	bool initialize(Frame* source_frame, std::vector<DMatch> matches);

private:
	bool initPoseWithGT();

	bool initWithGTDepth();

	bool initPose();

	void initMap();

	InitType m_type;
	Frame* m_refFrame;
	SceneMap* m_sceneMap;
};