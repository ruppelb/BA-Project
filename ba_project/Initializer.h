#pragma once

#include "Frame.h"
#include "SceneMap.h"

enum InitType{Standard, GTPose, GTDepth};

class Initializer {
public:
	Initializer(Frame* refFrame, InitType type, SceneMap* sceneMap);

	bool initialize(Frame* source_frame, std::vector<DMatch> matches);

private:
	bool initPoseWithGT(Frame* source_frame, std::vector<DMatch> matches);

	bool initWithGTDepth(Frame* source_frame, std::vector<DMatch> matches);

	bool initPose(Frame* source_frame, std::vector<DMatch> matches);

	void initMap(Frame* source_frame, std::vector<DMatch> matches);

	InitType m_type;
	Frame* m_refFrame;
	SceneMap* m_sceneMap;
};