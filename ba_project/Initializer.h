#pragma once

#include "Frame.h"

#define WITH_GT_POSE 1

class Initializer {
public:
	Initializer(Frame* refFrame) {

	}

	bool initialize(Frame* source_frame, std::vector<DMatch> matches);

private:
	void initializeWithGTPose();

	void initializeWithGTDepth();

};