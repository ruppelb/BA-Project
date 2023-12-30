#pragma once

#include "Frame.h"

#define WITH_GT_POSE 1

class Initializer {
public:
	Initializer(Frame* refFrame) {

	}

	bool initialize() {
		if (WITH_GT_POSE) {
			initializeWithGTPose();
		}
		else {
			initializeWithGTDepth();
		}
		return true;
	}

private:
	void initializeWithGTPose();

	void initializeWithGTDepth();

};