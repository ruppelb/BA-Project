#include "Initializer.h"

bool Initializer::initialize(Frame* source_frame, std::vector<DMatch> matches)
{
	if (WITH_GT_POSE) {
		initializeWithGTPose();
	}
	else {
		initializeWithGTDepth();
	}
	return true;
}

void Initializer::initializeWithGTPose() {
	//TODO get from virtual sensor
}

void Initializer::initializeWithGTDepth() {
	//TODO triangulate the two camera positions with the found initMatches

	//TODO get constant speed from the two camera's distance

}
