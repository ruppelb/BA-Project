#pragma once

#include <vector>
#include "Eigen.h"
#include "Frame.h"

using namespace std;
using namespace cv;

class MapPoint {
public: 
	//TODO resolve syntax errors with Frame*

	Vector3f worldPosition;
	//std::map<Frame*, size_t> observingKeyframes; // the (value, size_t) should be the index in the mapPoint list for the (key as) keyFrame

	Mat descriptor;
	//Frame* referenceKeyframe;

	MapPoint() {

	};

	Vector2f getCorresponding2DKeyPointPositon();
};
