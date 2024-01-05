#pragma once

#include <vector>
#include "Eigen.h"
#include <opencv2/core.hpp>

//remove circular dependency
class Frame;

using namespace std;
using namespace cv;

class MapPoint {
public:

	MapPoint();
	MapPoint(Vector3f worldPosition, Frame* observingFrame) {
		m_worldPosition = worldPosition;
		m_observingKeyframes.insert(std::make_pair(observingFrame, 0)); //TODO expand; just one mappoint per frame allowed now
	}

	Vector2f getCorresponding2DKeyPointPositon(Frame* frame);

//private:
	Vector3f m_worldPosition;
	std::map<Frame*, size_t> m_observingKeyframes; // the (value, size_t) should be the index in the mapPoint list for the (key as) keyFrame

	Mat m_descriptor;
	Frame* m_referenceKeyframe;
};
