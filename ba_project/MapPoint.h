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

	MapPoint(Vector3f worldPosition, Frame* observingFrame, size_t indexInFrame);

	Vector2f getCorresponding2DKeyPointPosition(Frame* frame);

	Vector3f getPosition();
	void setPosition(Vector3f position);

	void addObservation(Frame* observingFrame, size_t index);

private:
	Vector3f m_worldPosition;
	std::map<Frame*, size_t> m_observingKeyframes; // the (value, size_t) should be the index in the mapPoint list for the (key as) keyFrame

	Mat m_descriptor;
	Frame* m_referenceKeyframe;
};
