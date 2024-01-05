#include "MapPoint.h"

#include "Frame.h"

MapPoint::MapPoint()
{
}

Vector2f MapPoint::getCorresponding2DKeyPointPositon(Frame* frame) {
	size_t mapPointIndexInFrame = m_observingKeyframes.find(frame)->second;
	Point2f point = frame->getKeypoints()[mapPointIndexInFrame].pt;
	return Vector2f(point.x, point.y);

};
