#include "MapPoint.h"

#include "Frame.h"

MapPoint::MapPoint(Vector3f worldPosition, Frame* observingFrame)
	:m_referenceKeyframe(observingFrame),m_worldPosition(worldPosition)
{
	m_observingKeyframes.insert(std::make_pair(observingFrame, 0)); //TODO expand; just one mappoint per frame allowed now
}

Vector2f MapPoint::getCorresponding2DKeyPointPositon(Frame* frame) {
	size_t mapPointIndexInFrame = m_observingKeyframes.find(frame)->second;
	Point2f point = frame->getKeypoints()[mapPointIndexInFrame].pt;

	return Vector2f(point.x, point.y);
}

Vector3f MapPoint::getPosition()
{
	return m_worldPosition;
}

void MapPoint::setPosition(Vector3f position)
{
	m_worldPosition = position;
}
