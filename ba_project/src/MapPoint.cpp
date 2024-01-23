#include "MapPoint.h"

#include "Frame.h"

MapPoint::MapPoint(Vector3f worldPosition, Frame* observingFrame, size_t indexInFrame)
	:m_referenceKeyframe(observingFrame),m_worldPosition(worldPosition)
{
	m_observingKeyframes.insert(std::make_pair(observingFrame, indexInFrame));
	m_descriptor = observingFrame->getDescriptors().row(indexInFrame).clone();//observingFrame->getDescriptors()(Range(0, 1), Range::all()).clone();
}

Vector2f MapPoint::getCorresponding2DKeyPointPosition(Frame* frame) {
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

void MapPoint::addObservation(Frame* observingFrame, size_t index)
{
	m_observingKeyframes.insert(std::make_pair(observingFrame, index));

	//TODO: select best descriptor of all observing frames and update reference frame
}