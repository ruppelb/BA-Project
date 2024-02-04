#include "MapPoint.h"
#include "Frame.h"

using namespace cv;

MapPoint::MapPoint(Vector3f worldPosition, Frame *observingFrame, size_t indexInFrame)
	: m_referenceKeyframe(observingFrame), m_worldPosition(worldPosition)
{
	m_observingKeyframes.insert(std::make_pair(observingFrame, indexInFrame));
	if (observingFrame != nullptr)
	{
		m_descriptor = observingFrame->getDescriptors().row(indexInFrame).clone(); // observingFrame->getDescriptors()(Range(0, 1), Range::all()).clone();
		m_viewingDirection = (m_worldPosition - observingFrame->getPose().block(0, 3, 3, 1)).normalized();
	}
}

Vector2f MapPoint::getCorresponding2DKeyPointPosition(Frame *frame)
{
	size_t mapPointIndexInFrame = m_observingKeyframes.find(frame)->second;
	Point2f point = frame->getKeypoint(mapPointIndexInFrame)->pt;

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

void MapPoint::addObservation(Frame *observingFrame, size_t index)
{
	m_observingKeyframes.insert(std::make_pair(observingFrame, index));

	// select best descriptor of all observing frames and update mean viewing direction
	computeDescriptor();
	computeViewingDirection();
}

void MapPoint::addObservationFast(Frame *observingFrame, size_t index)
{
	m_observingKeyframes.insert(std::make_pair(observingFrame, index));
}

void MapPoint::replaceObservation(Frame *observingFrame, size_t index)
{
	m_observingKeyframes[observingFrame] = index;
	computeDescriptor();
	computeViewingDirection();
}

Vector3f MapPoint::getViewingDirection()
{
	return m_viewingDirection;
}

cv::Mat MapPoint::getDescriptor()
{
	return m_descriptor;
}

std::map<Frame *, size_t> *MapPoint::getObservingKeyframes()
{
	return &m_observingKeyframes;
}

int MapPoint::getNumObserved()
{
	return m_observingKeyframes.size();
}

bool MapPoint::fuse(MapPoint *other)
{
	if (this == other)
		return false;

	// go over observations and update map point reference
	for (auto it = m_observingKeyframes.begin(); it != m_observingKeyframes.end(); it++)
	{

		Frame *observingFrame = it->first;

		if (other->isObservedBy(observingFrame))
		{
			// since new mappoint is already observed, just delete association with this
			observingFrame->eraseAssociatedMapPoint(it->second);
		}
		else
		{
			// replace association by adding new point at index
			observingFrame->addAssociatedMapPoint(it->second, other);
			other->addObservationFast(observingFrame, it->second);
		}
	}

	this->m_observingKeyframes.clear();
	other->computeDescriptor();
	other->computeViewingDirection();
	return true;
}

void MapPoint::computeViewingDirection()
{

	Vector3f viewDirSum = Vector3f::Zero();
	int n = 0;
	for (map<Frame *, size_t>::iterator it = m_observingKeyframes.begin(), end = m_observingKeyframes.end(); it != end; it++)
	{
		Frame *frame = it->first;
		Vector3f framePos = frame->getPose().block(0, 3, 3, 1);
		Vector3f viewDir = m_worldPosition - framePos;
		viewDirSum += viewDir.normalized();
		n++;
	}

	m_viewingDirection = viewDirSum / n;
}

void MapPoint::computeDescriptor()
{
	// for each descriptor in each frame compute distances to all other descriptors and take median value of all the distances. Decriptor with the smallest median distance is set to descriptor
	std::vector<cv::Mat> descriptors;
	for (map<Frame *, size_t>::iterator it = m_observingKeyframes.begin(), end = m_observingKeyframes.end(); it != end; it++)
	{
		descriptors.push_back(it->first->getDescriptor(it->second));
	}

	std::vector<std::vector<float>> distances(descriptors.size(), std::vector<float>(descriptors.size()));

	for (int i = 0; i < descriptors.size(); i++)
	{
		cv::Mat currentDesc = descriptors[i];
		distances[i][i] = 0.;

		for (int j = i + 1; j < descriptors.size(); j++)
		{
			float dist = norm(currentDesc, descriptors[j], NORM_L2);
			distances[i][j] = dist;
			distances[j][i] = dist;
		}
	}

	int index = 0;
	int smallestDis = INT_MAX;
	for (int i = 0; i < descriptors.size(); i++)
	{
		std::vector<float> curDistances = distances[i];

		sort(curDistances.begin(), curDistances.end());
		int medianDist = curDistances[((descriptors.size() / 2.0) - 1)];

		if (medianDist < smallestDis)
		{
			smallestDis = medianDist;
			index = i;
		}
	}

	m_descriptor = descriptors[index].clone();
}

bool MapPoint::isObservedBy(Frame *frame)
{
	return m_observingKeyframes.find(frame) != m_observingKeyframes.end();
}

int MapPoint::getObservedIndex(Frame *frame)
{
	auto it = m_observingKeyframes.find(frame);
	if (it != m_observingKeyframes.end())
	{
		return it->second;
	}
	return -1;
}

Frame *MapPoint::getReferenceFrame()
{
	return m_referenceKeyframe;
}
