#pragma once

#include <mutex>
#include <vector>
#include "../utils/Eigen.h"
#include <opencv2/core.hpp>

// remove circular dependency
class Frame;

using namespace std;

class MapPoint
{
public:
	MapPoint(Vector3f worldPosition, Frame *observingFrame, size_t indexInFrame);

	Vector2f getCorresponding2DKeyPointPosition(Frame *frame);

	Vector3f getPosition();
	void setPosition(Vector3f position);

	void addObservation(Frame *observingFrame, size_t index);

	void addObservationFast(Frame *observingFrame, size_t index);

	void replaceObservation(Frame *observingFrame, size_t index);

	void removeObservation(Frame *frame);

	Vector3f getViewingDirection();

	cv::Mat getDescriptor();

	std::map<Frame *, size_t> *getObservingKeyframes();

	int getNumObserved();

	bool fuse(MapPoint *other);

	void computeViewingDirection();

	void computeDescriptor();

	bool isObservedBy(Frame *frame);

	int getObservedIndex(Frame *frame);

	Frame *getReferenceFrame();

	Vector4uc getReferenceColor();

	float getMinDistance();
	float getMaxDistance();

	void erase();

	bool isInvalid();

	/*template <typename T>
	friend std::ostream& operator << (std::ostream& outs, const MapPoint& mp)
	{
		return outs << "pos(" << mp.getPosition() << ")";
	}*/

	std::string toString()
	{
		return std::string("[" + std::to_string(m_worldPosition.x()) + ", " + std::to_string(m_worldPosition.y()) + ", " + std::to_string(m_worldPosition.z()) + "]");
	}

private:
	void computeReferenceColor();

	Vector3f m_worldPosition;
	Vector3f m_viewingDirection;
	std::map<Frame *, size_t> m_observingKeyframes; // the (value, size_t) should be the index in the mapPoint list for the (key as) keyFrame
	Vector4uc m_referenceColor;

	cv::Mat m_descriptor;
	Frame *m_referenceKeyframe;
	int m_referenceIndex;
	std::mutex m_pointMutex;

	float m_maxDist;
	float m_minDist;

	bool m_invalid = false;
};
