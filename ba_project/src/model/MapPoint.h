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

	// Getters and setters for map point attributes
	Vector2f getCorresponding2DKeyPointPosition(Frame *frame);
	Vector3f getPosition();
	void setPosition(Vector3f position);
	void addObservation(Frame *observingFrame, size_t index);
	void addObservationFast(Frame *observingFrame, size_t index);
	void replaceObservation(Frame *observingFrame, size_t index);
	Vector3f getViewingDirection();
	cv::Mat getDescriptor();
	std::map<Frame *, size_t> *getObservingKeyframes();
	int getNumObserved();
	Frame *getReferenceFrame();

	// combine two map points
	bool fuse(MapPoint *other);

	// compute viewing direction from the point
	void computeViewingDirection();

	// compute the descriptor from the observing frames
	void computeDescriptor();

	// check if the map point is observed by the frame
	bool isObservedBy(Frame *frame);

	// get the index of the observed frame in the map point
	int getObservedIndex(Frame *frame);

	Vector4uc getReferenceColor();

	std::string toString()
	{
		return std::string("[" + std::to_string(m_worldPosition.x()) + ", " + std::to_string(m_worldPosition.y()) + ", " + std::to_string(m_worldPosition.z()) + "]");
	}

private:
	Vector3f m_worldPosition;
	Vector3f m_viewingDirection;
	std::map<Frame *, size_t> m_observingKeyframes; // the (value, size_t) should be the index in the mapPoint list for the (key as) keyFrame
	Vector4uc m_referenceColor;

	cv::Mat m_descriptor;
	Frame *m_referenceKeyframe;
	std::mutex m_pointMutex;
};
