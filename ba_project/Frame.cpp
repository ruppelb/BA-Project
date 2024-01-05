#include "Frame.h"

Frame::Frame(cv::Mat color, cv::Mat depth)
	:m_pose(Pose(Vector3f::Zero(), Vector3f::Zero())),m_depth(depth),m_color(color)
{}

void Frame::setPose(Pose pose)
{
	m_pose = pose;
	m_validPose = true;
}

void Frame::setPose(Vector3f translation, Vector3f rotation)
{
	m_pose = Pose(translation, rotation);
	m_validPose = true;
}

void Frame::setColor(cv::Mat color)
{
	m_color = color;
}

void Frame::setDepth(cv::Mat depth)
{
	m_depth = depth;
}

void Frame::setDescriptors(cv::Mat descriptors)
{
	m_descriptors = descriptors;
}

void Frame::setKeypoints(vector<cv::KeyPoint> keypoints)
{
	m_keypoints = keypoints;
}

void Frame::setCorners(vector<cv::Point2f> corners)
{
	m_corners = corners;
}

void Frame::setMapPoints(vector<MapPoint*> mappoints)
{
	m_mapPoints = mappoints;
}

Vector3f Frame::getTranslation()
{
	return m_pose.getTranslation();
}

Vector3f Frame::getRotation()
{
	return m_pose.getRotation();
}

Pose Frame::getPose()
{
	return m_pose;
}

bool Frame::hasValidPose()
{
	return m_validPose;
}

std::vector<MapPoint*> Frame::getMapPoints()
{
	return m_mapPoints;
}

cv::Mat Frame::getColor()
{
	return m_color;
}

cv::Mat Frame::getDepth()
{
	return m_depth;
}

cv::Mat Frame::getDescriptors()
{
	return m_descriptors;
}

vector<cv::KeyPoint> Frame::getKeypoints()
{
	return m_keypoints;
}

vector<cv::Point2f> Frame::getCorners()
{
	return m_corners;
}



