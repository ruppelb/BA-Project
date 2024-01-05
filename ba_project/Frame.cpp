#include "Frame.h"

Frame::Frame(cv::Mat color, cv::Mat depth, Matrix4f gtPose, Matrix3f intrinsics)
	:m_pose(Matrix4f::Identity()),m_depth(depth),m_color(color),m_gtPose(gtPose),m_intrinsics(intrinsics)
{}

void Frame::setPose(Matrix4f pose)
{
	m_pose = pose;
	m_validPose = true;
}

/*
void Frame::setPose(Vector3f translation, Vector3f rotation)
{
	m_pose = Pose(translation, rotation);
	m_validPose = true;
}*/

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
	//extract translation vector from pose matrix

	return m_pose.block<3, 1>(0, 3);
}

Vector3f Frame::getRotation()
{
	//extract rotation matrix from pose matrix
	Matrix3f rot = m_pose.block<3, 3>(0, 0);

	//convert rotation matrix to vector
	AngleAxisf axis_angle = Eigen::AngleAxisf(rot);

	return axis_angle.axis()* axis_angle.angle();
}

Matrix4f Frame::getPose()
{
	return m_pose;
}

Matrix4f Frame::getGTPose()
{
	return m_gtPose;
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

Matrix3f Frame::getIntrinsics()
{
	return m_intrinsics;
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



