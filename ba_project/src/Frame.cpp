#include "Frame.h"
#include <opencv2/core/eigen.hpp>

Frame::Frame(cv::Mat color, cv::Mat depth, Matrix4f gtPose, Matrix3f intrinsics, FeatureProcessor* fp)
	:m_pose(Matrix4f::Identity()),m_depth(depth),m_color(color),m_gtPose(gtPose),m_intrinsics(intrinsics),m_fp(fp)
{
	m_fp->detectFeatures(this);
	m_mapPoints = std::vector<MapPoint*>(m_keypoints.size(), nullptr);
	m_outlier = std::vector<bool>(m_keypoints.size(), false);
}

Frame::Frame(Matrix4f pose)
	:m_pose(pose),m_validPose(true)
{
}

void Frame::setPose(Matrix4f pose)
{
	m_pose = pose;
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
	m_mapPoints = std::vector<MapPoint*>(m_keypoints.size(), nullptr);
	m_outlier = std::vector<bool>(m_keypoints.size(), false);
}

void Frame::setCorners(vector<cv::Point2f> corners)
{
	m_corners = corners;
}


void Frame::setMapPoints(vector<MapPoint*> mappoints)
{
	m_mapPoints = mappoints;
}

void Frame::addAssociatedMapPoint(int index, MapPoint* mapPoint)
{
	m_mapPoints[index] = mapPoint;
}

void Frame::setOutlier(int index)
{
	m_outlier[index] = true;
}

void Frame::setInlier(int index)
{
	m_outlier[index] = false;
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

MapPoint* Frame::getMapPoint(int index)
{
	if (index >= 0 && index < m_mapPoints.size()) {
		return m_mapPoints[index];
	}
	return nullptr;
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

cv::KeyPoint* Frame::getKeypoint(int index){
    if(index >= m_keypoints.size()){
        return nullptr;
    }
    return &m_keypoints[index];
}

cv::Mat Frame::getDescriptor(int index)
{
	return m_descriptors.row(index);
}

int Frame::getKeypointCount()
{
	return m_keypoints.size();
}

vector<cv::Point2f> Frame::getCorners()
{
	return m_corners;
}

bool Frame::isOutlier(int index)
{
	return m_outlier[index];
}


