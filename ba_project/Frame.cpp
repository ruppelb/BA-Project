#include "Frame.h"

Frame::Frame(cv::Mat color, cv::Mat depth, Matrix4f gtPose, Matrix3f intrinsics, FeatureProcessor* fp)
	:m_pose(Matrix4f::Identity()),m_depth(depth),m_color(color),m_gtPose(gtPose),m_intrinsics(intrinsics),m_fp(fp)
{
	m_fp->detectFeatures(this);
	m_mapPoints = std::vector<MapPoint*>(m_keypoints.size());
}

void Frame::setPose(Matrix4f pose)
{
	m_pose = pose;
	m_validPose = true;
}

void Frame::setPoseFromRotTrans(VectorXf pose) {
	//set translation
	Vector3f trans = pose.block(3, 0, 3, 1);
	m_pose.block(0, 3, 3, 1) = trans;

	//set rotation
	Vector3f rotAngles = pose.block(0, 0, 3, 1);

	//convert rotation vector to matrix
	auto axis_angle = Eigen::AngleAxisf(rotAngles.x(), Vector3f::UnitX())
					* Eigen::AngleAxisf(rotAngles.y(), Vector3f::UnitY())
					* Eigen::AngleAxisf(rotAngles.z(), Vector3f::UnitZ());	
	m_pose.block<3, 3>(0, 0) = axis_angle.toRotationMatrix().inverse();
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

void Frame::addAssociatedMapPoint(int index, MapPoint* mapPoint)
{
	m_mapPoints[index] = mapPoint;
}

Vector3f Frame::getTranslation()
{
	//extract translation vector from pose matrix

	return m_pose.inverse().block<3, 1>(0, 3);
}

Vector3f Frame::getRotation()
{
	//extract rotation matrix from pose matrix
	Matrix3f rot = m_pose.inverse().block<3, 3>(0, 0);

	//convert rotation matrix to vector
	AngleAxisf axis_angle = Eigen::AngleAxisf(rot);
	//cout << "Axis:\n" << axis_angle.axis() << "\n Angle: \n" << axis_angle.angle() << "\n ende" << endl;
	return axis_angle.axis() * axis_angle.angle();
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

vector<cv::Point2f> Frame::getCorners()
{
	return m_corners;
}

cv::Mat Frame::getIntrinsicsAsCVMat(){
    cv::Mat cvMat(3, 3, CV_32F);
    for (int i = 0; i < m_intrinsics.rows(); ++i) {
        for (int j = 0; j < m_intrinsics.cols(); ++j) {
            cvMat.at<float>(i, j) = m_intrinsics(i, j);
        }
    }
    return cvMat;
}

cv::Mat Frame::getPoseAsCVMat(){
    cv::Mat cvMat(3, 3, CV_32F);
    for (int i = 0; i < m_pose.rows(); ++i) {
        for (int j = 0; j < m_pose.cols(); ++j) {
            cvMat.at<float>(i, j) = m_pose(i, j);
        }
    }
    return cvMat;
}



