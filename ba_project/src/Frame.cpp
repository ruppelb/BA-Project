#include "Frame.h"
#include <opencv2/core/eigen.hpp>

Frame::Frame(cv::Mat color, cv::Mat depth, Matrix4f gtPose, Matrix3f intrinsics, FeatureProcessor* fp, int frameID, double timeStamp)
	:m_pose(Matrix4f::Identity()),m_depth(depth),m_color(color),m_gtPose(gtPose),m_intrinsics(intrinsics),m_fp(fp),m_frameID(frameID),m_timeStamp(timeStamp)
{
	m_fp->detectFeatures(this);
	m_mapPoints = std::vector<MapPoint*>(m_keypoints.size(), nullptr);
	m_outlier = std::vector<bool>(m_keypoints.size(), false);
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

void Frame::eraseAssociatedMapPoint(int index)
{
	m_mapPoints[index] = nullptr;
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

int Frame::getID()
{
	return m_frameID;
}

double Frame::getTimeStamp()
{
	return m_timeStamp;
}

void Frame::addCovisibilityFrame(Frame* pKF, const int& weight)
{
	//insert into map, if already existing, only update weight
	if (m_covisibilityWeights.find(pKF) != m_covisibilityWeights.end()) {
		m_covisibilityWeights[pKF] = weight;
	}
	else {
		m_covisibilityWeights.insert(std::make_pair(pKF, weight));
	}

	//update best covisible frames
	//flip map, so we can sort after weight
	vector<pair<int, Frame*> > inv;
	for (auto it = m_covisibilityWeights.begin(); it != m_covisibilityWeights.end(); it++) {
		inv.push_back(make_pair(it->second, it->first));
	}

	std::sort(inv.begin(), inv.end());

	std::vector<Frame*> sortedFrames;
	for (int i = 0; i < inv.size(); i++) {
		sortedFrames.push_back(inv[i].second);
	}

	m_orderedCovisibilityFrames = vector<Frame*>(sortedFrames.begin(), sortedFrames.end());
}

void Frame::updateCovisibilityGraph()
{
	//create covisibility graph
	std::map<Frame*, int> covisibilityWeights;
	for (int i = 0; i < m_mapPoints.size(); i++) {
		MapPoint* mp = m_mapPoints[i];

		if (mp && !isOutlier(i)) {
			map<Frame*, size_t>* observations = mp->getObservingKeyframes();

			for (auto it = observations->begin(); it != observations->end(); it++) {
				
				if (it->first == this) {
					continue;
				}
				else {
					covisibilityWeights[it->first]++;
				}
			}
		}
	}

	//add edges to other frames if #connections>threshold
	int maxConnections = 0;
	Frame* maxFrame = NULL;
	int th = 10;

	//for sorting
	vector<pair<int, Frame*>> inv;

	for (auto it = covisibilityWeights.begin(); it != covisibilityWeights.end(); it++) {
		if (it->second > maxConnections) {
			maxFrame = it->first;
			maxConnections = it->second;
		}

		if (it->second > th) {
			inv.push_back(make_pair(it->second, it->first));

			//add edge
			it->first->addCovisibilityFrame(this, it->second);
		}
	}

	//in case no frame has more than threshold connections, we at least add frame with maximal connections
	if (inv.empty()) {
		inv.push_back(make_pair(maxConnections, maxFrame));
		maxFrame->addCovisibilityFrame(this,maxConnections);
	}

	//compute sorted list for best covisibility frames
	sort(inv.begin(), inv.end());

	std::vector<Frame*> sortedFrames;
	for (int i = 0; i < inv.size(); i++) {
		sortedFrames.push_back(inv[i].second);
	}

	//update current graph with new one
	m_covisibilityWeights = covisibilityWeights;
	m_orderedCovisibilityFrames = vector<Frame*>(sortedFrames.begin(), sortedFrames.end());
}

std::vector<Frame*> Frame::getBestCovisibilityFrames(int n)
{
	//return best covisibilities
	if (m_orderedCovisibilityFrames.size() <= n) {
		return m_orderedCovisibilityFrames;
	}

	return std::vector<Frame*>(m_orderedCovisibilityFrames.begin(), m_orderedCovisibilityFrames.begin()+n);
}


