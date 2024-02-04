#include <iostream>
#include <fstream>
#include <opencv2/opencv.hpp>

#include "Eigen.h"
#include "VirtualSensor.h"
#include "SimpleMesh.h"
#include "PointCloud.h"
#include "FeatureProcessor.h"
#include "Optimizer.h"
#include "Initializer.h"
#include <opencv2/calib3d.hpp>
#include "SfMHelper.h"
#include "FeatureProcessor.h"
#include "Visualizer.h"
#include "ReconstructionError.h"
#include <opencv2/opencv.hpp>

#define DISPLAY_COLOR 0
#define DISPLAY_DEPTH 0
#define DISPLAY_MATCHES 0
#define DEBUG_TOGGLE 0
#define PROCESSED_FRAMES 100
#define DISPLAY_POINTCLOUD 1
#define TRAJECTORY_TOGGLE 1 


using namespace std;
using namespace cv;

int main() {
	std::string filenameIn = std::string("../../Data/rgbd_dataset_freiburg1_xyz/"); DatasetName datasetname = DatasetName::FreiburgXYZ;
	//std::string filenameIn = std::string("../../Data/rgbd_dataset_freiburg1_teddy/"); DatasetName datasetname = DatasetName::FreiburgTeddy;
	
	//std::string filenameIn = std::string("../../data/Replica/Replica/room0/"); DatasetName datasetname = DatasetName::ReplicaRoom;
	std::string gtMeshPath = std::string("../../data/Replica/Replica/room0_mesh.ply");

	std::string filenameBaseOut = std::string("mesh_");
	std::string fileNameTrajectory = std::string("estimatedPoses.txt");
	// Load video
	std::cout << "Initialize virtual sensor..." << std::endl;
	VirtualSensor sensor;
	if (!sensor.init(filenameIn, datasetname)) {
		std::cout << "Failed to initialize the sensor!\nCheck file path!" << std::endl;
		return -1;
	}

	FeatureProcessor featureProcessor;
	if (!featureProcessor.init(SURF, DISPLAY_MATCHES)) {
		std::cout << "Failed to initialize the feature processor!" << std::endl;
		return -1;
	}

	bool initialized = false;
	//use new to make an object with dynamic storage duration regardless of the scope
	Frame* initialFrame = nullptr;
	Frame* lastFrame = nullptr;
	Matrix4f lastLastPose = Matrix4f::Identity();

	// the current map where all processed Keyframes and MapPoints should be stored
	SceneMap* map = new SceneMap();
	Initializer* initer = static_cast<Initializer*>(NULL);
	SfMHelper* sfMHelper = new SfMHelper(EstimationType::BA);
	
	Visualizer* visualizer;

	if (DISPLAY_POINTCLOUD) {
		visualizer = new Visualizer(map);
	}

	int frameCounter = -1;
	for (int i = 0; sensor.processNextFrame() && i < PROCESSED_FRAMES; i++) {
		if (i % 1 == 0) {
			frameCounter++;
			cv::Mat colorImg = cv::Mat(sensor.getColorImageHeight(), sensor.getColorImageWidth(), CV_8UC4, sensor.getColorRGBX());

			if (DISPLAY_COLOR) {
				cv::namedWindow("Color Image", cv::WindowFlags::WINDOW_AUTOSIZE);
				if (!colorImg.data)
				{
					printf("No color image data \n");
				}
				else {
					cv::Mat convImg;
					cv::cvtColor(colorImg, convImg, cv::COLOR_BGRA2RGBA);
					cv::imshow("Color Image", convImg);
				}
				cv::waitKey();
			}

			cv::Mat depthImg = cv::Mat(sensor.getDepthImageHeight(), sensor.getDepthImageWidth(), CV_32FC1, sensor.getDepth());

			if (DISPLAY_DEPTH) {
				cv::namedWindow("Depth Image", cv::WindowFlags::WINDOW_AUTOSIZE);
				if (!depthImg.data) {
					printf("No depth image data \n");
				}
				else {
					cv::Mat convImg;
					depthImg.convertTo(convImg, CV_8UC1);
					convImg *= 10.0;
					cv::imshow("Depth Image", convImg);

				}
				cv::waitKey();
			}
			Frame* currentFrame = new Frame(colorImg, depthImg, sensor.getTrajectory(), sensor.getColorIntrinsics(), &featureProcessor,frameCounter ,sensor.getTimeStamp());

			if (!initialized) {
				if (!initer) {
					cout << "Creating Initializer" << endl;
					//create initializer and set first frame 
					initialFrame = currentFrame;
					initer = new Initializer(initialFrame, Standard, map, sfMHelper);
					initialFrame->setPose(Matrix4f::Identity());
				}
				else {
					std::vector<DMatch> matches = featureProcessor.matchFeatures(initialFrame, currentFrame);

					if (matches.size() > 100) {
						cout << "Initializing" << endl;
						initialized = initer->initialize(currentFrame, matches);
					}

					if (!initialized) {
						cout << "Resetting Initializer" << endl;
						delete initialFrame;
						delete initer;
						initer = static_cast<Initializer*>(NULL);
					}
					else {
						SimpleMesh initMesh = SimpleMesh(map);
						initMesh.writeMesh(std::string("mesh_init.off"));
					}
					lastLastPose = initialFrame->getPose();
				}
				lastFrame = currentFrame;
				continue;
			}

			// Match features
			std::vector<cv::DMatch> matches = featureProcessor.matchFeatures(lastFrame, currentFrame);

			// Iterate through all matches to find existing 3D points and add references to new frame
			for (auto& match : matches) {
				MapPoint* mapPoint = lastFrame->getMapPoint(match.queryIdx);
				if (mapPoint && !lastFrame->isOutlier(match.queryIdx)) {
					// Keypoint was already matched in previous frame, so 3D position exists

					float descDist = norm(currentFrame->getDescriptor(match.trainIdx), mapPoint->getDescriptor(), NORM_L2);

					if (descDist < 0.2) {
						// Add frame as reference to mapPoint
						mapPoint->addObservation(currentFrame, match.trainIdx);
						// Add mapPoint as reference to frame
						currentFrame->addAssociatedMapPoint(match.trainIdx, mapPoint);
					}
				}
			}


			//Set initial pose based on constant speed assumption
			//Alternatively: lastFrame->getPose() * lastLastPose.inverse() * lastFrame->getPose()
			currentFrame->setPose(sfMHelper->getPoseFromConstantSpeed(map));

			// Estimate pose of currentFrame
			sfMHelper->estimatePose(currentFrame);

			
			//Matrix4f pose = Matrix4f::Identity();
			//sfMHelper->recoverPose(lastFrame, currentFrame, &matches, pose);
			//currentFrame->setPose(lastFrame->getPose() * pose);
			

			// After we set the pose for the new camera, we can triangulate points that were not recorded yet
			std::vector<DMatch> triangulateMatches;
			for (auto& match : matches) {
				MapPoint* mapPoint = lastFrame->getMapPoint(match.queryIdx);
				if (!mapPoint && !lastFrame->isOutlier(match.queryIdx)) {
					// Match does not exist, so we need to create a new MapPoint and add it to both frames
					// Triangulate new 3D point
					if (!lastFrame->isOutlier(match.queryIdx) && !currentFrame->isOutlier(match.trainIdx)) {
						//triangulate only if both points are no outliers
						triangulateMatches.push_back(match);
					}
				}
			}

			if (triangulateMatches.size() > 0) {
				std::vector<bool> mask;
				std::vector<Eigen::Vector3f> triangulatePointsPos = sfMHelper->triangulatePoints(lastFrame, currentFrame, &triangulateMatches, true, mask);

				//process results
				for (int j = 0; j < triangulatePointsPos.size(); j++) {
					if (mask[j]) {
						cv::DMatch match = triangulateMatches[j];
						// Create new MapPoint
						MapPoint* newMapPoint = new MapPoint(triangulatePointsPos[j], lastFrame, match.queryIdx);

						// Add other frame as observation
						newMapPoint->addObservation(currentFrame, match.trainIdx);

						// Add newMapPoint reference to both frames
						lastFrame->addAssociatedMapPoint(match.queryIdx, newMapPoint);
						currentFrame->addAssociatedMapPoint(match.trainIdx, newMapPoint);

						map->addMapPoint(newMapPoint);
					}
				}
			}

			// Add frame to scene
			// TODO: Select which frames become keyframes
			map->addKeyFrame(currentFrame);

			/*
			SimpleMesh iterationMesh = SimpleMesh(map);
			std::string name = "mesh_" + std::to_string(i) + ".off";
			iterationMesh.writeMesh(name);
			*/

			//create covisibility graph
			currentFrame->updateCovisibilityGraph();

			//Search points in neighbor keyframes
			sfMHelper->searchInNeighbors(currentFrame, &featureProcessor, map);

			lastLastPose = lastFrame->getPose();
			lastFrame = currentFrame;
		}
	}
	/*
	// DEBUG testing with own synthetic data
	std::vector<Point2f> p1 = std::vector<Point2f>(10);
	std::vector<Point2f> p2 = std::vector<Point2f>(10);
	cv::Mat debugIntr = cv::Mat(3, 3, CV_64FC1);
	Eigen::Matrix3f debugIntrEigen = Matrix3f::Zero();
	std::vector<cv::Point3f> gtmp3d{ {0, 0, 10},{1, 0, 10},{2, 0, 10}, {100, 0, 10},{0, 1, 10},{0, 2, 10},{0, 100, 10},{1, 1, 10},{2, 2, 10},{100, 100, 10} };
	std::vector<cv::Point3f> mp3d{ {0, 0.3, 10},{1, 1, 10},{2.8, 0, 10}, {95, 0, 10},{0, 1, 10},{0, 2, 10},{0, 100, 10},{1, 1, 10},{2, 2, 10},{100, 100, 10} };
	Matrix4f poseBetweenCameras = sfMHelper->setUpDebugCam(gtmp3d, p1, p2, debugIntr).inverse();
	cv2eigen(debugIntr, debugIntrEigen);

	std::vector<KeyPoint> kp1 = std::vector<KeyPoint>(10);
	std::vector<KeyPoint> kp2 = std::vector<KeyPoint>(10);
	for (int i = 0; i < p1.size(); i++) {
		kp1[i].pt = p1[i];
		kp2[i].pt = p2[i];
	}

	FeatureProcessor* debugfp = new FeatureProcessor();

	Frame* debugFrame1 = new Frame(cv::Mat(640, 480, CV_32FC3), cv::Mat(640, 480, CV_32FC3), Matrix4f::Identity(), debugIntrEigen, debugfp);
	Frame* debugFrame2 = new Frame(cv::Mat(640, 480, CV_32FC3), cv::Mat(640, 480, CV_32FC3), poseBetweenCameras, debugIntrEigen, debugfp);
	debugFrame2->setPose(poseBetweenCameras);
	SceneMap* debugMap = new SceneMap();
	debugFrame1->setDescriptors(cv::Mat(10, 10, CV_32FC3));
	debugFrame2->setDescriptors(cv::Mat(10, 10, CV_32FC3));
	debugFrame1->setKeypoints(kp1);
	debugFrame2->setKeypoints(kp2);
	debugMap->addKeyFrame(debugFrame1);
	debugMap->addKeyFrame(debugFrame2);
	for (int i = 0; i < mp3d.size(); i++) {
		auto& mp = mp3d[i];
		Eigen::Vector3f mpEigen = Vector3f::Zero();
		mpEigen.x() = mp.x;
		mpEigen.y() = mp.y;
		mpEigen.z() = mp.z;
		MapPoint* mp1 = new MapPoint(mpEigen, debugFrame1, (size_t)i);
		mp1->addObservation(debugFrame2, i);
		debugMap->addMapPoint(mp1);
		debugFrame1->addAssociatedMapPoint(i, mp1);
		debugFrame2->addAssociatedMapPoint(i, mp1);
	}
	if (DEBUG_TOGGLE) {
		map = debugMap;
	}
	//DEBUG END
	*/
	cout << "PoseFrame0 \n" << map->getKeyFrames()[0]->getPose() << endl;

	//after processing each frame call the GlobalBAOptimizer
	//GlobalBAOptimizer optimizer = GlobalBAOptimizer();
	GlobalBAOptimizerAngles optimizer = GlobalBAOptimizerAngles();
	optimizer.optimizeCamerasAndMapPoints(map);

	//cout << "PoseFrame0 \n" << map->getKeyFrames()[0]->getPose() << endl;
	//cout << "PoseFrame1 \n" << map->getKeyFrames()[1]->getPose() << endl;
	//Matrix4f relPose = map->getKeyFrames()[0]->getPose().inverse() * map->getKeyFrames()[1]->getPose();
	//Matrix4f gtRelPose = map->getKeyFrames()[0]->getGTPose().inverse() * map->getKeyFrames()[1]->getGTPose();
	//cout << "Relative Pose \n" << relPose << endl;
	//cout << "Relative GT Pose \n" << gtRelPose << endl;
	// print out and calculate difference between all relative poses
	for (int i = 1; i < map->getKeyFrameCount(); i++) {
		Frame* kf = map->getKeyFrames()[i];
		Frame* kf_before = map->getKeyFrames()[i - 1];
		//cout << "pose \n" << kf->getPose() << endl << "gtpose \n" << kf->getGTPose() << endl;
		Matrix4f relpose = (kf_before->getPose().inverse() * kf->getPose());
		Matrix4f relGTpose = (kf_before->getGTPose().inverse() * kf->getGTPose());
		auto diffnorm = (relpose - relGTpose).norm();
		//cout << i << " relpose \n" << relpose << i << " relGTpose \n" << relGTpose;
		cout << i << " posedifference " << diffnorm << endl;
	}
	//TODO print mappoints and differences
	// print out optimized mappoints
	// what are the GT mappoints? triangulated from GT keypoints?

	/*	cout << "Optimized MapPoints\n" << endl;
		for (int i = 0; i < debugMap->getMapPointCount(); i++) {
			cout << "MapPoint " << i << endl;
			cout << "start " << mp3d[i] << endl;
			cout << "optim " << debugMap->getMapPoints()[i]->toString() << endl;
			cout << "gt    " << gtmp3d[i] << endl;
		}
	}
*/
	if (TRAJECTORY_TOGGLE){
		std::cout << "Writing trajectory to file" << std::endl;
		std::ofstream f(fileNameTrajectory);
	       if (!f.is_open()) return false;
		for(int i=0; i < map->getKeyFrameCount(); i++){
			Frame* cur = map->getKeyFrames()[i];
			Matrix4f pose = cur->getPose().inverse();
			Matrix3f Rot = pose.block(0,0,3,3);
			//camera center
			Vector3f t = pose.block(0,3,3,1);
			Eigen::Quaternionf q(Rot);
			//std::cout << t << std::endl;
			f << setprecision(4) << fixed << cur->getTimeStamp() << " " << t.x() << " " << t.y() << " " << t.z() << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << std::endl;


		}
	}
	//TODO visualize pointcloud with cameras; points from scenemap.mappoints.worldposition; cameras from scenemap.keyframes.pose (if validpose=true)
	SimpleMesh finalMesh = SimpleMesh(map);
	finalMesh.writeMesh(std::string("mesh_final.off"));

	//calculating the reconstruction error on the replica dataset 
	if (datasetname == DatasetName::ReplicaRoom) {
		ReconstructionError reconError = ReconstructionError();
		double errorValue = reconError.computeReconstructionError(map, gtMeshPath);
		std::cout << "errorValue " << errorValue << std::endl;
	}

	if (visualizer) {
		visualizer->~Visualizer();
	}

	cv::destroyAllWindows();
	return 0;
}
