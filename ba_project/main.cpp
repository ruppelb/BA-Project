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

#define DISPLAY_COLOR 0
#define DISPLAY_DEPTH 0
#define DISPLAY_FEATURES 0

using namespace std;

int reconstructRoom() {
	std::string filenameIn = std::string("../../Data/rgbd_dataset_freiburg1_xyz/");
	std::string filenameBaseOut = std::string("mesh_");

	// Load video
	std::cout << "Initialize virtual sensor..." << std::endl;
	VirtualSensor sensor;
	if (!sensor.init(filenameIn)) {
		std::cout << "Failed to initialize the sensor!\nCheck file path!" << std::endl;
		return -1;
	}

	FeatureProcessor featureProcessor;
	if (!featureProcessor.init(SURF, DISPLAY_FEATURES)) {
		std::cout << "Failed to initialize the feature processor!" << std::endl;
		return -1;
	}

	// We store a first frame as a reference frame. All next frames are tracked relatively to the first frame.
	sensor.processNextFrame();
	PointCloud target{ sensor.getDepth(), sensor.getDepthIntrinsics(), sensor.getDepthExtrinsics(), sensor.getDepthImageWidth(), sensor.getDepthImageHeight() };

	// We store the estimated camera poses.
	std::vector<Matrix4f> estimatedPoses;
	Matrix4f currentCameraToWorld = Matrix4f::Identity();
	estimatedPoses.push_back(currentCameraToWorld.inverse());

	bool initialized = false;
	bool firstInit = true;
	//store initial frame and the next one
	cv::Mat initColor = cv::Mat(sensor.getColorImageHeight(), sensor.getColorImageWidth(), CV_8UC4, sensor.getColorRGBX());
	cv::Mat initDepth = cv::Mat(sensor.getDepthImageHeight(), sensor.getDepthImageWidth(), CV_32FC1, sensor.getDepth());

	//use new to make an object with dynamic storage duration regardless of the scope
	Frame* initialFrame = new Frame(initColor, initDepth,sensor.getTrajectory(),sensor.getColorIntrinsics(),&featureProcessor);
	initialFrame->setPose(Matrix4f::Identity());

	Frame* lastFrame = nullptr;

	// the current map where all processed Keyframes and MapPoints should be stored
	SceneMap map;
	Initializer initer = Initializer(initialFrame,GTDepth,&map);

	int i = 0;
	while (sensor.processNextFrame() && i < 10) {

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
			cv::waitKey(1);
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
			cv::waitKey(1);
		}

		Frame* currentFrame = new Frame(colorImg,depthImg, sensor.getTrajectory(), sensor.getColorIntrinsics(),&featureProcessor);

		if (!initialized) {
			if (!firstInit){
				//set first frame again
				initialFrame = currentFrame;
			}
			else {
				std::vector<DMatch> matches = featureProcessor.matchFeatures(initialFrame, currentFrame);
				
				if (matches.size() > 100) {
                    initialized = initer.initialize(initialFrame, currentFrame, &map, &matches);
				}
				else {
					delete initialFrame;
					firstInit = false;
				}
			}
			continue;
		}
		
		//vector<DMatch> matches = featureProcessor.matchFeatures(initialFrame, currentFrame);

				// TODO tracking loop; const speed assumption, ...
		currentFrame->getPose();

		// TEMP add dummy values for optimizer testing; TODO need better values for optimizer test
		/*
		Matrix4f testpose = Matrix4f::Identity();
		testpose.block<3, 1>(0, 3) = Vector3f((float)i, i + 5.f, i - 3.f);
		AngleAxisf a = AngleAxisf(0.25f, Vector3f(1.f, 0.f, 0.f));
		testpose.block<3, 3>(0, 0) = a.toRotationMatrix();*/
		Vector3f test = (currentFrame->getGTPose() * Vector3f(0.f, 0.f, 5.f).homogeneous()).hnormalized();

		MapPoint* testMapPoint = new MapPoint(test, currentFrame,0);

		currentFrame->setPose(currentFrame->getGTPose());
		//currentFrame->setMapPoints(std::vector<MapPoint*> {testMapPoint});
		currentFrame->addAssociatedMapPoint(0, testMapPoint);
		//std::vector<KeyPoint> kpts {KeyPoint(i, i, 1.f)};
		//currentFrame->setKeypoints(kpts);

		// add currentFrame and corresponding 3DFeature-MapPoint to the SceneMap
		//currentFrame.setKeypoints(std::vector<KeyPoint> {KeyPoint()});
		map.addKeyFrame(currentFrame);
		map.addMapPoint(testMapPoint);
		//std::cout << (map.getKeyFrames()[0])->getPose().getTranslation() << std::endl;
		//std::cout << (map.getKeyFrames()[0])->getMapPoints()[0]->m_worldPosition << std::endl;
		//std::cout << ((map.getKeyFrames()[0])->getKeypoints()[0].pt) << std::endl;

		i++;
	}
	//after processing each frame call the GlobalBAOptimizer
	GlobalBAOptimizer optimizer = GlobalBAOptimizer();
	optimizer.optimizeCamerasAndMapPoints(map);

	//TODO visualize pointcloud with cameras; points from scenemap.mappoints.worldposition; cameras from scenemap.keyframes.pose (if validpose=true)

	cv::destroyAllWindows();
	return 0;
}

int main() {
	int result = 0;
	result += reconstructRoom();

	return result;
}