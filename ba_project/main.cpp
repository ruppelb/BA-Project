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
	//store initial frame and the next one
	cv::Mat initColor = cv::Mat(sensor.getColorImageHeight(), sensor.getColorImageWidth(), CV_8UC4, sensor.getColorRGBX());
	cv::Mat initDepth = cv::Mat(sensor.getDepthImageHeight(), sensor.getDepthImageWidth(), CV_32FC1, sensor.getDepth());

	//use new to make an object with dynamic storage duration regardless of the scope
	Frame* initialFrame = new Frame(initColor, initDepth,sensor.getTrajectory(),sensor.getColorIntrinsics());
	initialFrame->setPose(Matrix4f::Identity());

	featureProcessor.detectFeatures(initialFrame);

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
		Frame* currentFrame = new Frame(colorImg,depthImg, sensor.getTrajectory(), sensor.getColorIntrinsics());

		featureProcessor.detectFeatures(currentFrame);

		std::vector<DMatch> matches = featureProcessor.matchFeatures(initialFrame, currentFrame);
		
		if (!initialized) {
			initialized = initer.initialize(currentFrame,matches);
			continue;
		}
		//featureProcessor.matchFeatures(&initialFrame, &currentFrame);
		
		// TODO tracking loop; const speed assumption, ...
		currentFrame->getPose();
		
		// add currentFrame and corresponding 3DFeature-MapPoint to the SceneMap
		//map.addKeyFrameAndMapPoints(currentFrame);

		i++;
	}
	//after processing each frame call the GlobalBAOptimizer
	GlobalBAOptimizer optimizer = GlobalBAOptimizer();
	//optimizer.optimizeCamerasAndMapPoints(map);

	cv::destroyAllWindows();
	return 0;
}

int main() {
	int result = 0;
	result += reconstructRoom();

	return result;
}
