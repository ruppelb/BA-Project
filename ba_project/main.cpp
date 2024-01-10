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

#define DISPLAY_COLOR 0
#define DISPLAY_DEPTH 0
#define DISPLAY_FEATURES 0

using namespace std;

int main() {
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

	bool initialized = false;
	//use new to make an object with dynamic storage duration regardless of the scope
	Frame* initialFrame = nullptr;
	Frame* lastFrame = nullptr;

	// the current map where all processed Keyframes and MapPoints should be stored
	SceneMap* map = new SceneMap();
	Initializer* initer = static_cast<Initializer*>(NULL);

	SfMHelper *sfMHelper = new SfMHelper();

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
			if (!initer){
				cout << "Creating Initializer" << endl;
				//create initializer and set first frame 
				initialFrame = currentFrame;
				initer = new Initializer(initialFrame, Standard, map);
				initialFrame->setPose(Matrix4f::Identity());
			}
			else {
				std::vector<DMatch> matches = featureProcessor.matchFeatures(initialFrame, currentFrame);
				
				if (matches.size() > 100) {
					cout << "Initializing" << endl;
					initialized = initer->initialize(currentFrame, matches);
				}
				else {
					cout << "Resetting Initializer" << endl;
					delete initialFrame;
					delete initer;
					initer = static_cast<Initializer*>(NULL);
				}
			}
			continue;
		}

        // Detect features
        featureProcessor.detectFeatures(currentFrame);

        // Match features
        std::vector<cv::DMatch> matches = featureProcessor.matchFeatures(lastFrame, currentFrame);

        // Iterate through all matches to find existing 3D points and add references to new frame
        for(auto& match : matches){
            MapPoint *mapPoint = lastFrame->getMapPoint(match.queryIdx);
            if(mapPoint){
                // Keypoint was already matched in previous frame, so 3D position exists
                // Add frame as reference to mapPoint
                mapPoint->addObservation(currentFrame, match.trainIdx);
                // Add mapPoint as reference to frame
                currentFrame->addAssociatedMapPoint(match.trainIdx, mapPoint);
            }
        }

        // Estimate pose of currentFrame
        cv::Mat cameraMatrix = currentFrame->getPoseAsCVMat();
        std::vector<cv::Point3f> objectPoints;
        std::vector<cv::Point2f> imagePoints;

        for(auto& mapPoint : currentFrame->getMapPoints()){
            if(mapPoint){
                Eigen::Vector3f objectPointEigen = mapPoint->getPosition();
                cv::Point3f objectPointCV(objectPointEigen.x(), objectPointEigen.y(), objectPointEigen.z());
                objectPoints.push_back(objectPointCV);

                Eigen::Vector2f imagePointEigen = mapPoint->getCorresponding2DKeyPointPositon(currentFrame);
                cv::Point2f imagePointCV(imagePointEigen.x(), imagePointEigen.y());
                imagePoints.push_back(imagePointCV);
            }
        }

        Eigen::Matrix4f pose = sfMHelper->estimatePose(objectPoints,
                                imagePoints,
                                cameraMatrix);

        currentFrame->setPose(pose);

        // After we set the pose for the new camera, we can triangulate points that were not recorded yet
        for(auto& match : matches){
            MapPoint *mapPoint = lastFrame->getMapPoint(match.queryIdx);
            if(!mapPoint){
                // Match does not exist, so we need to create a new MapPoint and add it to both frames
                // Triangulate new 3D point
                Eigen::Vector3f newPoint = sfMHelper->triangulatePoint(sfMHelper->getCVProjectionMatrix(lastFrame),
                                                                       sfMHelper->getCVProjectionMatrix(currentFrame),
                                                                          lastFrame->getKeypoint(match.queryIdx)->pt,
                                                                          currentFrame->getKeypoint(match.trainIdx)->pt);

                // Create new MapPoint
                MapPoint *newMapPoint = new MapPoint(newPoint, lastFrame, match.queryIdx);

                // Add other frame as observation
                newMapPoint->addObservation(currentFrame, match.trainIdx);

                // Add newMapPoint reference to both frames
                lastFrame->addAssociatedMapPoint(match.queryIdx, newMapPoint);
                currentFrame->addAssociatedMapPoint(match.trainIdx, newMapPoint);

				map->addMapPoint(newMapPoint);
            }
        }

        // Add frame to scene
        // TODO: Select which frames become keyframes
        map->addKeyFrame(currentFrame);

        lastFrame = currentFrame;
		i++;
	}
	//after processing each frame call the GlobalBAOptimizer
	GlobalBAOptimizer optimizer = GlobalBAOptimizer();
	optimizer.optimizeCamerasAndMapPoints(*map);

	//TODO visualize pointcloud with cameras; points from scenemap.mappoints.worldposition; cameras from scenemap.keyframes.pose (if validpose=true)

	cv::destroyAllWindows();
	return 0;
}