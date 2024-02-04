#include "BundleAdjustment.h"

void BundleAdjustment::run()
{

	// Load video
	std::cout << "Initialize virtual sensor..." << std::endl;
	VirtualSensor sensor;
	if (!sensor.init(datasetPath, datasetName))
	{
		std::cout << "Failed to initialize the sensor!\nCheck file path!" << std::endl;
		return;
	}

	FeatureProcessor featureProcessor;
	if (!featureProcessor.init(featureType, DISPLAY_MATCHES))
	{
		std::cout << "Failed to initialize the feature processor!" << std::endl;
		return;
	}

	bool initialized = false;
	bool hasReferenceFrame = false;

	// use new to make an object with dynamic storage duration regardless of the scope
	Frame *initialFrame = nullptr;
	Frame *lastFrame = nullptr;
	Matrix4f lastLastPose = Matrix4f::Identity();

	int frameCounter = -1;
	for (int i = 0; sensor.processNextFrame() && i < processedFrames; i++)
	{
		frameCounter++;
		cv::Mat colorImg = cv::Mat(sensor.getColorImageHeight(), sensor.getColorImageWidth(), CV_8UC4, sensor.getColorRGBX());

		if (DISPLAY_COLOR)
		{
			cv::namedWindow("Color Image", cv::WindowFlags::WINDOW_AUTOSIZE);
			if (!colorImg.data)
			{
				printf("No color image data \n");
			}
			else
			{
				cv::Mat convImg;
				cv::cvtColor(colorImg, convImg, cv::COLOR_BGRA2RGBA);
				cv::imshow("Color Image", convImg);
			}
			cv::waitKey(1);
		}

		cv::Mat depthImg = cv::Mat(sensor.getDepthImageHeight(), sensor.getDepthImageWidth(), CV_32FC1, sensor.getDepth());

		if (DISPLAY_DEPTH)
		{
			cv::namedWindow("Depth Image", cv::WindowFlags::WINDOW_AUTOSIZE);
			if (!depthImg.data)
			{
				printf("No depth image data \n");
			}
			else
			{
				cv::Mat convImg;
				depthImg.convertTo(convImg, CV_8UC1);
				convImg *= 10.0;
				cv::imshow("Depth Image", convImg);
			}
			cv::waitKey(1);
		}

		Frame *currentFrame = new Frame(colorImg, depthImg, sensor.getTrajectory(), sensor.getColorIntrinsics(), &featureProcessor, frameCounter);

		if (!initialized)
		{
			if (!hasReferenceFrame)
			{
				cout << "Setting frame" << endl;
				// create initializer and set first frame
				initialFrame = currentFrame;
				initialFrame->setPose(Matrix4f::Identity());
				initializer->setRefFrame(initialFrame);
				hasReferenceFrame = true;
			}
			else
			{
				std::vector<cv::DMatch> matches = featureProcessor.matchFeatures(initialFrame, currentFrame);

				if (matches.size() > 100)
				{
					cout << "Initializing" << endl;
					initialized = initializer->initialize(currentFrame, matches);
				}

				if (!initialized)
				{
					cout << "Resetting Initializer" << endl;
					delete initialFrame;
					hasReferenceFrame = false;
				}
				else
				{
					SimpleMesh initMesh = SimpleMesh(facesType);
					initMesh.createMesh(map);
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
		for (auto &match : matches)
		{
			MapPoint *mapPoint = lastFrame->getMapPoint(match.queryIdx);
			if (mapPoint && !lastFrame->isOutlier(match.queryIdx))
			{
				// Keypoint was already matched in previous frame, so 3D position exists
				// Add frame as reference to mapPoint
				mapPoint->addObservation(currentFrame, match.trainIdx);
				// Add mapPoint as reference to frame
				currentFrame->addAssociatedMapPoint(match.trainIdx, mapPoint);
			}
		}

		// Set initial pose based on constant speed assumption
		currentFrame->setPose(sfmHelper->getPoseFromConstantSpeed(map));

		// Estimate pose of currentFrame
		sfmHelper->estimatePose(currentFrame);

		// After we set the pose for the new camera, we can triangulate points that were not recorded yet
		for (auto &match : matches)
		{
			MapPoint *mapPoint = lastFrame->getMapPoint(match.queryIdx);
			if (!mapPoint && !lastFrame->isOutlier(match.queryIdx))
			{
				// Match does not exist, so we need to create a new MapPoint and add it to both frames
				// Triangulate new 3D point
				if (!lastFrame->isOutlier(match.queryIdx) && !currentFrame->isOutlier(match.trainIdx))
				{
					// triangulate only if both points are no outliers

					Eigen::Vector3f newPoint;
					if (sfmHelper->triangulatePoint(lastFrame, currentFrame,
													lastFrame->getKeypoint(match.queryIdx)->pt,
													currentFrame->getKeypoint(match.trainIdx)->pt, newPoint))
					{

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
			}
		}

		// Add frame to scene
		map->addKeyFrame(currentFrame);

		// create covisibility graph
		currentFrame->updateCovisibilityGraph();

		// Search points in neighbor keyframes
		sfmHelper->searchInNeighbors(currentFrame, &featureProcessor, map);

		lastLastPose = lastFrame->getPose();
		lastFrame = currentFrame;

		if (localBA)
		{
			runLocalBA();
		}
	}

	if (DEBUG_TOGGLE)
	{
		// DEBUG testing with own synthetic data
		std::vector<cv::Point2f> p1 = std::vector<cv::Point2f>(10);
		std::vector<cv::Point2f> p2 = std::vector<cv::Point2f>(10);
		cv::Mat debugIntr = cv::Mat(3, 3, CV_64FC1);
		Eigen::Matrix3f debugIntrEigen = Matrix3f::Zero();
		std::vector<cv::Point3f> gtmp3d{{0, 0, 10}, {1, 0, 10}, {2, 0, 10}, {100, 0, 10}, {0, 1, 10}, {0, 2, 10}, {0, 100, 10}, {1, 1, 10}, {2, 2, 10}, {100, 100, 10}};
		std::vector<cv::Point3f> mp3d{{0, 0.3, 10}, {1, 1, 10}, {2.8, 0, 10}, {95, 0, 10}, {0, 1, 10}, {0, 2, 10}, {0, 100, 10}, {1, 1, 10}, {2, 2, 10}, {100, 100, 10}};
		Matrix4f poseBetweenCameras = sfmHelper->setUpDebugCam(gtmp3d, p1, p2, debugIntr).inverse();
		cv2eigen(debugIntr, debugIntrEigen);

		std::vector<cv::KeyPoint> kp1 = std::vector<cv::KeyPoint>(10);
		std::vector<cv::KeyPoint> kp2 = std::vector<cv::KeyPoint>(10);
		for (int i = 0; i < p1.size(); i++)
		{
			kp1[i].pt = p1[i];
			kp2[i].pt = p2[i];
		}

		FeatureProcessor *debugfp = new FeatureProcessor();

		Frame *debugFrame1 = new Frame(cv::Mat(640, 480, CV_32FC3), cv::Mat(640, 480, CV_32FC3), Matrix4f::Identity(), debugIntrEigen, debugfp, 0);
		Frame *debugFrame2 = new Frame(cv::Mat(640, 480, CV_32FC3), cv::Mat(640, 480, CV_32FC3), poseBetweenCameras, debugIntrEigen, debugfp, 1);
		debugFrame2->setPose(poseBetweenCameras);
		SceneMap *debugMap = new SceneMap();
		debugFrame1->setDescriptors(cv::Mat(10, 10, CV_32FC3));
		debugFrame2->setDescriptors(cv::Mat(10, 10, CV_32FC3));
		debugFrame1->setKeypoints(kp1);
		debugFrame2->setKeypoints(kp2);
		debugMap->addKeyFrame(debugFrame1);
		debugMap->addKeyFrame(debugFrame2);
		for (int i = 0; i < mp3d.size(); i++)
		{
			auto &mp = mp3d[i];
			Eigen::Vector3f mpEigen = Vector3f::Zero();
			mpEigen.x() = mp.x;
			mpEigen.y() = mp.y;
			mpEigen.z() = mp.z;
			MapPoint *mp1 = new MapPoint(mpEigen, debugFrame1, (size_t)i);
			mp1->addObservation(debugFrame2, i);
			debugMap->addMapPoint(mp1);
			debugFrame1->addAssociatedMapPoint(i, mp1);
			debugFrame2->addAssociatedMapPoint(i, mp1);
		}

		map = debugMap;
	}

	if (!localBA)
	{
		optimizer->optimizeCamerasAndMapPoints(map);
	}

	// print out and calculate difference between all relative poses
	for (int i = 1; i < map->getKeyFrameCount(); i++)
	{
		Frame *kf = map->getKeyFrames()[i];
		Frame *kf_before = map->getKeyFrames()[i - 1];
		// cout << "pose \n" << kf->getPose() << endl << "gtpose \n" << kf->getGTPose() << endl;
		Matrix4f relpose = (kf_before->getPose().inverse() * kf->getPose());
		Matrix4f relGTpose = (kf_before->getGTPose().inverse() * kf->getGTPose());
		auto diffnorm = (relpose - relGTpose).norm();
		// cout << i << " relpose \n" << relpose << i << " relGTpose \n" << relGTpose;
		cout << i << " posedifference " << diffnorm << endl;
	}

	mesh->createMesh(map);
	mesh->writeMesh(outputPath);

	cv::destroyAllWindows();
}

void BundleAdjustment::runLocalBA()
{
	// create a scenemap with only the last 5 frames
	SceneMap *localMap = new SceneMap();
	for (int i = map->getKeyFrameCount() - 5; i < map->getKeyFrameCount(); i++)
	{
		localMap->addKeyFrame(map->getKeyFrames()[i]);
	}
	// also get the associated map points put dont add duplicates
	std::vector<MapPoint *> localMapPoints;
	for (int i = 0; i < localMap->getKeyFrameCount(); i++)
	{
		Frame *kf = localMap->getKeyFrames()[i];
		for (int j = 0; j < kf->getMapPoints().size(); j++)
		{
			MapPoint *mp = kf->getMapPoints()[j];
			if (std::find(localMapPoints.begin(), localMapPoints.end(), mp) == localMapPoints.end())
			{
				localMapPoints.push_back(mp);
			}
		}
	}
	// add mappoints to local map
	for (int i = 0; i < localMapPoints.size(); i++)
	{
		localMap->addMapPoint(localMapPoints[i]);
	}

	// optimize the local map
	optimizer->optimizeCamerasAndMapPoints(localMap);

	// update the global map with the optimized local map
	for (int i = 0; i < localMap->getKeyFrameCount(); i++)
	{
		Frame *kf = localMap->getKeyFrames()[i];
		map->addKeyFrame(kf);
	}

	// update the map points in the global map with the optimized local map points and dont add duplicates
	for (int i = 0; i < localMapPoints.size(); i++)
	{
		MapPoint *mp = localMapPoints[i];
		map->eraseMapPoint(mp);
	}
}