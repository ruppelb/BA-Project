#include "BundleAdjustment.h"
#include "../visualization/Visualizer.h"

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

	Visualizer *visualizer;

	if (displayPointCloud)
	{
		visualizer = new Visualizer(map);
	}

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

		Frame* currentFrame = new Frame(colorImg, depthImg, sensor.getTrajectory(), sensor.getColorIntrinsics(), &featureProcessor,frameCounter ,sensor.getTimeStamp());
		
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

				float descDist = norm(currentFrame->getDescriptor(match.trainIdx), mapPoint->getDescriptor(), cv::NORM_L2);

				if (descDist < 0.2)
				{
					// Add frame as reference to mapPoint
					mapPoint->addObservation(currentFrame, match.trainIdx);
					// Add mapPoint as reference to frame
					currentFrame->addAssociatedMapPoint(match.trainIdx, mapPoint);
				}
			}
		}

		// Set initial pose based on constant speed assumption
		// Alternatively: lastFrame->getPose() * lastLastPose.inverse() * lastFrame->getPose()
		currentFrame->setPose(sfmHelper->getPoseFromConstantSpeed(map));

		// Estimate pose of currentFrame
		sfmHelper->estimatePose(currentFrame);

		// After we set the pose for the new camera, we can triangulate points that were not recorded yet
		std::vector<cv::DMatch> triangulateMatches;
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
					triangulateMatches.push_back(match);
				}
			}
		}

		if (triangulateMatches.size() > 0)
		{
			std::vector<bool> mask;
			std::vector<Eigen::Vector3f> triangulatePointsPos = sfmHelper->triangulatePoints(lastFrame, currentFrame, &triangulateMatches, true, mask);

			// process results
			for (int j = 0; j < triangulatePointsPos.size(); j++)
			{
				if (mask[j])
				{
					cv::DMatch match = triangulateMatches[j];
					// Create new MapPoint
					MapPoint *newMapPoint = new MapPoint(triangulatePointsPos[j], lastFrame, match.queryIdx);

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

		// create covisibility graph
		currentFrame->updateCovisibilityGraph();

		// Search points in neighbor keyframes
		sfmHelper->searchInNeighbors(currentFrame, &featureProcessor, map);

		if(localBA && map->getKeyFrameCount() % 10 == 0)
		{
			std::cout << "Running local optimizer" << std::endl;
			runLocalBA();
		}

		lastLastPose = lastFrame->getPose();
		lastFrame = currentFrame;
	}

	cout << "PoseFrame0 \n"
		 << map->getKeyFrames()[0]->getPose() << endl;

	// after processing each frame call the GlobalBAOptimizer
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

	if (trajectory)
	{
		std::cout << "Writing trajectory to file" << std::endl;
		std::ofstream f(outputPath + "_estimatedPoses.txt");
		if (!f.is_open())
			return;
		for (int i = 0; i < map->getKeyFrameCount(); i++)
		{
			Frame *cur = map->getKeyFrames()[i];
			Matrix4f pose = cur->getPose().inverse();
			Matrix3f Rot = pose.block(0, 0, 3, 3);
			// camera center
			Vector3f t = pose.block(0, 3, 3, 1);
			Eigen::Quaternionf q(Rot);
			// std::cout << t << std::endl;
			f << setprecision(4) << fixed << cur->getTimeStamp() << " " << t.x() << " " << t.y() << " " << t.z() << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << std::endl;
		}
	}

	mesh->createMesh(map);
	mesh->writeMesh(outputPath);

	if (visualizer)
	{
		delete visualizer;
	}

	cv::destroyAllWindows();
}

void BundleAdjustment::runLocalBA()
{
	// create a scenemap with only the last 10 frames
	SceneMap *localMap = new SceneMap();
	for (int i = map->getKeyFrameCount() - 10; i < map->getKeyFrameCount(); i++)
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

	delete localMap;
}