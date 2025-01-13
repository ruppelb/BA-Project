#include "BundleAdjustment.h"

using namespace std;
using namespace cv;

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
		visualizer = new Visualizer(outputPath,map,sensor.getColorIntrinsics());
		while (!visualizer->isInitialized()) {};
	}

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
			cv::waitKey();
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
			cv::waitKey();
		}
		std::shared_ptr<Frame>currentFrame = std::make_shared<Frame>(colorImg, depthImg, sensor.getTrajectory(), sensor.getColorIntrinsics(), &featureProcessor, frameCounter, sensor.getTimeStamp());
		currentFrame->init();
		
		if (!initialized)
		{
			if (!hasReferenceFrame)
			{
				//cout << "Setting frame" << endl;
				// create initializer and set first frame
				initialFrame = currentFrame;
				initialFrame->setPose(Matrix4f::Identity());
				initializer->setRefFrame(initialFrame);
				hasReferenceFrame = true;
				frameCounter = 0;
			}
			else
			{
				std::vector<cv::DMatch> matches = featureProcessor.matchFeatures(initialFrame, currentFrame);

				if (matches.size() > 100)
				{
					//cout << "Initializing" << endl;
					initialized = initializer->initialize(currentFrame, matches);
				}

				if (!initialized)
				{
					//cout << "Resetting Initializer" << endl;
					hasReferenceFrame = false;
					frameCounter = -1;
				}
				else
				{
					cout << "-------------------------   Initialized at frame " << i << "    -------------------------" << endl;
					/*
					SimpleMesh initMesh = SimpleMesh(facesType);
					initMesh.createMesh(map);
					initMesh.writeMesh(std::string("mesh_init.off"));*/
				}
				lastLastPose = initialFrame->getPose();
			}
			lastFrame = currentFrame;
			continue;
		}


		associatedPoints = 0;

		// Match features
		std::vector<DMatch> matches = featureProcessor.matchFeatures(lastFrame, currentFrame);

		if(!trackMotionModel(currentFrame,lastFrame,&matches)){
			//if too few associations, try again directly with 2D-2D correspondences
			if (!trackLastFrame(currentFrame, lastFrame, &matches)) {
				//Abort tracking frame (only if no GT trajectory)
				if (sfmHelper->getPoseEstimationType() != GT) {
					//TODO: optionally perform relocalisation

					//TODO: analyze why tracking fails sometimes
					//3 possible points of failure:
					//1. parameters in feature extractor (too few keypoints extracted / too few matches generated / too high robustness requirements)
					//2. triangulation and neighbor search procedures generate and associate too few points -> Need to further refine, extend for projective association
					//3. point association procedure for new frames associates too few points -> Need to further refine, especially lastFrameTracking procedure

					cout << "-------------------------       Tracking failed        -------------------------" << endl;
					break;
				}
			}
		}

		//udate local map data
		sfmHelper->updateReferences(currentFrame);

		//with first motion estimate, try associating more points from local map with frame
		int associatedFromLocalMap = sfmHelper->associateLocalMapPoints(currentFrame);
		cout << "Associated from local map: " << associatedFromLocalMap << endl;

		float associatedRatio = (associatedPoints + associatedFromLocalMap) / (float)currentFrame->getKeypointCount();
		cout << "Ratio associated: " << associatedRatio << endl;
		cout << "Associated #: " << associatedPoints + associatedFromLocalMap << endl;

		//refine motion estimate
		sfmHelper->estimatePose(currentFrame, lastFrame, &matches);

		//only update statistics here and keep outlier (in case frame gets keyframe, we want to let BA decide if they are really outliers)
		for (int j = 0; j < currentFrame->getKeypointCount(); j++)
		{
			std::shared_ptr<MapPoint> point = currentFrame->getMapPoint(j);
			if (point && !currentFrame->isOutlier(j)) {
				point->increaseFound();
			}
		}

		//TODO: Need to change way how we determine good keyframes (maybe similar to the way orbframe does it)
		if (sfmHelper->needKeyframe(currentFrame))
		{
			cout << "------------------------       Inserted Keyframe       ------------------------" << endl;

			//add observations to mappoints
			for (int j = 0; j < currentFrame->getMapPoints().size(); j++) {
				std::shared_ptr<MapPoint> point = currentFrame->getMapPoint(j);

				if (point) {
					if (!point->isInvalid()) {
						point->addObservation(currentFrame, j);
					}
				}
			}

			// Add frame to scene
			map->addKeyFrame(currentFrame);

			// create covisibility graph
			currentFrame->updateCovisibilityGraph();

			//Cull points with few observations
			//sfmHelper->cullRecentMapPoints(currentFrame);

			// Search points in neighbor keyframes
			sfmHelper->searchInNeighbors(currentFrame, &featureProcessor,20);

			if (localBA)
			{
				localOptimizer->setNbOfIterations(2);
				localOptimizer->setNbOfMaxItPerBA(10);
				localOptimizer->optimizeCamerasAndMapPoints(map, currentFrame,true);
			}
			else
			{
				if (sfmHelper->getPoseEstimationType() != GT) {
					optimizer->setNbOfIterations(2);
					optimizer->setNbOfMaxItPerBA(10);
					optimizer->optimizeCamerasAndMapPoints(map, true, frameCounter);

				}else {

					MapOnlyBAOptimizerAngles optimizerMap = MapOnlyBAOptimizerAngles();
					optimizerMap.setNbOfIterations(3);
					optimizerMap.setNbOfMaxItPerBA(100);
					optimizerMap.optimizeMapPoints(map, true, frameCounter);
				}
			}

			if (cullFrames)
			{
				sfmHelper->cullRedundantKeyframes(currentFrame);
			}

			//TODO: Finish pose graph optimization
			//sfmHelper->optimizePoseGraph(&featureProcessor);
		}
		else {
			//dissasociate outlier mappoints, so they do not get associated with next frame
			for (int j = 0; j < currentFrame->getKeypointCount(); j++)
			{
				if (currentFrame->isOutlier(j))
				{

					if (currentFrame->getMapPoint(j))
						currentFrame->eraseAssociatedMapPoint(j);

					//mark keypoint as inlier again, so further points can be associated
					currentFrame->setInlier(j);
				}
			}
		}

		lastLastPose = lastFrame->getPose();
		if (!lastFrame->isKeyFrame()) {
			lastFrame->erase();
		}
		lastFrame = currentFrame;
	}

	/*
	cout << "PoseFrame0 \n"
		 << map->getKeyFrames()[0]->getPose() << endl;
	*/

	// after processing each frame call the GlobalBAOptimizer
	optimizer->setNbOfIterations(3);
	optimizer->setNbOfMaxItPerBA(100);
	optimizer->optimizeCamerasAndMapPoints(map, true, frameCounter);

	//erase all remaining outliers
	sfmHelper->eraseOutlier(0);

	/*
	// print out and calculate difference between all relative poses
	for (int i = 1; i < map->getKeyFrameCount(); i++)
	{
		std::shared_ptr<Frame>kf = map->getKeyFrames()[i];
		std::shared_ptr<Frame>kf_before = map->getKeyFrames()[i - 1];
		// cout << "pose \n" << kf->getPose() << endl << "gtpose \n" << kf->getGTPose() << endl;
		Matrix4f relpose = (kf_before->getPose().inverse() * kf->getPose());
		Matrix4f relGTpose = (kf_before->getGTPose().inverse() * kf->getGTPose());
		auto diffnorm = (relpose - relGTpose).norm();
		// cout << i << " relpose \n" << relpose << i << " relGTpose \n" << relGTpose;
		cout << i << " posedifference " << diffnorm << endl;
	}*/

	if (trajectory)
	{
		std::cout << "Writing trajectory to file" << std::endl;
		std::ofstream f(outputPath + "_estimatedPoses.txt");
		if (f.is_open()) {
			std::vector<std::shared_ptr<Frame>> frames = map->getKeyFrames();
			for (int i = 0; i < map->getKeyFrameCount(); i++)
			{
				std::shared_ptr<Frame> cur = frames[i];
				Matrix4f pose = cur->getPose();
				Matrix3f Rot = pose.block(0, 0, 3, 3);
				// camera center
				Vector3f t = pose.block(0, 3, 3, 1);
				Eigen::Quaternionf q(Rot);
				// std::cout << t << std::endl;
				f << setprecision(4) << fixed << cur->getTimeStamp() << " " << t.x() << " " << t.y() << " " << t.z() << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << std::endl;
			}
			f.close();
		}
	}

	std::cout << "Creating mesh" << std::endl;
	mesh->createMesh(map);
	std::cout << "Writing mesh to file: " << outputPath << std::endl;
	mesh->writeMesh(outputPath + "_mesh.off");

	if (displayPointCloud)
	{
		delete visualizer;
	}

	std::cout << "Destroying windows" << std::endl;
	cv::destroyAllWindows();
}

bool BundleAdjustment::trackMotionModel(std::shared_ptr<Frame> currentFrame, std::shared_ptr<Frame> lastFrame, std::vector<cv::DMatch>* matches)
{
	// Set initial pose based on constant speed assumption
	currentFrame->setPose(lastFrame->getPose() * lastLastPose.inverse() * lastFrame->getPose());

	//Associate initial points by projecting points found in previous frame
	associatedPoints = sfmHelper->associateLastFramePointsProjective(currentFrame, lastFrame);
	cout << "Associated from last frame (Projective): " << associatedPoints << endl;


	if (associatedPoints < 20) {
		return false;
	}

	//try optimizing pose
	// Estimate pose of currentFrame
	sfmHelper->estimatePose(currentFrame, lastFrame, matches);

	//erase mappoint associations for outliers
	for (int j = 0; j < currentFrame->getKeypointCount(); j++)
	{
		if (currentFrame->isOutlier(j))
		{

			if (currentFrame->getMapPoint(j)) {
				currentFrame->eraseAssociatedMapPoint(j);
				associatedPoints--;
			}

			//mark keypoint as inlier again, so further points can be associated
			currentFrame->setInlier(j);
		}
	}
		
	return associatedPoints>=10;
}

bool BundleAdjustment::trackLastFrame(std::shared_ptr<Frame> currentFrame, std::shared_ptr<Frame> lastFrame, std::vector<cv::DMatch>* matches)
{
	//reset previously associated points (assume we had a bad motion estimate, so data is possibly wrong)
	associatedPoints = 0;
	currentFrame->setMapPoints(std::vector<std::shared_ptr<MapPoint>>(currentFrame->getKeypointCount(), nullptr));

	//use last frames pose instead
	currentFrame->setPose(lastFrame->getPose());

	associatedPoints = sfmHelper->associateLastFramePoints2D2D(currentFrame, lastFrame, matches);
	cout << "Associated from last frame (2D2D): " << associatedPoints << endl;


	if (associatedPoints < 10) {
		return false;
	}

	// Estimate pose of currentFrame
	sfmHelper->estimatePose(currentFrame, lastFrame, matches);

	//erase mappoint associations for outliers
	for (int j = 0; j < currentFrame->getKeypointCount(); j++)
	{
		if (currentFrame->isOutlier(j))
		{

			if (currentFrame->getMapPoint(j)) {
				currentFrame->eraseAssociatedMapPoint(j);
				associatedPoints--;
			}
				

			//mark keypoint as inlier again, so further points can be associated
			currentFrame->setInlier(j);
		}
	}


	return associatedPoints >= 10;
}
