#include "Visualizer.h"

Visualizer::Visualizer(std::string outputFilePath, SceneMap *map, Matrix3f intrinsics)
	: m_map(map), m_stop(false), m_outputFilePath(outputFilePath), m_initialIntr(intrinsics)
{
	// start thread
	// visualizer->processEvents()
	m_visualizationThread = new std::thread(&Visualizer::processEvents, this);
}

Visualizer::~Visualizer()
{
	m_stop = true;
	m_visualizationThread->join();
}

bool Visualizer::isInitialized()
{
	return m_initialized;
}

void Visualizer::processEvents()
{
	m_viewer = pcl::visualization::PCLVisualizer::Ptr(new pcl::visualization::PCLVisualizer("3D Viewer"));
	m_viewer->setBackgroundColor(0.02, 0.02, 0.02);
	m_viewer->addCoordinateSystem(0.25);
	//m_viewer->setCameraClipDistances(0.001, 1.0);
	//m_viewer->initCameraParameters();
	m_viewer->setCameraParameters(m_initialIntr, Matrix4f::Identity());
	m_viewer->setCameraPosition(0.0, -0.25, -1.25, 0.0, -1., 0);
	m_viewer->registerKeyboardCallback(&Visualizer::keyboardEvent,*this);

	inlierCloud = pcl::PointCloud<pcl::PointXYZRGB>::Ptr(new pcl::PointCloud<pcl::PointXYZRGB>);
	outlierCloud = pcl::PointCloud<pcl::PointXYZ>::Ptr(new pcl::PointCloud<pcl::PointXYZ>);
	inlierNormalCloud = pcl::PointCloud<pcl::Normal>::Ptr(new pcl::PointCloud<pcl::Normal>);
	m_initialized = true;

	while (!m_viewer->wasStopped() && !m_stop)
	{
		m_viewer->spinOnce(100);
		onRender();
		std::this_thread::sleep_for(100ms);
	}

	cout << "Writing pcl cloud to file..." << endl;

	if (m_displayOutliers)
	{

		for (int i = 0; i < outlierCloud->size(); i++)
		{
			inlierCloud->push_back(pcl::PointXYZRGB(outlierCloud->points[i].x, outlierCloud->points[i].y, outlierCloud->points[i].z, 255, 0, 0));
		}
		pcl::io::savePLYFile((m_outputFilePath + std::string("_PCL_cloud_final_with_outliers.ply")), *inlierCloud);
	}
	else
	{
		pcl::io::savePLYFile((m_outputFilePath + std::string("_PCL_cloud_final.ply")), *inlierCloud);
	}
}

void Visualizer::onRender()
{
	if (!m_viewer->wasStopped())
	{
		// delete old data
		m_viewer->removePointCloud("inliers");
		m_viewer->removePointCloud("outliers");
		m_viewer->removePointCloud("inlierNormals");
		m_viewer->removeAllShapes();

		// gather data from sceneMap
		vector<std::shared_ptr<MapPoint>> map_points = m_map->getMapPoints();

		// clear inlier and outlier clouds
		inlierCloud->clear();
		outlierCloud->clear();
		inlierNormalCloud->clear();

		if (map_points.size() > 0)
		{
			// add mappoints
			for (int idx = 0; idx < map_points.size(); ++idx)
			{
				if (map_points[idx]) {
					Vector3f position = map_points[idx]->getPosition();
					Vector3f viewNormal = map_points[idx]->getViewingDirection() * -1.;
					// go through map of all observing frames for the map point and check if they are outliers
					bool isOutlier = false;
					for (auto& pair : (map_points[idx]->getObservingKeyframes())) {
						std::shared_ptr<Frame> frame = pair.first;
						size_t indexInFrame = pair.second;
						if (frame->isOutlier(indexInFrame))
						{
							isOutlier = true;
							break;
						}
					}

					// check if outlier and positions for x, y, z smaller than 1
					if (!isOutlier)
					{
						// get color from reference frame
						Vector4uc color = map_points[idx]->getReferenceColor();

						inlierCloud->push_back(pcl::PointXYZRGB(position.x(), position.y(), position.z(), color.x(), color.y(), color.z()));
						inlierNormalCloud->push_back(pcl::Normal(viewNormal.x(), viewNormal.y(), viewNormal.z()));
					}
					else
					{
						outlierCloud->push_back(pcl::PointXYZ(position.x(), position.y(), position.z()));
					}
				}
			}

			pcl::visualization::PointCloudColorHandlerRGBField<pcl::PointXYZRGB> rgb(inlierCloud);
			m_viewer->addPointCloud<pcl::PointXYZRGB>(inlierCloud, rgb, "inliers");
			m_viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 3, "inliers");

			if (m_displayViewingNormals)
			{
				m_viewer->addPointCloudNormals<pcl::PointXYZRGB, pcl::Normal>(inlierCloud, inlierNormalCloud, 1, 0.007, "inlierNormals");
			}

			if (m_displayOutliers)
			{
				pcl::visualization::PointCloudColorHandlerCustom<pcl::PointXYZ> singleColor(outlierCloud, 255, 0, 0);
				m_viewer->addPointCloud<pcl::PointXYZ>(outlierCloud, singleColor, "outliers");
				m_viewer->setPointCloudRenderingProperties(pcl::visualization::PCL_VISUALIZER_POINT_SIZE, 1, "outliers");
			}
		}

		// add cameras
		vector<std::shared_ptr<Frame>> keyFrames = m_map->getKeyFrames();

		if (keyFrames.size() > 0)
		{
			Matrix4f worldPose = keyFrames[0]->getGTPose().inverse();

			//approx scale
			float ourDist = ((keyFrames[0]->getPose() * Vector3f::Zero().homogeneous()).hnormalized() - (keyFrames[1]->getPose() * Vector3f::Zero().homogeneous()).hnormalized()).norm();
			float gtDist = ((keyFrames[0]->getGTPose() * Vector3f::Zero().homogeneous()).hnormalized() - (keyFrames[1]->getGTPose() * Vector3f::Zero().homogeneous()).hnormalized()).norm();
			float ratio = ourDist / gtDist;

			int maxInd = keyFrames.back()->getKeyframeID();

			if (m_keyframeView) {

				//in this function pcl computes the up and forward vectors, but assumes up to be +y direction, but we have -y as up in opencv, so swap
				m_viewer->setCameraParameters(keyFrames.back()->getIntrinsics(), keyFrames.back()->getPose() * swapY);
			}
			else {
				for (int i = 0; i < keyFrames.size(); i++)
				{
					Matrix4f pose = keyFrames[i]->getPose();

					Vector3f pos = (pose * Vector3f::Zero().homogeneous()).hnormalized();
					Vector3f forward = (pose * Vector4f(0.0, 0.0, 0.025, 1.0)).hnormalized();
					pcl::PointXYZ posPCL = pcl::PointXYZ(pos.x(), pos.y(), pos.z());
					pcl::PointXYZ forwardPCL = pcl::PointXYZ(forward.x(), forward.y(), forward.z());
					std::string id = std::to_string(keyFrames[i]->getKeyframeID());
					double color = max((double)keyFrames[i]->getKeyframeID() / (double)maxInd, 0.2);
					//m_viewer->addArrow(forwardPCL, posPCL, 0.0, color, 0.0, false, id);
					m_viewer->addLine(forwardPCL, posPCL, 0.0, color, 0.0, id);
					m_viewer->addSphere(posPCL, 0.005, 0.0, color, 0.0, (id+"s"));
					//m_viewer->addCube(posPCL.x - 0.005, posPCL.x + 0.005, posPCL.y - 0.005, posPCL.y + 0.005, posPCL.z - 0.005, posPCL.z + 0.005, 0.0, color, 0.0, (id + "c"));

					Matrix4f poseGT = worldPose * keyFrames[i]->getGTPose();
					Vector3f posGT = ratio * (poseGT * Vector3f::Zero().homogeneous()).hnormalized();
					Vector3f forwardGT = ratio * (poseGT * Vector4f(0.0, 0.0, 0.025 * 1 / ratio, 1.0)).hnormalized();
					pcl::PointXYZ posPCLGT = pcl::PointXYZ(posGT.x(), posGT.y(), posGT.z());
					pcl::PointXYZ forwardPCLGT = pcl::PointXYZ(forwardGT.x(), forwardGT.y(), forwardGT.z());
					std::string idGT = std::to_string(keyFrames[i]->getKeyframeID()) + "GT";
					//m_viewer->addArrow(forwardPCLGT, posPCLGT, color, 0.0, 0.0, false, idGT);
					m_viewer->addLine(forwardPCLGT, posPCLGT, color, 0.0, 0.0, idGT);
					m_viewer->addSphere(posPCLGT, 0.005, color, 0.0, 0.0, (idGT + "s"));

				}
			}
		}
	}
}

void Visualizer::keyboardEvent(const pcl::visualization::KeyboardEvent& kEvent, void* cookies)
{
	if (!m_viewer->wasStopped())
	{
		if((kEvent.getKeySym() == "v" || kEvent.getKeySym() == "N") && kEvent.keyDown())
		{
			if (m_keyframeView) {
				//reset camera position
				m_viewer->setCameraPosition(0.0, -0.25, -1.25, 0.0, -1., 0);
				m_viewer->addCoordinateSystem(0.25);
				m_keyframeView = false;
			}
			else {
				m_keyframeView = true;
				m_viewer->removeCoordinateSystem();
			}

			/*
			pcl::visualization::Camera cam;
			m_viewer->getCameraParameters(cam);
			cout << cam.clip[0] << " " << cam.clip[1] << endl;
			Matrix4d view;
			cam.computeViewMatrix(view);
			cout << "View Mat:\n" << view << endl;*/
		}

		if ((kEvent.getKeySym() == "n" || kEvent.getKeySym() == "N") && kEvent.keyDown())
		{
			m_displayViewingNormals = !m_displayViewingNormals;
		}

		if ((kEvent.getKeySym() == "m" || kEvent.getKeySym() == "M") && kEvent.keyDown())
		{
			m_displayOutliers = !m_displayOutliers;
		}
	}
}