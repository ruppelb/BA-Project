#pragma once

#include <thread>
#include <iostream>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/visualization/point_cloud_color_handlers.h>
#include <pcl/io/ply_io.h>
#include "../model/SceneMap.h"

class Visualizer
{
public:
	Visualizer(std::string outputFilePath, SceneMap *map, Matrix3f intrinsics);
	~Visualizer();

	bool isInitialized();

private:
	void processEvents();
	void onRender();
	void keyboardEvent(const pcl::visualization::KeyboardEvent& kEvent,void* cookies);

	bool m_stop;
	bool m_displayOutliers = true;
	bool m_displayViewingNormals = false;
	bool m_initialized = false;
	bool m_keyframeView = false;
	SceneMap *m_map;
	pcl::visualization::PCLVisualizer::Ptr m_viewer;
	std::thread *m_visualizationThread;

	pcl::PointCloud<pcl::PointXYZRGB>::Ptr inlierCloud;
	pcl::PointCloud<pcl::PointXYZ>::Ptr outlierCloud;
	pcl::PointCloud<pcl::Normal>::Ptr inlierNormalCloud;
	std::string m_outputFilePath;

	Matrix3f m_initialIntr = Matrix3f::Identity();
	Matrix4f swapY = (Eigen::Matrix4f() << 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1).finished();
};
