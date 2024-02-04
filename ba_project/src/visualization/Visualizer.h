#pragma once

#include <thread>
#include <iostream>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/visualization/point_cloud_color_handlers.h>
#include <pcl/io/ply_io.h>
#include "../model/SceneMap.h"

class Visualizer {
public:
	Visualizer(SceneMap* map, bool displayOutliers = false);
	~Visualizer();

	void processEvents();

private:
	void onRender();

	bool m_stop;
	bool m_displayOutliers;
	SceneMap* m_map;
	pcl::visualization::PCLVisualizer::Ptr m_viewer;
	std::thread* m_visualizationThread;

	pcl::PointCloud<pcl::PointXYZRGB>::Ptr inlierCloud;
	pcl::PointCloud<pcl::PointXYZ>::Ptr outlierCloud;
};
