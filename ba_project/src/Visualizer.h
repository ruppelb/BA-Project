#pragma once

#include <thread>
#include <pcl/visualization/cloud_viewer.h>
#include <pcl/visualization/point_cloud_color_handlers.h>
#include "SceneMap.h"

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
};
