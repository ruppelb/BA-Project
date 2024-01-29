#pragma once

#include <vector>
#include <iostream>

#include "opencv2/core.hpp"
#ifdef HAVE_OPENCV_XFEATURES2D
#include "opencv2/highgui.hpp"
#include "opencv2/features2d.hpp"
#include "opencv2/xfeatures2d.hpp"
#include <opencv2/xfeatures2d/nonfree.hpp>
#include <opencv2/imgproc.hpp>

class Frame;

enum FeatureType {HarrisCorner,ShiTomasi,SURF,None};


using namespace cv;
using namespace std;

class FeatureProcessor {

public:

	FeatureProcessor() { }

	~FeatureProcessor() {
		m_surfDetector.reset();
	}

	bool init(FeatureType type, bool drawMatches, bool drawFeatures = false);

	void preprocessFrame(Frame* frame);

	vector<DMatch> matchFeatures(Frame* frame1, Frame* frame2, float ratioThresh = 0.8f);

	void detectFeatures(Frame* frame);

	void harrisCorner(Frame* frame);

	void shiTomasi(Frame* frame);

	void surf(Frame* frame);

private:
	FeatureType m_featureType = None;
	bool m_drawFeatures = false;
	bool m_drawMatches = false;
	Ptr<cv::xfeatures2d::SURF> m_surfDetector;
};

#endif