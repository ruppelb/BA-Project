#include "FeatureProcessor.h"


using namespace cv;
using namespace std;

bool FeatureProcessor::init(FeatureType type, bool drawMatches, bool drawFeatures)
{
	m_featureType = type;
	m_drawFeatures = drawFeatures;
	m_drawMatches = drawMatches;
	if(m_drawFeatures) cv::namedWindow("Features", cv::WindowFlags::WINDOW_AUTOSIZE);
	if(m_drawMatches) cv::namedWindow("Matches", cv::WindowFlags::WINDOW_AUTOSIZE);
	if (type == SURF) {
		//init surf detector
		int minHessian = 400;
		m_surfDetector = cv::xfeatures2d::SURF::create(minHessian);
	}

	return true;
}

void FeatureProcessor::preprocessFrame(Frame* frame) {
	//convert to RGBA
	cv::Mat cvt;
	cvtColor(frame->color, cvt, cv::COLOR_BGRA2RGBA);

	//subtract mean intenstity
	cv::Scalar meanIntensity = cv::mean(cvt);
	meanIntensity[3] = 0; //discard alpha

	frame->color = cvt - meanIntensity;
}

vector<DMatch> FeatureProcessor::matchFeatures(Frame* frame1, Frame* frame2)
{
	//We don't have descriptors for corner methods yet, so skip corners for now
	if (m_featureType == HarrisCorner || m_featureType == ShiTomasi) {
		return vector<DMatch>();
	}
	else {
		Ptr<DescriptorMatcher> matcher = DescriptorMatcher::create(DescriptorMatcher::FLANNBASED);
		std::vector< std::vector<DMatch> > knn_matches;
		matcher->knnMatch(frame1->descriptors, frame2->descriptors, knn_matches, 2);
		//-- Filter matches using the Lowe's ratio test
		const float ratio_thresh = 0.7f;
		std::vector<DMatch> good_matches;
		for (size_t i = 0; i < knn_matches.size(); i++)
		{
			if (knn_matches[i][0].distance < ratio_thresh * knn_matches[i][1].distance)
			{
				good_matches.push_back(knn_matches[i][0]);
			}
		}

		//-- Draw matches
		if (m_drawMatches) {
			Mat img_matches;
			drawMatches(frame1->color, frame1->keypoints, frame2->color, frame2->keypoints, good_matches, img_matches, Scalar::all(-1),
				Scalar::all(-1), std::vector<char>(), DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS);

			//-- Show detected matches
			imshow("Matches", img_matches);
			waitKey();
		}
		//TODO return number of matches and/or the matches itself; what is needed for further processing?
		return good_matches;
	}
}

void FeatureProcessor::detectFeatures(Frame* frame) {
		
	preprocessFrame(frame);

	switch (m_featureType)
	{
	case FeatureType::SURF:
		surf(frame);
		break;
	case ShiTomasi:
		shiTomasi(frame);
		break;
	case HarrisCorner:
		harrisCorner(frame);
		break;
	case None:
		break;
	default:
		break;
	}
}

void FeatureProcessor::harrisCorner(Frame* frame) {
	int thresh = 240;

	int blockSize = 2;
	int apertureSize = 3;
	double k = 0.04;

	cv::Mat gray;
	cv::cvtColor(frame->color, gray, cv::COLOR_BGR2GRAY);

	cv::Mat dst = cv::Mat::zeros(frame->color.size(), CV_32FC1);
	cornerHarris(gray, dst, blockSize, apertureSize, k);

	cv::Mat dst_norm, dst_norm_scaled;
	normalize(dst, dst_norm, 0, 255, cv::NORM_MINMAX, CV_32FC1, cv::Mat());
	convertScaleAbs(dst_norm, dst_norm_scaled);

	for (int i = 0; i < dst_norm.rows; i++)
	{
		for (int j = 0; j < dst_norm.cols; j++)
		{
			if ((int)dst_norm.at<float>(i, j) > thresh)
			{
				circle(dst_norm_scaled, cv::Point(j, i), 5, cv::Scalar(0), 2, 8, 0);
				frame->corners.push_back(cv::Point2f(j, i));
			}
		}
	}
	
		
	if (m_drawFeatures) {
		cv::imshow("Features", dst_norm_scaled);
		cv::waitKey();
	}
}

void FeatureProcessor::shiTomasi(Frame* frame) {
	int maxCorners = 10;

	double qualityLevel = 0.01;
	double minDistance = 10;
	int blockSize = 3, gradientSize = 3;
	bool useHarrisDetector = false;
	double k = 0.04;

	cv::Mat src_gray;
	cvtColor(frame->color, src_gray, cv::COLOR_BGRA2GRAY);

	goodFeaturesToTrack(src_gray,
		frame->corners,
		maxCorners,
		qualityLevel,
		minDistance,
		cv::Mat(),
		blockSize,
		gradientSize,
		useHarrisDetector,
		k);
	std::cout << "** Number of corners detected: " << frame->corners.size() << std::endl;

	if (m_drawFeatures) {
		cv::Mat copy = frame->color.clone();

		int radius = 4;
		cv::RNG rng(12345);
		for (size_t i = 0; i < frame->corners.size(); i++)
		{
			circle(copy, frame->corners[i], radius, cv::Scalar(rng.uniform(0, 255), rng.uniform(0, 256), rng.uniform(0, 256)), FILLED);
		}

		imshow("Features", copy);
		cv::waitKey();
	}

	cv::Size winSize = cv::Size(5, 5);
	cv::Size zeroZone = cv::Size(-1, -1);
	cv::TermCriteria criteria = TermCriteria(TermCriteria::EPS + TermCriteria::COUNT, 40, 0.001);
	cornerSubPix(src_gray, frame->corners, winSize, zeroZone, criteria);
	for (size_t i = 0; i < frame->corners.size(); i++)
	{
		std::cout << " -- Refined Corner [" << i << "]  (" << frame->corners[i].x << "," << frame->corners[i].y << ")" << std::endl;
	}
}

void FeatureProcessor::surf(Frame* frame) {

	//-- Step 1: Detect the keypoints using SURF Detector and create descriptors
	if (m_surfDetector) {
		m_surfDetector->detectAndCompute(frame->color, noArray(), frame->keypoints, frame->descriptors);

		if (m_drawFeatures) {
			//-- Draw keypoints
			Mat img_keypoints;
			drawKeypoints(frame->color, frame->keypoints, img_keypoints);
			//-- Show detected (drawn) keypoints
			imshow("Features", img_keypoints);
			cv::waitKey();
		}
	}
	else {
		std::cout << "SURF detector not initialized!" << std::endl;
	}
}
