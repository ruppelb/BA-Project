#pragma once

#include <vector>
#include "Eigen.h"
#include <opencv2/core.hpp>

using namespace std;
using namespace cv;

class Pose {
private:
	Vector3f m_translation;
	Vector3f m_rotation;
	Matrix4f m_pose_matrix;

public:
	Pose(Vector3f t, Vector3f r);

	//TODO write getter and conversion methods
	Vector3f getTranslation();
	Vector3f getRotation();
	Matrix4f getMatrix();
};
