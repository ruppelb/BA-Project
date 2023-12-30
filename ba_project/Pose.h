#pragma once

#include <vector>
#include "Eigen.h"

using namespace std;
using namespace cv;

class Pose {
private:
	Vector3f translation;
	Vector3f rotation;
	Matrix4f pose_matrix;

public:
	Pose() {

	}

	Pose(Vector3f t, Vector3f r) {
		translation = t;
		rotation = r;
	}

	//TODO write getter and conversion methods
	Vector3f getTranslation() { return translation; };
	Vector3f getRotation() { return rotation; };
	Matrix4f getMatrix() { return pose_matrix; };
};
