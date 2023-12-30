#pragma once

#include "Frame.h"
#include "MapPoint.h"
#include "SceneMap.h"
#include "Util.h"
#include "Eigen.h"

Vector2f MapPoint::getCorresponding2DKeyPointPositon() {
	return Vector2f::Identity();
};
