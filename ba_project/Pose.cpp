#include "Pose.h"

Pose::Pose(Vector3f t, Vector3f r)
{
	m_translation = t;
	m_rotation = r;
}

Vector3f Pose::getTranslation()
{
	return m_translation;
}

Vector3f Pose::getRotation()
{
	return m_rotation;
}

Matrix4f Pose::getMatrix()
{
	return m_pose_matrix;
}
