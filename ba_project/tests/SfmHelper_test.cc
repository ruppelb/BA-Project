#include "gtest/gtest.h"
#include "../src/ba/SfMHelper.h"
#include "../src/model/Frame.h"
#include "../src/model/SceneMap.h"
#include "../src/utils/Eigen.h"
#include "../src/ba/FeatureProcessor.h"
#include "opencv2/core.hpp"
#include <opencv2/core/eigen.hpp>

class SfmHelperTest : public ::testing::Test
{

protected:
    SfMHelper* sfMHelper;
    void SetUp() override
    {
        sfMHelper = new SfMHelper();
    }

    void TearDown() override
    {
    }

    Frame* createPose(float translation_x, float rotation_deg) {
        Eigen::Matrix4f pose = Eigen::Matrix4f::Identity();
        pose(0,3) = translation_x; // Set translation on X

        float rad = rotation_deg * M_PI / 180.0f; // Convert to radians
        Eigen::Matrix2f rotation;
        rotation << cos(rad), -sin(rad),
                    sin(rad), cos(rad);

        pose.block<2,2>(0,0) = rotation; // Set rotation in the upper-left 2x2 submatrix

        // create new frame with dummy matricies 

        cv::Mat color;
        cv::Mat depth;
        Matrix3f intrinsics;
        Matrix4f gtPose;
        Frame* frame = new Frame(color, depth, gtPose, intrinsics, 0, 0, 0);
        frame->setPose(pose);
        return frame;
    }
};

// Test the pose from constant speed estimation
TEST_F(SfmHelperTest, ConstantSpeedPoseEqualRotationAndTranslationDelta){

	SceneMap testMap;
    testMap.addKeyFrame(createPose(0, 0));   // Pose 1
    testMap.addKeyFrame(createPose(1, 30));  // Pose 2
    testMap.addKeyFrame(createPose(2, 60));  // Pose 3

    // Calculate the expected next pose
    Eigen::Matrix4f expectedPose = createPose(3, 90)->getPose();

    // Get the predicted pose using the function
    Eigen::Matrix4f predictedPose = sfMHelper->getPoseFromConstantSpeed(&testMap);

    // Compare each element of the matrices
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            EXPECT_NEAR(expectedPose(i, j), predictedPose(i, j), 1e-6);
        }
    }
}

// Test the pose from constant speed estimation
TEST_F(SfmHelperTest, ConstantSpeedPoseDifferentRotationDelta){

	SceneMap testMap;
    testMap.addKeyFrame(createPose(0, 0));   // Pose 1
    testMap.addKeyFrame(createPose(1, 30));  // Pose 2
    testMap.addKeyFrame(createPose(2, 50));  // Pose 3

    // Calculate the expected next pose
    Eigen::Matrix4f expectedPose = createPose(3, 70)->getPose();

    // Get the predicted pose using the function
    Eigen::Matrix4f predictedPose = sfMHelper->getPoseFromConstantSpeed(&testMap);

    // Compare each element of the matrices
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            EXPECT_NEAR(expectedPose(i, j), predictedPose(i, j), 1e-6);
        }
    }
}

// Test the pose from constant speed estimation
TEST_F(SfmHelperTest, ConstantSpeedPoseDifferentTranslationDelta){

	SceneMap testMap;
    testMap.addKeyFrame(createPose(0, 0));   // Pose 1
    testMap.addKeyFrame(createPose(1, 30));  // Pose 2
    testMap.addKeyFrame(createPose(3, 60));  // Pose 3

    // Calculate the expected next pose
    Eigen::Matrix4f expectedPose = createPose(5, 90)->getPose();

    // Get the predicted pose using the function
    Eigen::Matrix4f predictedPose = sfMHelper->getPoseFromConstantSpeed(&testMap);

    // Compare each element of the matrices
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            EXPECT_NEAR(expectedPose(i, j), predictedPose(i, j), 1e-6);
        }
    }
}
