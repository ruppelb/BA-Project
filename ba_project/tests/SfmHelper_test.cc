#include "gtest/gtest.h"
#include "../src/SfMHelper.h"
#include "../src/Frame.h"
#include "../src/SceneMap.h"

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

        Frame* frame = new Frame(pose);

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
    Eigen::Matrix4f expectedPose = createPose(3, 75)->getPose();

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
    Eigen::Matrix4f expectedPose = createPose(4.5, 90)->getPose();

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
TEST_F(SfmHelperTest, ConstantSpeedPoseDifferentDistanceAndTranslationDelta){

	SceneMap testMap;
    testMap.addKeyFrame(createPose(0, 0));   // Pose 1
    testMap.addKeyFrame(createPose(1, 30));  // Pose 2
    testMap.addKeyFrame(createPose(3, 50));  // Pose 3

    // Calculate the expected next pose
    Eigen::Matrix4f expectedPose = createPose(4.5, 75)->getPose();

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
TEST_F(SfmHelperTest, ConstantSpeedPoseMoreThanFivePoses){

	SceneMap testMap;
    testMap.addKeyFrame(createPose(-50, -50)); 
    testMap.addKeyFrame(createPose(0, 0));   
    testMap.addKeyFrame(createPose(1, 10));  
    testMap.addKeyFrame(createPose(2, 20));  
    testMap.addKeyFrame(createPose(3, 30));  
    testMap.addKeyFrame(createPose(4, 40));  
    testMap.addKeyFrame(createPose(5, 50));  


    // Calculate the expected next pose
    Eigen::Matrix4f expectedPose = createPose(6, 60)->getPose();

    // Get the predicted pose using the function
    Eigen::Matrix4f predictedPose = sfMHelper->getPoseFromConstantSpeed(&testMap);

    // Compare each element of the matrices
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            EXPECT_NEAR(expectedPose(i, j), predictedPose(i, j), 1e-6);
        }
    }
}
