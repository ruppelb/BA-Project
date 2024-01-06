#pragma once

#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include "Frame.h"
#include "SceneMap.h"

std::vector<VectorXd> optimizedPoses;
std::map<MapPoint*, Vector3d> optimizedPoints;

VectorXd buildMutableCeresCamera(Frame* frame) {
    // TODO could make it dependable on the cameraIntrinsics (per frame?) from the dataset/VirtualSensor
    VectorXd camera = VectorXd(9);

    // camera[0,1,2] are the angle-axis rotation as a Rodrigues’ axis-angle vector
    camera.block(0, 0, 3, 1) = frame->getRotation().cast<double>(); //TODO as a Rodrigues’ axis-angle vector
    // camera[3,4,5] are the translation.
    camera.block(3, 0, 3, 1) = frame->getTranslation().cast<double>();

    // simple (as in an identy) 1. focal length
    camera[6] = 1.0;
    // no radial distortion.
    camera[7] = 0.0;
    camera[8] = 0.0;

    return camera;

}


//copied from http://ceres-solver.org/nnls_tutorial.html#bundle-adjustment
struct SnavelyReprojectionError {
  SnavelyReprojectionError(double observed_x, double observed_y)
      : observed_x(observed_x), observed_y(observed_y) {}

  template <typename T>
  bool operator()(const T* const camera,
                  const T* const point,
                  T* residuals) const {
    T p[3];
    //cout << "Camera: \n" << camera[0] << "\n" << camera[1] << "\n" << camera[2] << "\n" << camera[3] << "\n" << camera[4] << "\n" << camera[5] << "\n" << camera[6] << "\n" << camera[7] << "\n" << camera[8] << endl;
    //cout << "Initial: \n" << point[0] << "\n" << point[1] << "\n" << point[2] << endl;
    // camera[0,1,2] are the angle-axis rotation.
    ceres::AngleAxisRotatePoint(camera, point, p);
    //cout << "Result: \n" << p[0] << "\n" << p[1] << "\n" << p[2] << endl;
    // camera[3,4,5] are the translation.
    p[0] += camera[3]; p[1] += camera[4]; p[2] += camera[5];

    // Compute the center of distortion. The sign change comes from
    // the camera model that Noah Snavely's Bundler assumes, whereby
    // the camera coordinate system has a negative z axis.
    T xp = - p[0] / p[2];
    T yp = - p[1] / p[2];

    // Apply second and fourth order radial distortion.
    const T& l1 = camera[7];
    const T& l2 = camera[8];
    T r2 = xp*xp + yp*yp;
    T distortion = 1.0 + r2  * (l1 + l2  * r2);

    // Compute final projected point position.
    const T& focal = camera[6];
    T predicted_x = focal * distortion * xp;
    T predicted_y = focal * distortion * yp;

    // The error is the difference between the predicted and observed position.
    residuals[0] = predicted_x - T(observed_x);
    residuals[1] = predicted_y - T(observed_y);
    return true;
  }

   // Factory to hide the construction of the CostFunction object from
   // the client code.
   static ceres::CostFunction* Create(const double observed_x,
                                      const double observed_y) {
       return (new ceres::AutoDiffCostFunction<SnavelyReprojectionError, 2, 9, 3>(
           new SnavelyReprojectionError(observed_x, observed_y)));
   }

   double observed_x;
   double observed_y;
};

/**
 * BA optimizer - Abstract Base Class
 */
class BAOptimizer {
public:
    BAOptimizer() :
        m_nIterations(20)
        // ,m_cameraIntrinsics{ Eigen::Matrix3f::Identity() }
    { }

    void setNbOfIterations(unsigned nIterations) {
        m_nIterations = nIterations;
    }

    virtual void optimizeCamerasAndMapPoints(SceneMap& map) = 0;

protected:
    unsigned m_nIterations;
	Eigen::Matrix3f m_cameraIntrinsics;

    std::vector<Vector3f> transformPoints(const std::vector<Vector3f>& sourcePoints, const Matrix4f& pose) {
        std::vector<Vector3f> transformedPoints;
        transformedPoints.reserve(sourcePoints.size());

        const auto rotation = pose.block(0, 0, 3, 3);
        const auto translation = pose.block(0, 3, 3, 1);

        for (const auto& point : sourcePoints) {
            transformedPoints.push_back(rotation * point + translation);
        }

        return transformedPoints;
    }

    std::vector<Vector3f> transformNormals(const std::vector<Vector3f>& sourceNormals, const Matrix4f& pose) {
        std::vector<Vector3f> transformedNormals;
        transformedNormals.reserve(sourceNormals.size());

        const auto rotation = pose.block(0, 0, 3, 3);

        for (const auto& normal : sourceNormals) {
            transformedNormals.push_back(rotation.inverse().transpose() * normal);
        }

        return transformedNormals;
    }

//    void pruneCorrespondences(const std::vector<Vector3f>& sourceNormals, const std::vector<Vector3f>& targetNormals, std::vector<Match>& matches) {
//        const unsigned nPoints = sourceNormals.size();
//
//        for (unsigned i = 0; i < nPoints; i++) {
//            Match& match = matches[i];
//            if (match.idx >= 0) {
//                const auto& sourceNormal = sourceNormals[i];
//                const auto& targetNormal = targetNormals[match.idx];
//
//                // TODO: Invalidate the match based on a outlier metric
//                //if (acosf(sourceNormal.dot(targetNormal)) * 180.0f / M_PI > 60.0f) {
//                //    match.idx = -1;
//                //}
//
//            }
//        }
//    }
};


/**
 * GlobalBA optimizer - using Ceres for optimization.
 */
class GlobalBAOptimizer : public BAOptimizer {
public:
    GlobalBAOptimizer() {}

    virtual void optimizeCamerasAndMapPoints(SceneMap& optimizedMap) override {

        // The initial estimate of Ts and Xs is given in the map
        //SceneMap optimizedMap = initialMap;


        // We optimize on all Cameras {rotation[3], translation[3]} and MapPoints {Vector3f}
        //SceneMap incrementMap = SceneMap();

        for (int i = 0; i < m_nIterations; ++i) {
            std::cout << "BA iteration " << i << " of " << m_nIterations << std::endl;
            clock_t begin = clock();

            auto frames = optimizedMap.getKeyFrames();
            auto points = optimizedMap.getMapPoints();

            // TODO optional filtering of correspondences (possibly partly done in the FeatureProcessor?)
            // pruneCorrespondences(transformedNormals, target.getNormals(), matches);

            // Prepare BA constraints.
            ceres::Problem problem;
            prepareConstraints(frames, points, optimizedMap, problem);

            // Configure options for the solver.
            ceres::Solver::Options options;
            configureSolver(options);

            // Run the solver (for one iteration).
            ceres::Solver::Summary summary;
            ceres::Solve(options, &problem, &summary);
            std::cout << summary.BriefReport() << std::endl;
            //std::cout << summary.FullReport() << std::endl;

            // TODO Update the current/optimizedSceneMap with all cameras and MapPoints from the incrementMap
            // make own datastructure for all cameras and mappoints to reduce memory overhead

            clock_t end = clock();
            double elapsedSecs = double(end - begin) / CLOCKS_PER_SEC;
            std::cout << "BAOptimization iteration completed in " << elapsedSecs << " seconds." << std::endl;
        }

        // Store result
        //initialMap = optimizedMap;
    }


private:
    
    void configureSolver(ceres::Solver::Options& options) {
        // Ceres options.
        options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
        options.use_nonmonotonic_steps = false;
        options.linear_solver_type = ceres::DENSE_SCHUR; //DENSE_SCHUR advised; Ceres tutorial says that it is "well large for DENSE_QR anyways"
        options.minimizer_progress_to_stdout = 1;
        options.max_num_iterations = 10;
        options.num_threads = 4;
    }

    void prepareConstraints(const std::vector<Frame*> &frames, const std::vector<MapPoint*> &points, SceneMap& incrementMap, ceres::Problem& problem) const {
        optimizedPoses.clear();
        optimizedPoints.clear();

        for (int i = 0; i < points.size(); ++i) {
            auto point = points[i];

            Vector3d position = Vector3d(point->getPosition().cast<double>());

            optimizedPoints.insert(std::make_pair(point, position));
        }

        for (int i = 0; i < frames.size(); ++i) {
            auto frame = frames[i];
            // auto keyPoints = frames.get2DKeyPointPositons(); //TODO are there 2dkeypoints stored for each frame?
            auto visibleMapPoints = frame->getMapPoints();
            auto ceresCamera = buildMutableCeresCamera(frame);
            
            optimizedPoses.push_back(ceresCamera);
            
            for (int j = 0; j < visibleMapPoints.size(); ++j) {
                auto mapPoint = visibleMapPoints.at(j);

                //only process mappoints that were properly associated with keypoints
                if (mapPoint != nullptr) {

                    Vector2f keypointPos = mapPoint->getCorresponding2DKeyPointPositon(frame);

                    ceres::CostFunction* cost_function =
                        SnavelyReprojectionError::Create(
                            keypointPos.x(),
                            keypointPos.y());
                    //TODO could be improved with parameter blocks???
                    //expects double*

                    problem.AddResidualBlock(cost_function,
                        nullptr ,
                        optimizedPoses[i].data(), //incrementMap.getMutableCameraForFrame(frame)->data(),
                        (optimizedPoints.find(mapPoint)->second).data());//incrementMap.getMutable3DPointForMapPoint(mapPoint)->data());
                    //after Solve() the new increment for camera and point is stored; TODO find out where to store it exactly
                }
            }
        }

    }
};