#pragma once

#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include "Frame.h"
#include "SceneMap.h"

std::vector<VectorXd> optimizedPoses;
std::map<MapPoint*, Vector3d> optimizedPoints;

VectorXd buildCamera(Frame* frame) {
    // fixed camera intrinsics
    // TODO could make it dependable on the cameraIntrinsics from the dataset/VirtualSensor
    VectorXd camera = VectorXd(6);

    // camera[0,1,2] are the angle-axis rotation as a Rodrigues’ axis-angle vector
    camera.block(0, 0, 3, 1) = frame->getRotation().cast<double>(); //as a Rodrigues’ axis-angle vector
    // camera[3,4,5] are the translation.
    camera.block(3, 0, 3, 1) = frame->getTranslation().cast<double>();

    //camera[6] = 1.0;
    //camera[7] = 0.0;
    //camera[8] = 0.0;

    return camera;

}


//adapted from http://ceres-solver.org/nnls_tutorial.html#bundle-adjustment
struct SnavelyReprojectionError {
  SnavelyReprojectionError(double observed_x, double observed_y, Matrix3f cameraIntrinsics)
      : observed_x(observed_x), observed_y(observed_y), cameraIntrinsics(cameraIntrinsics) {}

  template <typename T>
  bool operator()(const T* const camera,
                  const T* const point,
                  T* residuals) const {
    T p[3];
    // camera[0,1,2] are the angle-axis rotation.
    ceres::AngleAxisRotatePoint(camera, point, p);
    // camera[3,4,5] are the translation.
    p[0] += camera[3]; p[1] += camera[4]; p[2] += camera[5];

    // Compute the center of distortion. The sign change comes from
    // the camera model that Noah Snavely's Bundler assumes, whereby
    // the camera coordinate system has a negative z axis.
    T xp = - p[0] / p[2];
    T yp = - p[1] / p[2];

    // without optimizing any intrinsics the cost is around 1e+3 (same dimension as starting cost)
    // without huberloss (just nullptr) is around 5e-12 again; but all values pose/rot values are too large
    //
    ////no distortion
    T distortion = (T) 1.0;
    //// Apply second and fourth order radial distortion.
    //const T& l1 = (T) cameraIntrinsics[1];
    //const T& l2 = (T) cameraIntrinsics[2];
    //T r2 = xp*xp + yp*yp;
    //T distortion = 1.0 + r2 * (l1 + l2 * r2);
    // 
    //// Compute final projected point position with focal length and principal point
    const T& focalx = (T) cameraIntrinsics(0, 0);
    const T& focaly = (T) cameraIntrinsics(1, 1);
    const T& mx = (T)cameraIntrinsics(0, 2);
    const T& my = (T)cameraIntrinsics(1, 2);
    T predicted_x = focalx * distortion * xp + mx;
    T predicted_y = focaly * distortion * yp + my;

    // The error is the difference between the predicted and observed position.
    residuals[0] = predicted_x - T(observed_x);
    residuals[1] = predicted_y - T(observed_y);
    return true;
  }

   // Factory to hide the construction of the CostFunction object from
   // the client code.
   static ceres::CostFunction* Create(const double observed_x,
                                      const double observed_y, const Matrix3f cameraIntrinsics) {
       return (new ceres::AutoDiffCostFunction<SnavelyReprojectionError, 2, 6, 3>(
           new SnavelyReprojectionError(observed_x, observed_y, cameraIntrinsics)));
   }

   double observed_x;
   double observed_y;
   Matrix3f cameraIntrinsics;
};

/**
 * BA optimizer - Abstract Base Class
 */
class BAOptimizer {
public:
    BAOptimizer() :
        m_nIterations(10)
        // ,m_cameraIntrinsics{ Eigen::Matrix3f::Identity() }
    { }

    void setNbOfIterations(unsigned nIterations) {
        m_nIterations = nIterations;
    }

    virtual void optimizeCamerasAndMapPoints(SceneMap& map) = 0;

protected:
    unsigned m_nIterations;
	Eigen::Matrix3f m_cameraIntrinsics;


    //void pruneCorrespondences(std::vector<Match>& matches) {
 
    //    // TODO: Invalidate the match based on a outlier metric
    //    if (acosf(sourceNormal.dot(targetNormal)) * 180.0f / M_PI > 60.0f) {
    //        match.idx = -1;
    //    }
    //}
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

        auto frames = optimizedMap.getKeyFrames();
        auto points = optimizedMap.getMapPoints();

        // TODO optional filtering of correspondences (possibly partly done in the FeatureProcessor?)
        // pruneCorrespondences(matches);

        // Prepare BA constraints.
        ceres::Problem problem;
        prepareConstraints(frames, points, optimizedMap, problem);

        // Configure options for the solver.
        ceres::Solver::Options options;
        configureSolver(options);

        cout << optimizedPoses[0] << endl;

        for (int i = 0; i < m_nIterations; ++i) {
            std::cout << "BA iteration " << i << " of " << m_nIterations << std::endl;
            clock_t begin = clock();
            // Run the solver (for one iteration).
            ceres::Solver::Summary summary;
            ceres::Solve(options, &problem, &summary);
            std::cout << summary.BriefReport() << std::endl;
            cout << optimizedPoses[0] << endl;
            //std::cout << summary.FullReport() << std::endl;

            // Update the current/optimizedSceneMap with all cameras and MapPoints from the incrementMap
            // in GlobalBA this is done after the loop
            

            clock_t end = clock();
            double elapsedSecs = double(end - begin) / CLOCKS_PER_SEC;
            std::cout << "BAOptimization iteration completed in " << elapsedSecs << " seconds." << std::endl;
        }

        // Store result from optimizedPoses and optimizedPoints to the optimized SceneMap
        // for all mappoints from the original scenemap update thir position
        for (int i = 0; i < optimizedMap.getMapPoints().size(); ++i) {
            auto mappoint = optimizedMap.getMapPoints()[i];

            Vector3f optPointPos = optimizedPoints.find(mappoint)->second.cast<float>();
            mappoint->setPosition(optPointPos);
        }
        // for all frames/cameras update their pose (assuming the same indexes in m_keyframes and optimizedPoses)
        for (int i = 0; i < optimizedPoses.size(); ++i) {
            optimizedMap.getKeyFrames().at(i)->setPoseFromRotTrans(optimizedPoses[i].cast<float>());
        }
    }


private:
    
    void configureSolver(ceres::Solver::Options& options) {
        // Ceres options.
        options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
        options.use_nonmonotonic_steps = false;
        options.linear_solver_type = ceres::DENSE_SCHUR; //DENSE_SCHUR advised; Ceres tutorial says that it is "well large for DENSE_QR anyways"
        options.minimizer_progress_to_stdout = 1;
        options.max_num_iterations = 300;
        options.num_threads = 4;
        options.logging_type = ceres::SILENT;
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
            auto visibleMapPoints = frame->getMapPoints();
            auto ceresCamera = buildCamera(frame);
            
            optimizedPoses.push_back(ceresCamera);
            
            for (int j = 0; j < visibleMapPoints.size(); ++j) {
                auto mapPoint = visibleMapPoints.at(j);

                //only process mappoints that were properly associated with keypoints
                if (mapPoint != nullptr) {

                    Vector2f keypointPos = mapPoint->getCorresponding2DKeyPointPositon(frame);

                    ceres::CostFunction* cost_function =
                        SnavelyReprojectionError::Create(
                            keypointPos.x(),
                            keypointPos.y(), frame->getIntrinsics());
                    // loss function (soft selection)
                    auto loss_function = new ceres::HuberLoss(1.0);
                    //expects double*; TODO investigate if it could improve performance by adding parameter blocks???
                    problem.AddResidualBlock(cost_function,
                        loss_function,
                        optimizedPoses[i].data(), //incrementMap.getMutableCameraForFrame(frame)->data(),
                        (optimizedPoints.find(mapPoint)->second).data());//incrementMap.getMutable3DPointForMapPoint(mapPoint)->data());
                }
            }
        }

    }
};