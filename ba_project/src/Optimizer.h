#pragma once

#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include "Frame.h"
#include "SceneMap.h"


template <typename T>
static inline void RodToMatC(const Eigen::Matrix<T, 3, 1>& rotVec, Eigen::Matrix<T, 3, 3>* rotMat)
{
    T angle = rotVec.template lpNorm<2>();
    if (angle == T(0)) {
        return Matrix<T, 3, 3>::Identity();
    }

    Eigen::Matrix<T, 3, 3> rotVec_hat;
    rotVec_hat << T(0), -rotVec(2), rotVec(1), rotVec(2), T(0), -rotVec(0), -rotVec(1), rotVec(0), T(0);

    rotMat = Matrix<T, 3, 3>::Identity() + ((Eigen::sin(angle) / angle) * rotVec_hat) + (((T(1.0) - Eigen::cos(angle)) / (angle * angle)) * rotVec_hat * rotVec_hat);
}
static Vector3d MatToRod(const Eigen::Matrix3f rotMat)
{
    Matrix3d drotMat = rotMat.cast<double>();
    double angle = acos((drotMat.trace() - 1.0) / 2.0);
    if (angle == 0.0) {
        return Vector3d::Zero();
    }
    double a1 = drotMat.coeff(2, 1) - drotMat.coeff(1, 2);
    double a2 = drotMat.coeff(0, 2) - drotMat.coeff(2, 0);
    double a3 = drotMat.coeff(1, 0) - drotMat.coeff(0, 1);

    return (angle / (2 * sin(angle))) * Vector3d(a1, a2, a3);
}

struct ReprojectionError {
    ReprojectionError(Vector2f observedPos, Matrix3f cameraIntrinsics)
      : observed_pos(observedPos), cameraIntrinsics(cameraIntrinsics) {}

  template <typename T>
  bool operator()(const T* const camera, const T* const point, T* residuals) const {
    const Eigen::Matrix<T, 3, 4> extr(camera);
    const Eigen::Matrix<T, 3, 3> rot = extr.block(0, 0, 3, 3);
    const Eigen::Matrix<T, 4, 1> pos { point[0], point[1], point[2], T(1.0) };

    const Eigen::Matrix<T, 3, 1> p = extr * pos;

    const Eigen::Matrix<T, 2, 1> predicted_pixel = (cameraIntrinsics.cast<T>() * p).hnormalized();

    // without optimizing any intrinsics the cost is around 1e+3 (same dimension as starting cost)
    // without huberloss (just nullptr) is around 5e-12 again; but all values pose/rot values are too large

    // The error is the difference between the predicted and observed position.
    const Eigen::Matrix<T, 2, 1> res = predicted_pixel - observed_pos.cast<T>();

    residuals[0] = res[0];
    residuals[1] = res[1];
    //apply loss based on characteristics of the rotation matrix: 1. det(rot)=1 2. rot.transpose() =rot.inverse()
    residuals[2] = ceres::abs(1.0 - rot.determinant());
    residuals[3] = (rot.transpose() - rot.inverse()). template lpNorm<1>();
    return true;
  }

   // Factory to hide the construction of the CostFunction object from
   // the client code.
   static ceres::CostFunction* Create(const Vector2f observedPos, const Matrix3f cameraIntrinsics) {
       return (new ceres::AutoDiffCostFunction<ReprojectionError, 4, 12, 3>(
           new ReprojectionError(observedPos, cameraIntrinsics)));
   }

   Vector2f observed_pos;
   Matrix3f cameraIntrinsics;
};

//adapted from http://ceres-solver.org/nnls_tutorial.html#bundle-adjustment
struct SnavelyReprojectionError {
    SnavelyReprojectionError(double observed_x, double observed_y, Matrix3f cameraIntrinsics)
        : observed_x(observed_x), observed_y(observed_y), cameraIntrinsics(cameraIntrinsics) {}

    template <typename T>
    bool operator()(const T* const camera,
        const T* const point,
        T* residuals) const {
        //cout << "c \n" << Matrix<T, 6, 1>(camera) << endl;
        //cout << "ci \n" << cameraIntrinsics << endl;
        T p[3];
        // camera[0,1,2] are the angle-axis rotation.
        ceres::AngleAxisRotatePoint(camera, point, p);
        // camera[3,4,5] are the translation.
        p[0] += camera[3]; p[1] += camera[4]; p[2] += camera[5];

        // Compute the center of distortion. The sign change comes from
        // the camera model that Noah Snavely's Bundler assumes, whereby
        // the camera coordinate system has a negative z axis.
        T xp = p[0] / p[2];
        T yp = p[1] / p[2];

        // Compute final projected point position with focal length and principal point
        const T& focalx = (T)cameraIntrinsics(0, 0);
        const T& focaly = (T)cameraIntrinsics(1, 1);
        const T& mx = (T)cameraIntrinsics(0, 2);
        const T& my = (T)cameraIntrinsics(1, 2);
        T predicted_x = focalx * xp + mx;
        T predicted_y = focaly * yp + my;

        // The error is the difference between the predicted and observed position.
        residuals[0] = predicted_x - T(observed_x);
        residuals[1] = predicted_y - T(observed_y);
        return true;
    }

    // Factory to hide the construction of the CostFunction object from
    // the client code.
    static ceres::CostFunction* Create(const Vector2f observedPos, const Matrix3f cameraIntrinsics) {
        return (new ceres::AutoDiffCostFunction<SnavelyReprojectionError, 2, 6, 3>(
            new SnavelyReprojectionError(observedPos.x(), observedPos.y(), cameraIntrinsics)
        ));
    }

    double observed_x;
    double observed_y;
    Matrix3f cameraIntrinsics;
};


struct PoseOnlyReprojectionError {
    PoseOnlyReprojectionError(Vector2f observedPos, Matrix3f cameraIntrinsics, Vector4f worldPosh)
        : observed_pos(observedPos), cameraIntrinsics(cameraIntrinsics), world_posh(worldPosh) {
    }

    template <typename T>
    bool operator()(const T* const camera, T* residuals) const {
        const Eigen::Matrix<T, 3, 4> extr(camera);
        const Eigen::Matrix<T, 3, 3> rot = extr.block(0, 0, 3, 3);

        const Eigen::Matrix<T, 3, 1> p = (extr * world_posh.cast<T>());

        const Eigen::Matrix<T, 2, 1> predicted_pixel = (cameraIntrinsics.cast<T>() * p).hnormalized();
        const Eigen::Matrix<T, 2, 1> res = predicted_pixel - observed_pos.cast<T>();

        residuals[0] = res[0];
        residuals[1] = res[1];
        //apply loss based on characteristics of the rotation matrix: 1. det(rot)=1 2. rot.transpose() =rot.inverse()
        residuals[2] = ceres::abs(1.0 - rot.determinant());
        residuals[3] = (rot.transpose() - rot.inverse()).template lpNorm<1>();
        return true;
    }

    static ceres::CostFunction* Create(const Vector2f observedPos, const Matrix3f cameraIntrinsics,const Vector4f woldPosh) {
        return (new ceres::AutoDiffCostFunction<PoseOnlyReprojectionError, 4, 12>(
            new PoseOnlyReprojectionError(observedPos, cameraIntrinsics, woldPosh)));
    }

private:
    Vector2f observed_pos;
    Matrix3f cameraIntrinsics;
    Vector4f world_posh;
};


/**
 * BA optimizer - Abstract Base Class
 */
class BAOptimizer {
public:
    BAOptimizer() :
        m_nIterations(3)
        // ,m_cameraIntrinsics{ Eigen::Matrix3f::Identity() }
    { }

    void setNbOfIterations(unsigned nIterations) {
        m_nIterations = nIterations;
    }

    static Matrix3f RodToMat(const Eigen::Vector3d rotVec)
    {
        double angle = rotVec.norm();
        if (angle == 0) {
            return Matrix3f::Identity();
        }

        Eigen::Matrix3d rotVec_hat;
        rotVec_hat << 0, -rotVec(2), rotVec(1), rotVec(2), 0, -rotVec(0), -rotVec(1), rotVec(0), 0;

        return (Matrix3d::Identity() + ((sin(angle)/ angle) * rotVec_hat) + (((1.0 - cos(angle))/ (angle * angle)) * rotVec_hat * rotVec_hat)).cast<float>();
    }

protected:
    unsigned m_nIterations;
	Eigen::Matrix3f m_cameraIntrinsics;


    //void pruneCorrespondences(std::vector<Match>& matches) {
 
    //    // TODO: Invalidate the match based on a outlier metric
    //    if (acosf(sourceNormal.dot(targetNormal)) * 180.0f / M_PI > 60.0f) {
    //        match.idx = -1;
    //    }
    //}
    void removeOutlier(Frame* frame) {

        int keypointCount = frame->getKeypointCount();
        Matrix4f extr = frame->getPose().inverse();
        Matrix3f intr = frame->getIntrinsics();

        int numOutlier = 0;
        int numInlier = 0;

        for (int i = 0; i < keypointCount; i++) {
            KeyPoint* keyPoint = frame->getKeypoint(i);
            MapPoint* mapPoint = frame->getMapPoint(i);

            if (mapPoint) {
                //only process keypoints that have associated mappoints
                float chiThresh = 5.991;
                float sigmaFactor = 1.2;
                float invSigmaP = 1.0 / pow(1.2, keyPoint->octave);

                Vector2f keyPointPos;
                keyPointPos << keyPoint->pt.x, keyPoint->pt.y;

                Vector2f projPos = (intr * (extr * (mapPoint->getPosition().homogeneous())).hnormalized()).hnormalized();

                float squaredDist = (projPos - keyPointPos).norm();
                float chiSquare = squaredDist * invSigmaP;

                if (chiSquare > chiThresh) {
                    //mark keypoint as outlier for now and therefore exclude it from further optimizations
                    frame->setOutlier(i);
                    numOutlier++;
                }
                else {
                    //mark keypoint as inlier and therefore include it in further optimizations
                    frame->setInlier(i);
                    numInlier++;
                }
            }
        }

        cout << "Set " << numOutlier << " outliers and " << numInlier << " inliers after Optimization" << endl;
    }
};


/**
 * GlobalBA optimizer - using Ceres for optimization.
 */
class GlobalBAOptimizer : public BAOptimizer {
public:
    GlobalBAOptimizer() {}

    void optimizeCamerasAndMapPoints(SceneMap* optimizedMap) {

        // The initial estimate of Ts and Xs is given in the map
        //SceneMap optimizedMap = initialMap;


        // We optimize on all Cameras {rotation[3], translation[3]} and MapPoints {Vector3f}
        //SceneMap incrementMap = SceneMap();

        auto frames = optimizedMap->getKeyFrames();
        auto points = optimizedMap->getMapPoints();

        std::vector<Matrix<double, 3, 4>> optimizedExtr = std::vector<Matrix<double, 3, 4>>(frames.size());
        std::map<MapPoint*, Vector3d> optimizedPoints;

        // TODO optional filtering of correspondences (possibly partly done in the FeatureProcessor?)
        // pruneCorrespondences(matches);

        // Prepare BA constraints.
        ceres::Problem problem;
        prepareConstraints(frames, points, problem, optimizedExtr, optimizedPoints);

        // Configure options for the solver.
        ceres::Solver::Options options;
        configureSolver(options);

        cout << "Global BA with " << optimizedExtr.size() << " poses and " << optimizedPoints.size() << " map points." << endl;

        for (int i = 0; i < m_nIterations; ++i) {
            std::cout << "BA iteration " << i << " of " << m_nIterations << std::endl;
            clock_t begin = clock();
            // Run the solver (for one iteration).
            ceres::Solver::Summary summary;
            ceres::Solve(options, &problem, &summary);
            std::cout << summary.BriefReport() << std::endl;
            //std::cout << summary.FullReport() << std::endl;

            // Update the current/optimizedSceneMap with all cameras and MapPoints from the incrementMap
            // in GlobalBA this is done after the loop
            

            clock_t end = clock();
            double elapsedSecs = double(end - begin) / CLOCKS_PER_SEC;
            std::cout << "BAOptimization iteration completed in " << elapsedSecs << " seconds." << std::endl;
        }

        // Store result from optimizedPoses and optimizedPoints to the optimized SceneMap
        // for all mappoints from the original scenemap update thir position
        for (int i = 0; i < points.size(); ++i) {
            auto mappoint = points[i];

            Vector3f optPointPos = optimizedPoints.find(mappoint)->second.cast<float>();
            mappoint->setPosition(optPointPos);
        }
        // for all frames/cameras update their pose (assuming the same indexes in m_keyframes and optimizedPoses)
        for (int i = 0; i < frames.size(); ++i) {
            Matrix4f newExtr = Matrix4f::Identity();
            newExtr.block(0, 0, 3, 4) = optimizedExtr[i].cast<float>();
            frames.at(i)->setPose(newExtr.inverse());
        }

    }


private:
    
    void configureSolver(ceres::Solver::Options& options) {
        // Ceres options.
        options.trust_region_strategy_type = ceres::TrustRegionStrategyType::LEVENBERG_MARQUARDT;
        options.use_nonmonotonic_steps = false;
        options.linear_solver_type = ceres::DENSE_SCHUR; //DENSE_SCHUR advised; Ceres tutorial says that it is "well large for DENSE_QR anyways"
        options.minimizer_progress_to_stdout = 1;
        options.max_num_iterations = 300;
        options.num_threads = 4;
        options.logging_type = ceres::SILENT;
    }

    void prepareConstraints(const std::vector<Frame*> &frames, const std::vector<MapPoint*> &points, ceres::Problem& problem, std::vector<Matrix<double, 3, 4>>& optimizedExtr, std::map<MapPoint*, Vector3d>& optimizedPoints) const {

        for (int i = 0; i < points.size(); ++i) {
            auto point = points[i];

            Vector3d position = Vector3d(point->getPosition().cast<double>());

            optimizedPoints.insert(std::make_pair(point, position));
        }

        for (int i = 0; i < frames.size(); ++i) {
            auto frame = frames[i];
            auto visibleMapPoints = frame->getMapPoints();
            
            optimizedExtr[i] = frame->getPose().inverse().cast<double>().block(0, 0, 3, 4);

            for (int j = 0; j < visibleMapPoints.size(); ++j) {
                auto mapPoint = visibleMapPoints.at(j);

                //only process mappoints that were properly associated with keypoints and skip outliers
                if (mapPoint != nullptr && !frame->isOutlier(j)) {

                    Vector2f keypointPos = mapPoint->getCorresponding2DKeyPointPosition(frame);

                    ceres::CostFunction* cost_function = 
                        ReprojectionError::Create(keypointPos, frame->getIntrinsics());

                    // loss function (soft selection)
                    auto loss_function = new ceres::HuberLoss(1.0);
                    //expects double*; TODO investigate if it could improve performance by adding parameter blocks???
                    problem.AddResidualBlock(cost_function,
                        loss_function,
                        optimizedExtr[i].data(),
                        (optimizedPoints.find(mapPoint)->second).data());
                }
            }
        }
    }
};

/**
 * GlobalBA optimizer with optimizing angles for the frame/camera-pose - using Ceres for optimization.
 */
class GlobalBAOptimizerAngles : public BAOptimizer {
public:
    GlobalBAOptimizerAngles() {}

    void optimizeCamerasAndMapPoints(SceneMap* optimizedMap) {

        // The initial estimate of Ts and Xs is given in the map
        //SceneMap optimizedMap = initialMap;


        // We optimize on all Cameras {rotation[3], translation[3]} and MapPoints {Vector3f}
        //SceneMap incrementMap = SceneMap();

        auto frames = optimizedMap->getKeyFrames();
        auto points = optimizedMap->getMapPoints();
        for (int i = 0; i < m_nIterations; ++i) {

            std::vector<Matrix<double, 6, 1>> optimizedExtr = std::vector<Matrix<double, 6, 1>>(frames.size());
            std::map<MapPoint*, Vector3d> optimizedPoints;

            // TODO optional filtering of correspondences (possibly partly done in the FeatureProcessor?)
            // pruneCorrespondences(matches);

            // Prepare BA constraints.
            ceres::Problem problem;
            prepareConstraints(frames, points, problem, optimizedExtr, optimizedPoints);

            // Configure options for the solver.
            ceres::Solver::Options options;
            configureSolver(options);

            std::cout << "Global BA with " << optimizedExtr.size() << " poses and " << optimizedPoints.size() << " map points." << endl;

            std::cout << "BA iteration " << i << " of " << m_nIterations << std::endl;
            clock_t begin = clock();
            // Run the solver (for one iteration).
            ceres::Solver::Summary summary;
            ceres::Solve(options, &problem, &summary);
            std::cout << summary.BriefReport() << std::endl;
            //std::cout << summary.FullReport() << std::endl;

            // Update the current/optimizedSceneMap with all cameras and MapPoints from the incrementMap
            // in GlobalBA this is done after the loop


            clock_t end = clock();
            double elapsedSecs = double(end - begin) / CLOCKS_PER_SEC;
            std::cout << "BAOptimization iteration completed in " << elapsedSecs << " seconds." << std::endl;

            // Store result from optimizedPoses and optimizedPoints to the optimized SceneMap
            // for all mappoints from the original scenemap update thir position
            for (int i = 0; i < points.size(); ++i) {
                auto mappoint = points[i];

                Vector3f optPointPos = optimizedPoints.find(mappoint)->second.cast<float>();
                mappoint->setPosition(optPointPos);
            }
            // for all frames/cameras update their pose (assuming the same indexes in m_keyframes and optimizedPoses)
            for (int i = 0; i < frames.size(); ++i) {
                Matrix4f newExtr = Matrix4f::Identity();
                newExtr.block(0, 0, 3, 3) = RodToMat(optimizedExtr[i].block(0, 0, 3, 1));
                newExtr.block(0, 3, 3, 1) = optimizedExtr[i].block(3, 0, 3, 1).cast<float>();
                frames.at(i)->setPose(newExtr.inverse());
                //remove outlier from all frames
                removeOutlier(frames.at(i));
            }

        }
        // TODO remove cross-reference for outliers
        // TODO remove mappoints with less than two observations
    }


private:

    void configureSolver(ceres::Solver::Options& options) {
        // Ceres options.
        options.trust_region_strategy_type = ceres::TrustRegionStrategyType::LEVENBERG_MARQUARDT;
        options.use_nonmonotonic_steps = false;
        options.linear_solver_type = ceres::DENSE_SCHUR; //DENSE_SCHUR advised; Ceres tutorial says that it is "well large for DENSE_QR anyways"
        options.minimizer_progress_to_stdout = 1;
        options.max_num_iterations = 300;
        options.num_threads = 1;
        //options.logging_type = ceres::SILENT;
    }

    void prepareConstraints(const std::vector<Frame*>& frames, const std::vector<MapPoint*>& points, ceres::Problem& problem, std::vector<Matrix<double, 6, 1>>& optimizedExtr, std::map<MapPoint*, Vector3d>& optimizedPoints) const {

        for (int i = 0; i < points.size(); ++i) {
            auto point = points[i];

            Vector3d position = Vector3d(point->getPosition().cast<double>());

            optimizedPoints.insert(std::make_pair(point, position));
        }

        for (int i = 0; i < frames.size(); ++i) {
            auto frame = frames[i];
            auto visibleMapPoints = frame->getMapPoints();

            Matrix<double, 6, 1> camera = Matrix<double, 6, 1>::Identity();
            // camera[0,1,2] are the angle-axis rotation as a Rodrigues’ axis-angle vector
            Matrix4f pose = frame->getPose().inverse();
            Matrix3f rotm = pose.block(0, 0, 3, 3);
            Vector3d retmat = MatToRod(rotm);
            camera.block(0, 0, 3, 1) = MatToRod(rotm); //as a Rodrigues’ axis-angle vector
            // camera[3,4,5] are the translation
            camera.block(3, 0, 3, 1) = pose.block(0, 3, 3, 1).cast<double>();
            std::cout << camera << endl;

            optimizedExtr[i] = camera;// frame->getPose().inverse().cast<double>().block(0, 0, 3, 4);

            for (int j = 0; j < visibleMapPoints.size(); ++j) {
                auto mapPoint = visibleMapPoints.at(j);

                //only process mappoints that were properly associated with keypoints and skip outliers
                if (mapPoint != nullptr && !frame->isOutlier(j)) {

                    Vector2f keypointPos = mapPoint->getCorresponding2DKeyPointPosition(frame);

                    ceres::CostFunction* cost_function = 
                        SnavelyReprojectionError::Create(keypointPos, frame->getIntrinsics());
                    // loss function (soft selection)
                    auto loss_function = new ceres::HuberLoss(1.0);
                    //expects double*; TODO investigate if it could improve performance by adding parameter blocks???
                    problem.AddResidualBlock(cost_function,
                        loss_function,
                        optimizedExtr[i].data(),
                        (optimizedPoints.find(mapPoint)->second).data());
                }
            }

        }
    }
};

class MotionOnlyBAOptimizer : public BAOptimizer {
public:
    MotionOnlyBAOptimizer() {}

    void optimizeCameraPose(Frame* frame) {
        
        auto points = frame->getMapPoints();

        for (int i = 0; i < m_nIterations; ++i) {

            Matrix<double, 3, 4> optimizedExtr;
            std::map<MapPoint*, Vector3d> optimizedPoints;

            // TODO optional filtering of correspondences (possibly partly done in the FeatureProcessor?)
            // pruneCorrespondences(matches);
        
            // Prepare BA constraints
        
            ceres::Problem problem;
            prepareConstraints(frame, points, problem, optimizedExtr, optimizedPoints);

            // Configure options for the solver.
            ceres::Solver::Options options;
            configureSolver(options);

            cout << "Motion only BA with " << problem.NumResidualBlocks() << " map points." << endl;

            // Run the solver (for one iteration).
            ceres::Solver::Summary summary;
            ceres::Solve(options, &problem, &summary);
            std::cout << summary.BriefReport() << std::endl;
            //std::cout << summary.FullReport() << std::endl;

            // Update the frame position with the optimized result
            Matrix4f newPose = Matrix4f::Identity();
            newPose.block(0, 0, 3, 4) = optimizedExtr.cast<float>();
            frame->setPose(newPose.inverse());

            removeOutlier(frame);
        }    
    }


private:

    void configureSolver(ceres::Solver::Options& options) {
        // Ceres options.
        options.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
        options.use_nonmonotonic_steps = false;
        options.linear_solver_type = ceres::DENSE_SCHUR; //DENSE_SCHUR advised; Ceres tutorial says that it is "well large for DENSE_QR anyways"
        options.minimizer_progress_to_stdout = 1;
        options.max_num_iterations = 20;
        options.num_threads = 4;
        options.logging_type = ceres::SILENT;
    }

    void prepareConstraints(Frame* frame, const std::vector<MapPoint*>& points, ceres::Problem& problem, Matrix<double, 3, 4>& optimizedExtr, std::map<MapPoint*, Vector3d>& optimizedPoints) const {

        optimizedExtr = frame->getPose().inverse().cast<double>().block(0, 0, 3, 4);        

        for (int j = 0; j < points.size(); ++j) {
            auto mapPoint = points.at(j);

            //only process mappoints that were properly associated with keypoints and skip outliers
            if (mapPoint != nullptr && !frame->isOutlier(j)) {

                Vector3d pointPos = Vector3d(mapPoint->getPosition().cast<double>());
                optimizedPoints.insert(std::make_pair(mapPoint, pointPos));

                Vector2f keypointPos = mapPoint->getCorresponding2DKeyPointPosition(frame);

                ceres::CostFunction* cost_function = PoseOnlyReprojectionError::Create(keypointPos, frame->getIntrinsics(), mapPoint->getPosition().homogeneous());

                // loss function (soft selection)
                auto loss_function = new ceres::HuberLoss(sqrt(5.991));
                //expects double*; TODO investigate if it could improve performance by adding parameter blocks???
                problem.AddResidualBlock(cost_function, loss_function, optimizedExtr.data());
            }
        }

    }
};
