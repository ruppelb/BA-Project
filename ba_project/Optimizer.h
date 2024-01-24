#pragma once

#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include "Frame.h"
#include "SceneMap.h"
#include "SfMHelper.h"


static Matrix3f RodToMat(const Eigen::Vector3d rotVec)
{
    double angle = rotVec.norm();
    if (angle == 0) {
        return Matrix3f::Identity();
    }

    Eigen::Matrix3d rotVec_hat;
    rotVec_hat << 0, -rotVec(2), rotVec(1), rotVec(2), 0, -rotVec(0), -rotVec(1), rotVec(0), 0;

    return (Matrix3d::Identity() + ((sin(angle) / angle) * rotVec_hat) + (((1.0 - cos(angle)) / (angle * angle)) * rotVec_hat * rotVec_hat)).cast<float>();
}

template <typename T>
static inline void RodToMatCeres(const Eigen::Matrix<T, 3, 1>& rotVec, Eigen::Matrix<T, 3, 3>* rotMat)
{
    T angle = rotVec.template lpNorm<2>();
    if (angle == T(0)) {
        *rotMat =  (Matrix<T, 3, 3>::Identity());
        return;
    }

    Eigen::Matrix<T, 3, 3> rotVec_hat;
    rotVec_hat << T(0), -rotVec(2), rotVec(1), rotVec(2), T(0), -rotVec(0), -rotVec(1), rotVec(0), T(0);

    *rotMat = (Matrix<T, 3, 3>::Identity() + ((ceres::sin(angle) / angle) * rotVec_hat) + (((T(1.0) - ceres::cos(angle)) / (angle * angle)) * rotVec_hat * rotVec_hat));
}

static Vector3d MatToRod(const Eigen::Matrix3f rotMat)
{
    Matrix3d drotMat = rotMat.cast<double>();
    double angle = acos((drotMat.trace() - 1.0) / 2.0);
    if (angle == 0.0) {// || angle != angle) {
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
struct AngleReprojectionError {
    AngleReprojectionError(Vector2f observedPos, Matrix3f cameraIntrinsics)
        : observed_pos(observedPos), cameraIntrinsics(cameraIntrinsics) {}

    template <typename T>
    bool operator()(const T* const camera,
        const T* const point,
        T* residuals) const {
        //cout << "c \n" << Matrix<T, 6, 1>(camera) << endl;
        //cout << "ci \n" << cameraIntrinsics << endl;

        Matrix<T, 6, 1> cameraE(camera);
        Matrix<T, 3, 1> rotE(cameraE.block(0, 0, 3, 1));
        Matrix<T, 3, 3> MatE;
        RodToMatCeres(rotE, &MatE);
        Eigen::Matrix<T, 3, 4> extr;
        extr.block(0, 0, 3, 3) = MatE;
        extr.block(0, 3, 3, 1) = cameraE.block(3, 0, 3, 1);
        const Eigen::Matrix<T, 3, 3> rot = extr.block(0, 0, 3, 3);
        const Eigen::Matrix<T, 4, 1> pos{ point[0], point[1], point[2], T(1.0) };
        const Eigen::Matrix<T, 3, 1> p = extr * pos;
        const Eigen::Matrix<T, 2, 1> predicted_pixel = (cameraIntrinsics.cast<T>() * p).hnormalized();
        // The error is the difference between the predicted and observed position.
        const Eigen::Matrix<T, 2, 1> res = predicted_pixel - observed_pos.cast<T>();
        residuals[0] = res[0];
        residuals[1] = res[1];
        return true;
    }

    // Factory to hide the construction of the CostFunction object from
    // the client code.
    static ceres::CostFunction* Create(const Vector2f observedPos, const Matrix3f cameraIntrinsics) {
        return (new ceres::AutoDiffCostFunction<AngleReprojectionError, 2, 6, 3>(
            new AngleReprojectionError(observedPos, cameraIntrinsics)
        ));
    }

    Vector2f observed_pos;
    Matrix3f cameraIntrinsics;
};

struct PoseOnlyReprojectionError {
    PoseOnlyReprojectionError(Vector2f observedPos, Matrix3f cameraIntrinsics, Vector4f worldPosh)
        : observed_pos(observedPos), cameraIntrinsics(cameraIntrinsics), world_posh(worldPosh) {
    }

    template <typename T>
    bool operator()(const T* const camera, T* residuals) const {

        const Matrix<T, 3, 4> extr(camera);
        const Eigen::Matrix<T, 3, 1> p = (extr * world_posh.cast<T>());

        const Eigen::Matrix<T, 2, 1> predicted_pixel = (cameraIntrinsics.cast<T>() * p).hnormalized();
        const Eigen::Matrix<T, 2, 1> res = predicted_pixel - observed_pos.cast<T>();

        residuals[0] = res[0];
        residuals[1] = res[1];
        return true;
    }

    static ceres::CostFunction* Create(const Vector2f observedPos, const Matrix3f cameraIntrinsics, const Vector4f woldPosh) {
        return (new ceres::AutoDiffCostFunction<PoseOnlyReprojectionError, 4, 12>(
            new PoseOnlyReprojectionError(observedPos, cameraIntrinsics, woldPosh)));
    }

private:
    Vector2f observed_pos;
    Matrix3f cameraIntrinsics;
    Vector4f world_posh;
};

struct PoseOnlyAngleReprojectionError {
    PoseOnlyAngleReprojectionError(Vector2f observedPos, Matrix3f cameraIntrinsics, Vector4f worldPosh)
        : observed_pos(observedPos), cameraIntrinsics(cameraIntrinsics), world_posh(worldPosh) {
    }

    template <typename T>
    bool operator()(const T* const camera, T* residuals) const {

        Matrix<T, 6, 1> cameraE(camera);
        Matrix<T, 3, 1> rotE(cameraE.block(0, 0, 3, 1));
        Matrix<T, 3, 3> MatE;
        RodToMatCeres(rotE, &MatE);
        Eigen::Matrix<T, 3, 4> extr;
        extr.block(0, 0, 3, 3) = MatE;
        extr.block(0, 3, 3, 1) = cameraE.block(3, 0, 3, 1);
        const Eigen::Matrix<T, 3, 3> rot = extr.block(0, 0, 3, 3);

        const Eigen::Matrix<T, 3, 1> p = (extr * world_posh.cast<T>());

        const Eigen::Matrix<T, 2, 1> predicted_pixel = (cameraIntrinsics.cast<T>() * p).hnormalized();
        const Eigen::Matrix<T, 2, 1> res = predicted_pixel - observed_pos.cast<T>();

        residuals[0] = res[0];
        residuals[1] = res[1];
        return true;
    }

    static ceres::CostFunction* Create(const Vector2f observedPos, const Matrix3f cameraIntrinsics,const Vector4f woldPosh) {
        return (new ceres::AutoDiffCostFunction<PoseOnlyAngleReprojectionError, 2, 6>(
            new PoseOnlyAngleReprojectionError(observedPos, cameraIntrinsics, woldPosh)));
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

protected:
    unsigned m_nIterations;
	Eigen::Matrix3f m_cameraIntrinsics;


    void removeOutlier(Frame* frame);
    void configureSolver(ceres::Solver::Options& options);
};


/**
 * GlobalBA optimizer - using Ceres for optimization.
 */
class GlobalBAOptimizer : public BAOptimizer {
public:
    GlobalBAOptimizer() {}

    void optimizeCamerasAndMapPoints(SceneMap* optimizedMap);
private:
    void prepareConstraints(const std::vector<Frame*>& frames, const std::vector<MapPoint*>& points, 
        ceres::Problem& problem, std::vector<Matrix<double, 3, 4>>& optimizedExtr, std::map<MapPoint*,
        Vector3d>& optimizedPoints) const;
};

/**
 * GlobalBA optimizer with optimizing angles for the frame/camera-pose - using Ceres for optimization.
 */
class GlobalBAOptimizerAngles : public BAOptimizer {
public:
    GlobalBAOptimizerAngles() {}

    void optimizeCamerasAndMapPoints(SceneMap* optimizedMap);
private:
    void prepareConstraints(const std::vector<Frame*>& frames, const std::vector<MapPoint*>& points, 
        ceres::Problem& problem, std::vector<Matrix<double, 6, 1>>& optimizedExtr, std::map<MapPoint*, 
        Vector3d>& optimizedPoints) const;
};

class MotionOnlyBAOptimizer : public BAOptimizer {
public:
    MotionOnlyBAOptimizer() {}

    void optimizeCameraPose(Frame* frame);
private:
    //void configureSolver(ceres::Solver::Options& options);
    void prepareConstraints(Frame* frame, const std::vector<MapPoint*>& points,
        ceres::Problem& problem, Matrix<double, 3, 4>& optimizedExtr, std::map<MapPoint*,
        Vector3d>& optimizedPoints) const;
};

//TODO has a problem with nand again; optimizer or error problem?
class MotionOnlyBAOptimizerAngles : public BAOptimizer {
public:
    MotionOnlyBAOptimizerAngles() {}

    void optimizeCameraPose(Frame* frame);
private:
    //void configureSolver(ceres::Solver::Options& options);
    void prepareConstraints(Frame* frame, const std::vector<MapPoint*>& points,
        ceres::Problem& problem, Matrix<double, 6, 1>& optimizedExtr, std::map<MapPoint*,
        Vector3d>& optimizedPoints) const;
};
