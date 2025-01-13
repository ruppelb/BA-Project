#include "SfMHelper.h"

using namespace cv;


SfMHelper* SfMHelper::inst_ = NULL;

SfMHelper* SfMHelper::getInstance()
{
    if (inst_ == NULL) {
        inst_ = new SfMHelper();
    }
    return (inst_);
}

void SfMHelper::estimatePoseUsingPnP(std::shared_ptr<Frame> frame)
{
    // convert data to opencv
    std::vector<cv::Point3f> objectPoints;
    std::vector<cv::Point2f> imagePoints;

    // loop through all map points in frame by index, add them to object points and image points if not an outlier, otherwise skip, make sure to adjust index accordingly
    std::map<int, int> pnp_to_frame_points;
    // get map points from frame

    int pnp_index = 0;
    for (int i = 0; i < frame->getKeypointCount(); i++)
    {
        if (!frame->isOutlier(i) && frame->getMapPoint(i))
        {
            pnp_to_frame_points[pnp_index] = i;
            pnp_index++;
            Eigen::Vector3f objectPointEigen = frame->getMapPoint(i)->getPosition();
            cv::Point3f objectPointCV(objectPointEigen.x(), objectPointEigen.y(), objectPointEigen.z());
            objectPoints.push_back(objectPointCV);

            Eigen::Vector2f imagePointEigen = frame->getMapPoint(i)->getCorresponding2DKeyPointPosition(frame);
            cv::Point2f imagePointCV(imagePointEigen.x(), imagePointEigen.y());
            imagePoints.push_back(imagePointCV);
        }
    }

    //std::cout << "Image Points: " << imagePoints.size() << "; Object Points: " << objectPoints.size() << " objectPoints." << std::endl;

    //if no points are inliers or we have fewer than 6 2d-3d correspondences, just keep constant speed assumption
    if (objectPoints.empty() || imagePoints.empty() || imagePoints.size() <= 6)
    {
        return;
    }

    cv::Mat cvintrinsics;
    cv::eigen2cv(frame->getIntrinsics(), cvintrinsics);

    // SolvePnP
    cv::Mat distCoeffs = cv::Mat::zeros(4, 1, CV_32F);
    cv::Mat rvec;
    cv::Mat tvec = cv::Mat(3, 1, CV_32F);

    // initialize rvec, tvec with intitial pose estimate
    Matrix4f initialExtr = frame->getPose().inverse();
    Eigen::Matrix3f rot = initialExtr.block(0, 0, 3, 3);
    Vector3f trans = initialExtr.block(0, 3, 3, 1);
    tvec.at<float>(0) = trans.x();
    tvec.at<float>(1) = trans.y();
    tvec.at<float>(2) = trans.z();

    cv::Mat rotMat;
    cv::eigen2cv(rot, rotMat);
    cv::Rodrigues(rotMat, rvec);

    std::vector<int> inliers;
    //bool success = cv::solvePnPRansac(objectPoints, imagePoints, cvintrinsics, distCoeffs, rvec, tvec, true, 1000, 8.0, 0.99, inliers);//, SOLVEPNP_ITERATIVE);
    bool success = cv::solvePnP(objectPoints, imagePoints, cvintrinsics, distCoeffs, rvec, tvec, true);

    //due to a bug with solvepnp, we sometimes observe huge normes. Avoid this by just keeping constant speed assumption
    float norm = cv::norm(tvec, cv::NORM_L2);
    if (norm >= 1.)
    {
        return;
    }

    if (success)
    {
        int inlierCount = 0;
        for (int i = 0; i < inliers.size(); i++)
        {
            if (inliers[i] == 0)
            {
                // convert index from pnp to frame
                int frame_index = pnp_to_frame_points[i];
                //frame->setOutlier(frame_index);
            }
            else {
                inlierCount++;
            }
        }
        cv::Mat rotationMatrix;
        cv::Rodrigues(rvec, rotationMatrix);

        Matrix4f eigenMatrix = convertToMatrix4f(rotationMatrix, tvec);

        frame->setPose(eigenMatrix.inverse());
    }
}

void SfMHelper::estimatePoseUsingBA(std::shared_ptr<Frame>frame)
{
    //cout << "Initial Pose \n" << frame->getPose() << endl;
    
    // optimize pose with motion only BA
    MotionOnlyBAOptimizerAngles optimizer = MotionOnlyBAOptimizerAngles();
    optimizer.setNbOfIterations(4);
    optimizer.setNbOfMaxItPerBA(40); //20
    optimizer.optimizeCameraPose(frame);

    //cout << "Optimized Pose \n" << frame->getPose() << endl;
}

void SfMHelper::estimatePoseUsingGT(std::shared_ptr<Frame> frame)
{
    Eigen::Matrix4f swapMatrix = Eigen::Matrix4f::Identity();

    // Swap the dimensions: x -> -y, y -> -x, z -> z
    swapMatrix(0, 0) = 0.0;
    swapMatrix(1, 0) = -1.0;
    swapMatrix(2, 0) = 0.0;

    swapMatrix(0, 1) = -1.0;
    swapMatrix(1, 1) = 0.0;
    swapMatrix(2, 1) = 0.0;

    swapMatrix(1, 2) = 0.;
    swapMatrix(0, 2) = 0.;
    swapMatrix(2, 2) = 1.0;

    //TODO: Fix coordinate system (resulting coordinates from cam2 to cam1 are with respect to world coordinate axis, tried to fix with swapmatrix but not working correctly)

    //frame->setPose(swapMatrix * m_map->getKeyFrames()[0]->getGTPose().inverse() * frame->getGTPose() * swapMatrix);
    frame->setPose(m_map->getKeyFrames()[0]->getGTPose().inverse() * frame->getGTPose());
}

void SfMHelper::setPoseEstimationType(EstimationType type)
{
    estimation = type;
}

void SfMHelper::setMap(SceneMap* map)
{
    m_map = map;
}

void SfMHelper::estimatePose(std::shared_ptr<Frame>frame, std::shared_ptr<Frame> lastFrame, std::vector<cv::DMatch>* matches)
{
    switch (estimation)
    {
    case PNP:
        {   
            estimatePoseUsingPnP(frame);
        }
    break;
        case BA:
        {
            estimatePoseUsingBA(frame);
        }
        break;
    case EssentialOrHomography:
        {
            Matrix4f pose = Matrix4f::Identity();
            std::vector<bool> mask;
            if (recoverPose(lastFrame, frame, matches, pose, mask)) {
                frame->setPose(lastFrame->getPose() * pose);
            }
            else {
                //For now just keep constant speed in case it fails
            }
        }
        break;
    case GT:
        {
            estimatePoseUsingGT(frame);
        }
        break;
    default:
        break;
    }
}

Matrix4f SfMHelper::setUpDebugCam(std::vector<cv::Point3f> p3d, std::vector<Point2f> &points1, std::vector<Point2f> &points2, cv::Mat &intr)
{
    points1.clear();
    points2.clear();

    float f = 100, w = 640, h = 480;

    intr = cv::Mat(3, 3, CV_64FC1);
    intr.at<double>(0, 0) = f;
    intr.at<double>(0, 1) = 0.0;
    intr.at<double>(0, 2) = w / 2;
    intr.at<double>(1, 0) = 0.0;
    intr.at<double>(1, 1) = f;
    intr.at<double>(1, 2) = h / 2;
    intr.at<double>(2, 0) = 0.;
    intr.at<double>(2, 1) = 0.;
    intr.at<double>(2, 2) = 1;

    // set transformation from 1st to 2nd camera (assume K is unchanged)
    cv::Mat1f rvecDeg = (cv::Mat1f(3, 1) << 45, 0, 0);
    cv::Mat1f t = (cv::Mat1f(3, 1) << 0, 0, 1);

    cv::Mat rMat;
    cv::Rodrigues(rvecDeg * CV_PI / 180, rMat);
    // std::cout << "-------------------------------------------\n";
    // std::cout << "Ground truth:\n";

    // std::cout << "K = \n" << intr << std::endl << std::endl;
    Matrix4f extr = convertToMatrix4f(rMat, t);
    // cout << extr.inverse() << endl;

    // project on both cameras
    cv::projectPoints(p3d,
                      cv::Mat1d::zeros(3, 1),
                      cv::Mat1d::zeros(3, 1),
                      intr,
                      cv::Mat(),
                      points1);

    cv::projectPoints(p3d,
                      rvecDeg * CV_PI / 180,
                      t,
                      intr,
                      cv::Mat(),
                      points2);
    return extr;
}

void SfMHelper::searchInNeighbors(std::shared_ptr<Frame>frame, FeatureProcessor *fp,  int numNeighbors)
{
    float chiThresh = 5.991;
    float sigmaFactor = 1.2;
    std::vector<std::shared_ptr<Frame>> allNeighbors;
    // get best covisibility frames
    std::vector<std::shared_ptr<Frame>> covisibleFrames = frame->getBestCovisibilityFrames(numNeighbors);
    allNeighbors.insert(allNeighbors.begin(), covisibleFrames.begin(), covisibleFrames.end());

    // also look in neighbors of best covisible frames
    for (int i = 0; i < covisibleFrames.size(); i++)
    {

        std::vector<std::shared_ptr<Frame>> ccFrames = covisibleFrames[i]->getBestCovisibilityFrames(5);

        for (int j = 0; j < ccFrames.size(); j++)
        {
            std::shared_ptr<Frame>covisibleFrame = ccFrames[j];

            if (covisibleFrame == frame)
                continue;

            if (std::find(allNeighbors.begin(), allNeighbors.end(), covisibleFrame) == allNeighbors.end())
            {
                // insert to
                allNeighbors.push_back(covisibleFrame);
            }
        }
    }

    int triaCount = 0;
    int validTriangulations = 0;
    int fusedCount = 0;
    int transferredToFrame = 0;
    int transferredToNeighbor = 0;
    for (int i = 0; i < allNeighbors.size(); i++)
    {
        std::shared_ptr<Frame>neighbor = allNeighbors[i];

        // compute matches
        std::vector<cv::DMatch> matches = fp->matchFeatures(frame, neighbor);

        std::vector<DMatch> triangulateMatches;

        // process matches
        for (int j = 0; j < matches.size(); j++)
        {
            DMatch match = matches[j];

            int indFrame = match.queryIdx;
            int indNeighbor = match.trainIdx;

            //if (!frame->isOutlier(indFrame) && !neighbor->isOutlier(indNeighbor))
            //{

                std::shared_ptr<MapPoint>frameMP = frame->getMapPoint(indFrame);
                std::shared_ptr<MapPoint>neighborMP = neighbor->getMapPoint(indNeighbor);
                // no points associated => triangulate new point
                if (!frameMP && !neighborMP)
                {

                    triangulateMatches.push_back(match);
                    triaCount++;
                }
                else if (!frameMP && neighborMP)
                {

                    // check if valid connection
                    KeyPoint *keypoint = frame->getKeypoint(indFrame);

                    Vector3f camCoord = (frame->getPose().inverse() * neighborMP->getPosition().homogeneous()).hnormalized();

                    // check z positive
                    if (camCoord.z() <= 0.)
                    {
                        continue;
                    }

                    Vector2f pixel = (frame->getIntrinsics() * camCoord).hnormalized();

                    // check image bounds
                    if (pixel.x() < 0 || pixel.x() >= frame->getWidth() || pixel.y() < 0 || pixel.y() >= frame->getHeight())
                    {
                        continue;
                    }

                    float invSigmaP = 1.0 / pow(1.2, keypoint->octave);
                    Vector2f pointObs = Vector2f(keypoint->pt.x, keypoint->pt.y);
                    float squaredDist = (pixel - pointObs).norm();

                    float chiSquare = squaredDist * invSigmaP;

                    // check reprojection error
                    if (chiSquare > chiThresh)
                    {
                        continue;
                    }

                    // check viewing angle (we want smaller than 60 degrees)
                    Vector3f worldDir = (neighborMP->getPosition() - frame->getWorldPos()).normalized();
                    Vector3f viewingNormal = neighborMP->getViewingDirection();

                    if (worldDir.dot(viewingNormal) < 0.5)
                    {
                        continue;
                    }

                    // check if depth bounds mappoint is inside the scale pyramid of the points reference frame
                    float worldDist = (neighborMP->getPosition() - frame->getWorldPos()).norm();
                    float minDist = neighborMP->getMinDistance();
                    float maxDist = neighborMP->getMaxDistance();
                    if (worldDist > maxDist || worldDist < minDist)
                    {
                        continue;
                    }

                    // check if neighborMP is not already observed by frame
                    if (!neighborMP->isObservedBy(frame))
                    {
                        // neighborMP has associated map point => add reference to frameMP

                        // check descriptor distance of point
                        float distMapPoint = norm(frame->getDescriptor(match.queryIdx), neighborMP->getDescriptor(), NORM_L2);

                        if (distMapPoint < m_thLow)
                        {
                            neighborMP->addObservation(frame, indFrame);
                            frame->addAssociatedMapPoint(indFrame, neighborMP);
                            transferredToFrame++;
                        }
                    }
                    else
                    {
                        // check descriptor distance to MP of both observations
                        int indObserved = neighborMP->getObservedIndex(frame);
                        cv::Mat descObserved = frame->getDescriptor(indObserved);
                        cv::Mat descMatched = frame->getDescriptor(indFrame);

                        float distObserved = norm(descObserved, neighborMP->getDescriptor(), NORM_L2);
                        float distMatched = norm(descMatched, neighborMP->getDescriptor(), NORM_L2);

                        // only update if new match is better than old
                        if (distMatched < distObserved)
                        {
                            // reassign match in keyframe
                            frame->eraseAssociatedMapPoint(indObserved);
                            frame->addAssociatedMapPoint(indFrame, neighborMP);

                            // reassign match in mapPoint
                            neighborMP->replaceObservation(frame, indFrame);
                            transferredToFrame++;
                        }
                    }
                }
                else if (!neighborMP && frameMP)
                {

                    // check if valid connection
                    KeyPoint *keypoint = neighbor->getKeypoint(indNeighbor);

                    Vector3f camCoord = (neighbor->getPose().inverse() * frameMP->getPosition().homogeneous()).hnormalized();

                    // check z positive
                    if (camCoord.z() <= 0.)
                    {
                        continue;
                    }

                    Vector2f pixel = (neighbor->getIntrinsics() * camCoord).hnormalized();

                    // check image bounds
                    if (pixel.x() < 0 || pixel.x() >= neighbor->getWidth() || pixel.y() < 0 || pixel.y() >= neighbor->getHeight())
                    {
                        continue;
                    }

                    float invSigmaP = 1.0 / pow(1.2, keypoint->octave);
                    Vector2f pointObs = Vector2f(keypoint->pt.x, keypoint->pt.y);
                    float squaredDist = (pixel - pointObs).norm();

                    float chiSquare = squaredDist * invSigmaP;

                    // check reprojection error
                    if (chiSquare > chiThresh)
                    {
                        continue;
                    }

                    // check viewing angle (we want smaller than 60 degrees)
                    Vector3f worldDir = (frameMP->getPosition() - neighbor->getWorldPos()).normalized();
                    Vector3f viewingNormal = frameMP->getViewingDirection();

                    if (worldDir.dot(viewingNormal) < 0.5)
                    {
                        continue;
                    }

                    // check if depth bounds mappoint is inside the scale pyramid of the points reference frame
                    float worldDist = (frameMP->getPosition() - neighbor->getWorldPos()).norm();
                    float minDist = frameMP->getMinDistance();
                    float maxDist = frameMP->getMaxDistance();
                    if (worldDist > maxDist || worldDist < minDist)
                    {
                        continue;
                    }

                    // check if frameMP is not already observed by neighbor
                    if (!frameMP->isObservedBy(neighbor))
                    {
                        // frameMP has associated map point => add reference to neighborMP

                        // check descriptor distance of point
                        float distMapPoint = norm(frameMP->getDescriptor(), neighbor->getDescriptor(match.trainIdx), NORM_L2);

                        if (distMapPoint < m_thLow)
                        {
                            frameMP->addObservation(neighbor, indNeighbor);
                            neighbor->addAssociatedMapPoint(indNeighbor, frameMP);
                            transferredToNeighbor++;
                        }
                    }
                    else
                    {
                        // check descriptor distance to MP of both observations
                        int indObserved = frameMP->getObservedIndex(neighbor);
                        cv::Mat descObserved = neighbor->getDescriptor(indObserved);
                        cv::Mat descMatched = neighbor->getDescriptor(indNeighbor);

                        float distObserved = norm(descObserved, frameMP->getDescriptor(), NORM_L2);
                        float distMatched = norm(descMatched, frameMP->getDescriptor(), NORM_L2);

                        // only update if new match is better than old
                        if (distMatched < distObserved)
                        {
                            // reassign match in keyframe
                            neighbor->eraseAssociatedMapPoint(indObserved);
                            neighbor->addAssociatedMapPoint(indNeighbor, frameMP);

                            // reassign match in mapPoint
                            frameMP->replaceObservation(neighbor, indNeighbor);
                            transferredToNeighbor++;
                        }
                    }
                }
                else
                {
                    // both points associated => fuse map points: keep point with more observations and transfer observations to other
                    // Check viewing direction compatible
                    Vector3f viewDirFrame = frameMP->getViewingDirection();
                    Vector3f viewDirNeighbor = neighborMP->getViewingDirection();

                    if (viewDirFrame.dot(viewDirNeighbor) < 0.0)
                    {
                        continue;
                    }

                    // check descriptor distance
                    float descDist = norm(frameMP->getDescriptor(), neighborMP->getDescriptor(), NORM_L2);
                    if (descDist < 0.3)
                    {
                        if (frameMP->getNumObserved() > neighborMP->getNumObserved())
                        {
                            if (neighborMP->fuse(frameMP))
                            {
                                m_map->eraseMapPoint(neighborMP);
                            }
                        }
                        else
                        {
                            if (frameMP->fuse(neighborMP))
                            {
                                m_map->eraseMapPoint(frameMP);
                            }
                        }

                        fusedCount++;
                    }
                }
           // }
        }

        /*
        // triangulate points
        if (triangulateMatches.size() > 0)
        {
            validTriangulations += triangulatePoints(frame, neighbor, &triangulateMatches);
        }*/
    }

    //cout << "#Triangulated: " << validTriangulations << " of " << triaCount << endl;
    //cout << "#Fused: " << fusedCount << endl;
    //cout << "#Transferred to frame: " << transferredToFrame << endl;
    //cout << "#Transferred to neighbor: " << transferredToNeighbor << endl;

    frame->updateCovisibilityGraph();
}

bool SfMHelper::recoverPose(std::shared_ptr<Frame>frame1, std::shared_ptr<Frame>frame2, std::vector<DMatch> *matches, Matrix4f &pose, std::vector<bool>& mask)
{
    mask = std::vector<bool>(matches->size(), false);

    // init values for scoring (similar to the way orb slam does it)
    double sigma = 1.0;
    const double th = 3.841;
    const double thScore = 5.991;
    const double invSigmaSquare = 1.0 / (sigma * sigma);

    // Extract matched keypoints from both frames
    std::vector<KeyPoint> keypoints1 = frame1->getKeypoints();
    std::vector<KeyPoint> keypoints2 = frame2->getKeypoints();

    // Convert keypoints to Point2f
    std::vector<Point2f> points1, points2;

    for (int i = 0; i < matches->size(); i++)
    {
        DMatch match = (*matches)[i];
        points1.push_back(keypoints1[match.queryIdx].pt);
        points2.push_back(keypoints2[match.trainIdx].pt);
    }

    cv::Mat intrinsicMatrix;
    cv::eigen2cv(frame1->getIntrinsics(), intrinsicMatrix);
    intrinsicMatrix.convertTo(intrinsicMatrix, CV_64FC1);

    // std::vector<cv::Point3f> p3d{ {0, 0, 10},{1, 0, 10},{2, 0, 10}, {100, 0, 10},{0, 1, 10},{0, 2, 10},{0, 100, 10},{1, 1, 10},{2, 2, 10},{100, 100, 10} };
    // setUpDebugCam(p3d,points1, points2, intrinsicMatrix);

    // compute fundamental mat
    // mask indicates inliers/outliers for recovered pose
    cv::Mat maskH, maskE;
    // Calculate the Essential Matrix
    cv::Mat essentialMat = cv::findEssentialMat(points1, points2, intrinsicMatrix, RANSAC, 0.999, 1.0, maskE);

    // cv::Mat fundamentalMat = cv::findFundamentalMat(points2, points1, maskF, RANSAC,0.1,0.99);
    // compute homography
    cv::Mat homographyMat = cv::findHomography(points1, points2, RANSAC, 1.0, maskH, 2000, 0.999);

    // compute average reprojection error as heuristic
    std::vector<cv::Point2f> HReprojection12(points1.size());
    cv::perspectiveTransform(points1, HReprojection12, homographyMat);
    std::vector<cv::Point2f> HReprojection21(points2.size());
    cv::perspectiveTransform(points2, HReprojection21, homographyMat.inv());

    double homographyScore = 0.;

    int HInl = 0;
    for (size_t i = 0; i < points1.size(); i++)
    {
        // only consider inliers
        if (maskH.at<bool>(i, 0))
        {
            // squared distance
            double sqrDst1 = (points2[i] - HReprojection12[i]).ddot(points2[i] - HReprojection12[i]);
            double sqrDst2 = (points1[i] - HReprojection21[i]).ddot((points1[i] - HReprojection21[i]));

            double chiSquare1 = sqrDst1 * invSigmaSquare;
            double chiSquare2 = sqrDst2 * invSigmaSquare;

            if (chiSquare1 > thScore)
            {
                // mark as additional outlier
                maskH.at<bool>(i, 0) = false;
            }
            else
            {
                homographyScore += thScore - chiSquare1;
            }

            if (chiSquare2 > thScore)
            {
                // mark as additional outlier
                maskH.at<bool>(i, 0) = false;
            }
            else
            {
                homographyScore += thScore - chiSquare2;
            }

            // if still inlier count it
            if (maskH.at<bool>(i, 0))
            {
                HInl++;
            }
        }
    }

    //std::cout << "Homography Inlier: " << HInl << " Homography score: " << homographyScore << endl;

    cv::Mat fundamentalMat = intrinsicMatrix.inv().t() * essentialMat * intrinsicMatrix.inv();
    std::vector<cv::Point3f> FEpiline12(points1.size());
    cv::computeCorrespondEpilines(points1, 1, fundamentalMat, FEpiline12);
    std::vector<cv::Point3f> FEpiline21(points2.size());
    cv::computeCorrespondEpilines(points2, 2, fundamentalMat, FEpiline21);

    double fundamentalScore = 0.;
    int FInl = 0;
    for (size_t i = 0; i < points1.size(); i++)
    {
        // only consider inliers
        if (maskE.at<bool>(i, 0))
        {
            // point to line distance squared
            double numerator12 = (points2[i].x * FEpiline12[i].x) + (points2[i].y * FEpiline12[i].y) + FEpiline12[i].z;
            double sqrDst1 = numerator12 * numerator12 / ((FEpiline12[i].x * FEpiline12[i].x) + (FEpiline12[i].y * FEpiline12[i].y));
            double numerator21 = (points1[i].x * FEpiline21[i].x) + (points1[i].y * FEpiline21[i].y) + FEpiline21[i].z;
            double sqrDst2 = numerator21 * numerator21 / ((FEpiline21[i].x * FEpiline21[i].x) + (FEpiline21[i].y * FEpiline21[i].y));

            double chiSquare1 = sqrDst1 * invSigmaSquare;
            double chiSquare2 = sqrDst2 * invSigmaSquare;

            if (chiSquare1 > th)
            {
                // mark as additional outlier
                maskE.at<bool>(i, 0) = false;
            }
            else
            {
                fundamentalScore += thScore - chiSquare1;
            }

            if (chiSquare2 > th)
            {
                // mark as additional outlier
                maskE.at<bool>(i, 0) = false;
            }
            else
            {
                fundamentalScore += thScore - chiSquare2;
            }

            // if still inlier count it
            if (maskE.at<bool>(i, 0))
            {
                FInl++;
            }
        }
    }

    //std::cout << "Fundamental Inlier: " << FInl << " Fundamental score: " << fundamentalScore << endl;

    // select best result based on heuristic
    float ratio = homographyScore / (homographyScore + fundamentalScore);
    bool useH = ratio > 0.4;

    //std::cout << "Ratio " << ratio << endl;
    // decompose chosen to get rotation and translation
    if (!useH)
    {
        // Fundamental/Essential
        //std::cout << "Using Essential Mat" << endl;

        cv::Mat R, t;
        int inliers = cv::recoverPose(essentialMat, points1, points2, intrinsicMatrix, R, t, maskE);
        std::cout << "#Inliers E " << inliers << endl;

        if (inliers <= 100)
        {
            return false;
        }

        // Convert R, t to a 4x4 transformation matrix (Matrix4f)
        pose = convertToMatrix4f(R, t).inverse();

        // mark outlier points
        for (int i = 0; i < matches->size(); i++)
        {
            mask[i] = maskE.at<bool>(i, 0);
            /*
            DMatch match = (*matches)[i];
            bool inlier = maskE.at<bool>(i, 0);
            if (!inlier)
            {
                frame1->setOutlier(match.queryIdx);
                frame2->setOutlier(match.trainIdx);
            }*/
        }

        return true;
    }
    else
    {
        // Homography
        //std::cout << "Using Homography Mat" << endl;

        std::vector<cv::Mat> Rs, ts, ns;
        decomposeHomographyMat(homographyMat, intrinsicMatrix, Rs, ts, ns);

        std::vector<int> res;
        // rectify points
        std::vector<Point2f> recPoints1, recPoints2;
        cv::undistortPoints(points1, recPoints1, intrinsicMatrix, cv::Mat());
        cv::undistortPoints(points2, recPoints2, intrinsicMatrix, cv::Mat());
        filterHomographyDecompByVisibleRefpoints(Rs, ns, recPoints1, recPoints2, res, maskH);

        if (res.size() > 1)
        {
            // we have to find out best solution

            // take solution with z value closest to 1 or -1, since our source plane is the projection plane of camera1 and the normal coordinate is given in camera1's local cordinates (OpenCV assumes positive z in front of camera in camera coords)
            double largestZ = fabs(ns[res[0]].at<double>(2, 0));
            int poseIndex = res[0];
            for (int i = 1; i < res.size(); i++)
            {
                int ind = res[i];

                double z = fabs(ns[ind].at<double>(2, 0));

                if (z > largestZ)
                {
                    largestZ = z;
                    poseIndex = ind;
                }
            }

            pose = convertToMatrix4f(Rs[poseIndex], ts[poseIndex]).inverse();
        }
        else if (res.size() == 1)
        {
            //std::cout << "Unique result" << endl;
            // Convert R, t to a 4x4 transformation matrix (Matrix4f)
            pose = convertToMatrix4f(Rs[res[0]], ts[res[0]]).inverse();
        }
        else
        {
            return false;
        }

        int inliers = 0;
        // mark outlier points
        for (int i = 0; i < matches->size(); i++)
        {
            mask[i] = maskH.at<bool>(i, 0);
            inliers++;
            /*
            DMatch match = (*matches)[i];
            bool inlier = maskH.at<bool>(i, 0);
            if (!inlier)
            {
                frame1->setOutlier(match.queryIdx);
                frame2->setOutlier(match.trainIdx);
            }*/
        }
        std::cout << "#Inliers H " << inliers << endl;

        return true;
    }

    return false;
}

Eigen::Matrix4f SfMHelper::convertToMatrix4f(cv::Mat R, cv::Mat t)
{
    // Create an identity matrix
    Eigen::Matrix4f combined = Eigen::Matrix4f::Identity();

    Eigen::Matrix3f rot;
    Eigen::Vector3f trans;
    cv2eigen(R, rot);
    cv2eigen(t, trans);
    combined.block(0, 0, 3, 3) = rot;
    combined.block(0, 3, 3, 1) = trans;

    return combined;
}

int SfMHelper::triangulatePoints(std::shared_ptr<Frame>frame1, std::shared_ptr<Frame>frame2, std::vector<DMatch> *matches)
{

    // check if baseline is big enough (compare distance between cameras with median map point depth in frame 2)
    float baseLine = (frame2->getWorldPos() - frame1->getWorldPos()).norm();
    float ratioBaseLine = baseLine / frame2->getMedianMapPointDepth();
    if (ratioBaseLine < 0.01)
    {
        return 0;
    }

    float chiThresh = 5.991;
    float sigmaFactor = 1.2;

    std::vector<KeyPoint> keypoints1 = frame1->getKeypoints();
    std::vector<KeyPoint> keypoints2 = frame2->getKeypoints();

    Matrix4f pose1 = frame1->getPose();
    Matrix4f pose2 = frame2->getPose();

    Matrix4f extr1 = pose1.inverse();
    Matrix4f extr2 = pose2.inverse();

    Matrix3f intr1 = frame1->getIntrinsics();
    Matrix3f intr2 = frame2->getIntrinsics();

    Matrix3f invIntr1 = intr1.inverse();
    Matrix3f invIntr2 = intr2.inverse();

    unsigned int pts_size = matches->size();

    int numTriangulated = 0;

    for (int i = 0; i < pts_size; i++) {
        
        DMatch match = (*matches)[i];

        Point2f kp1 = keypoints1[match.queryIdx].pt;
        Point2f kp2 = keypoints2[match.trainIdx].pt;

        Vector3f normalizedKp1 = invIntr1 * Vector3f(kp1.x, kp1.y, 1.0);
        Vector3f normalizedKp2 = invIntr2 * Vector3f(kp2.x, kp2.y, 1.0);

        //check parallax
        Vector3f ray1 = pose1.block(0, 0, 3, 3) * normalizedKp1;
        Vector3f ray2 = pose2.block(0, 0, 3, 3) * normalizedKp2;
        const float cosParallaxRays = ray1.dot(ray2) / (ray1.norm() * ray2.norm());
        
        if (cosParallaxRays < 0 || cosParallaxRays>0.9998) {
            continue;
        }
        
        Vector4f point4d = IterativeLinearLSTriangulation(normalizedKp1.cast<double>(), extr1.cast<double>(), normalizedKp2.cast<double>(), extr2.cast<double>());
        
        if (point4d.w() == 0) {
            continue;
        }

        Vector3f point3d = Vector3f(point4d.x() / point4d.w(), point4d.y() / point4d.w(), point4d.z() / point4d.w());
        
        // sanity check
        // check if in front of both cams
        Vector3f camCoord1 = (extr1 * point3d.homogeneous()).hnormalized();
        Vector3f camCoord2 = (extr2 * point3d.homogeneous()).hnormalized();

        if (camCoord1.z() <= 0. || camCoord2.z() <= 0.)
        {
            continue;
        }

        // check distance between projected triangulated and initial points
        float octaveScale1 = pow(1.2, frame1->getKeypoint(match.queryIdx)->octave);
        float octaveScale2 = pow(1.2, frame2->getKeypoint(match.trainIdx)->octave);
        float invSigmaP1 = 1.0 / octaveScale1;
        float invSigmaP2 = 1.0 / octaveScale2;

        Vector2f pixel1 = (intr1 * camCoord1).hnormalized();
        Vector2f pixel2 = (intr2 * camCoord2).hnormalized();

        float squaredDist1 = (pixel1 - Vector2f(kp1.x, kp1.y)).squaredNorm();
        float squaredDist2 = (pixel2 - Vector2f(kp2.x, kp2.y)).squaredNorm();

        float chiSquare1 = squaredDist1 * invSigmaP1;
        float chiSquare2 = squaredDist2 * invSigmaP2;

        if (chiSquare1 > chiThresh || chiSquare2 > chiThresh)
        {
            continue;
        }

        // Check scale consistency (assure that ratio of distances is roughly equal to inverse ratio of octave scales)
        float worldDist1 = (point3d - pose1.block(0, 3, 3, 1)).norm();
        float worldDist2 = (point3d - pose2.block(0, 3, 3, 1)).norm();

        if (worldDist1 == 0 || worldDist2 == 0)
        {
            continue;
        }

        float ratioOctaveScale = octaveScale2 / octaveScale1;
        float ratioWorldDist = worldDist1 / worldDist2;
        float ratioFactor = 1.5f;

        if (ratioWorldDist * ratioFactor < ratioOctaveScale || ratioWorldDist > ratioOctaveScale * ratioFactor)
        {
            continue;
        }

        // Add triangulated point
        std::shared_ptr<MapPoint> newMapPoint = std::make_shared<MapPoint>(point3d, frame1, match.queryIdx);
        // Add other frame as observation
        newMapPoint->addObservation(frame2, match.trainIdx);

        // Add newMapPoint reference to both frames
        frame1->addAssociatedMapPoint(match.queryIdx, newMapPoint);
        frame2->addAssociatedMapPoint(match.trainIdx, newMapPoint);

        m_map->addMapPoint(newMapPoint);
        numTriangulated++;

        m_recentlyAddedPoints.push_back(newMapPoint);
    }

    //cout << "Triangulated " << numTriangulated << " of " << matches->size() << " points." << endl;
    return numTriangulated;
}

void SfMHelper::cullRecentMapPoints(std::shared_ptr<Frame>currentFrame)
{
    std::vector<std::shared_ptr<MapPoint>> updatedList;

    for (int i = 0; i < m_recentlyAddedPoints.size(); i++)
    {
        std::shared_ptr<MapPoint>mapPoint = m_recentlyAddedPoints[i];

        if (mapPoint->isInvalid())
        {
            continue;
        }
        else if(mapPoint->getFoundRatio() < .25)
        {
            mapPoint->erase();
            m_map->eraseMapPoint(mapPoint);
            continue;
        }
        else if ((currentFrame->getKeyframeID() - mapPoint->getReferenceFrame()->getKeyframeID()) >= 2 && mapPoint->getNumObserved() <= 2)
        {
            mapPoint->erase();
            m_map->eraseMapPoint(mapPoint);
            continue;
        }
        else if ((currentFrame->getKeyframeID() - mapPoint->getReferenceFrame()->getKeyframeID()) >= 3)
        {
            continue;
        }
        else
        {
            updatedList.push_back(mapPoint);
        }
    }

    m_recentlyAddedPoints = updatedList;
}

void SfMHelper::cullRedundantKeyframes(std::shared_ptr<Frame>currentFrame)
{
    // cull frames which have over 90% associated mappoints that are observed by at least 3 other frames (within one octave interval).
    std::vector<std::shared_ptr<Frame>> neighbors = currentFrame->getAllCovisibilityFrames();
    int counter = 0;
    for (int i = 0; i < neighbors.size(); i++)
    {
        std::shared_ptr<Frame>frame = neighbors[i];

        if (frame->getKeyframeID() == 0 || frame->getKeyframeID() == 1)
        {
            continue;
        }

        std::vector<std::shared_ptr<MapPoint>> mapPoints = frame->getMapPoints();

        int numberRedundantMapPoints = 0;
        int numberMapPoints = 0;

        for (int j = 0; j < mapPoints.size(); j++)
        {
            std::shared_ptr<MapPoint>mapPoint = mapPoints[j];

            if (mapPoint)
            {
                if (!mapPoint->isInvalid())
                {
                    numberMapPoints++;

                    if (mapPoint->getNumObserved() > 3)
                    {

                        int octave = frame->getKeypoint(j)->octave;
                        int numValidObservations = 0;
                        std::map<std::shared_ptr<Frame>, size_t> observingKeyframes = mapPoint->getObservingKeyframes();

                        for (auto it = observingKeyframes.begin(); it != observingKeyframes.end(); it++)
                        {

                            std::shared_ptr<Frame>observingFrame = it->first;

                            if (observingFrame == frame)
                                continue;

                            int observedOctave = observingFrame->getKeypoint(it->second)->octave;

                            // only consider frames which observe the point with the same or a smaller octave (further away)
                            if (observedOctave <= octave + 1)
                            {
                                numValidObservations++;
                                if (numValidObservations >= 3)
                                {
                                    // if at mappoint is observed by at least 3 other frames consider it as redundant observation.
                                    numberRedundantMapPoints++;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (numberMapPoints * 0.95 < numberRedundantMapPoints)
        {
            // cull frame
            frame->erase();
            m_map->eraseKeyFrame(frame);
            counter++;
        }
    }
    // cout << "Culled " << counter << " frames" << endl;
}

void SfMHelper::eraseOutlier(int currentKeyFrameID)
{
    auto frames = m_map->getKeyFrames();
    auto points = m_map->getMapPoints();

    // Remove cross-reference for outliers
    for (int i = 0; i < frames.size(); i++)
    {
        int keypoints = frames[i]->getKeypointCount();
        for (int j = 0; j < keypoints; j++)
        {
            if (frames[i]->isOutlier(j))
            {

                std::shared_ptr<MapPoint> point = frames[i]->getMapPoint(j);
                if (point)
                {
                    frames[i]->eraseAssociatedMapPoint(j);
                    point->removeObservation(frames[i]);
                }
                
                //mark keypoint as inlier again, so further points can be associated
                frames[i]->setInlier(j);
            }
        }
    }

    // remove mappoints with less than three observations and update descriptors and viewing directions
    for (int i = 0; i < points.size(); i++)
    {
        if (points[i]->isInvalid()) {
            m_map->eraseMapPoint(points[i]);
        }
        else {

            if (points[i]->getNumObserved() <= 2 && (currentKeyFrameID - points[i]->getReferenceFrame()->getKeyframeID()) >= 2)
            {
                points[i]->erase();
                m_map->eraseMapPoint(points[i]);
            }
            else
            {
                points[i]->computeDescriptor();
                points[i]->computeViewingDirection();
            }
        }
    }
}

void SfMHelper::optimizePoseGraph(FeatureProcessor* fp)
{
    std::vector<std::shared_ptr<Frame>> keyframes = m_map->getKeyFrames();
    std::cout << keyframes.size() << endl;

    //TODO: think about how many of the relative poses have to be computed here and how many could be saved from earlier iterations

    //TODO: Figure out best way to store relative poses and frames
    std::vector<std::vector<Matrix4f>> allRelativePoses;
    std::vector<std::shared_ptr<Frame>> allfilteredFrames;

    int count = 0;
    for (int i = 0; i < keyframes.size(); i++) {
        std::vector<Matrix4f> relativePoses;

        for (int j = i+1; j < keyframes.size(); j++) {

            //select frames based on distance
            float dist = (keyframes[j]->getPose().block(0, 3, 3, 1) - keyframes[i]->getPose().block(0, 3, 3, 1)).norm();

            if (dist < 0.01) {

                //compute estimated relative pose
                std::vector<DMatch> matches = fp->matchFeatures(keyframes[i], keyframes[j]);

                Matrix4f estimatedRelativePose = Matrix4f::Identity();
                std::vector<bool> mask;
                //we receive relative pose that converts points from frame j to frame i
                recoverPose(keyframes[i], keyframes[j], &matches, estimatedRelativePose, mask);
                relativePoses.push_back(estimatedRelativePose);
                allfilteredFrames.push_back(keyframes[j]);
                count++;
            }
        }
        allRelativePoses.push_back(relativePoses);
    }
    std::cout << count << std::endl;

    /*
    PoseGraphOptimizer optimizer = PoseGraphOptimizer();
    optimizer.setNbOfIterations(4);
    optimizer.setNbOfMaxItPerBA(20);
    optimizer.optimizePoseGraph(allfilteredFrames,allRelativePoses);
    */
}

int SfMHelper::associateLastFramePointsProjective(std::shared_ptr<Frame> currentFrame, std::shared_ptr<Frame> lastFrame)
{
    float chiThresh = 5.991;
    int associatedPoints = 0;

    vector<cv::KeyPoint> keyPoints = currentFrame->getKeypoints();
    std::vector<std::shared_ptr<MapPoint>> lastFramePoints = lastFrame->getMapPoints();

    for (int i = 0; i < lastFramePoints.size(); i++) {

        std::shared_ptr<MapPoint> p = lastFramePoints[i];

        if (p && !p->isInvalid()) {
            // check if valid connection
            Vector3f camCoord = (currentFrame->getPose().inverse() * p->getPosition().homogeneous()).hnormalized();

            // check z positive
            if (camCoord.z() <= 0.)
            {
                continue;
            }

            Vector2f pixel = (currentFrame->getIntrinsics() * camCoord).hnormalized();

            // check image bounds
            if (pixel.x() < 0 || pixel.x() >= currentFrame->getWidth() || pixel.y() < 0 || pixel.y() >= currentFrame->getHeight())
            {
                continue;
            }


            float minDistance = std::numeric_limits<float>::infinity();
            int bestCandidate = -1;
            for (int j = 0; j < keyPoints.size(); j++) {

                //for now only consider keypoints that do not have matched 3D points already
                if (!currentFrame->getMapPoint(j)) {
                    cv::KeyPoint keypoint = keyPoints[j];

                    float invSigmaP = 1.0 / pow(1.2, keypoint.octave);
                    Vector2f pointObs = Vector2f(keypoint.pt.x, keypoint.pt.y);
                    float squaredDist = (pixel - pointObs).norm();

                    float chiSquare = squaredDist * invSigmaP;

                    // check reprojection error
                    if (chiSquare > chiThresh)
                    {
                        continue;
                    }
                    else {
                        // check descriptor distance of point
                        float distMapPoint = norm(currentFrame->getDescriptor(j), p->getDescriptor(), NORM_L2);

                        if (distMapPoint < m_thHigh && distMapPoint < minDistance)
                        {
                            minDistance = distMapPoint;
                            bestCandidate = j;
                        }

                    }
                }
            }

            if (bestCandidate != -1) {
                //Don't register observation in mappoint, since it is not sure at this point if this frame will be a keyframe. This would change the descriptor as well as viewing direction.
                //p->addObservation(currentFrame, j);
                currentFrame->addAssociatedMapPoint(bestCandidate, p);
                associatedPoints++;
            }
        }
    }



    return associatedPoints;
}

int SfMHelper::associateLastFramePoints2D2D(std::shared_ptr<Frame> currentFrame, std::shared_ptr<Frame> lastFrame, std::vector<cv::DMatch>* matches)
{
    int associatedPoints = 0;
    // Iterate through all matches to find existing 3D points and add references to std::make_shared<Frame>
    for (auto& match : *matches)
    {
        std::shared_ptr<MapPoint>mapPoint = lastFrame->getMapPoint(match.queryIdx);
        if (mapPoint && !mapPoint->isInvalid())
        {
            // Keypoint was already matched in previous frame, so 3D position exists
            float descDist = norm(currentFrame->getDescriptor(match.trainIdx), mapPoint->getDescriptor(), NORM_L2);

            if (descDist < m_thHigh)
            {
                //Don't register observation in mappoint, since it is not sure at this point if this frame will be a keyframe. This would change the descriptor as well as viewing direction.
                //mapPoint->addObservation(currentFrame, match.trainIdx);
                // Add mapPoint as reference to frame
                currentFrame->addAssociatedMapPoint(match.trainIdx, mapPoint);
                associatedPoints++;
            }
        }
    }

    return associatedPoints;
}

int SfMHelper::associateLocalMapPoints(std::shared_ptr<Frame> currentFrame)
{
    vector<cv::KeyPoint> keyPoints = currentFrame->getKeypoints();

    //set index to skip points already associated
    for (int i = 0; i < keyPoints.size(); i++) {
        std::shared_ptr<MapPoint> p = currentFrame->getMapPoint(i);
        if (p){
            if (p->isInvalid()) {
                currentFrame->eraseAssociatedMapPoint(i);
            }
            else {
                p->setLastFrameObserved(currentFrame->getID());
                p->increaseVisible();
            }
        }
    }


    float chiThresh = 5.991;
    int associatedPoints = 0;

    

    for (int i = 0; i < m_localMapPoints.size(); i++) {
        std::shared_ptr<MapPoint> p = m_localMapPoints[i];

        //for now only consider points that are not already observed in frame 
        if (p->getLastFrameObserved() != currentFrame->getID() && !p->isInvalid()) {

            // check if valid connection
            Vector3f camCoord = (currentFrame->getPose().inverse() * p->getPosition().homogeneous()).hnormalized();

            // check z positive
            if (camCoord.z() <= 0.)
            {
                continue;
            }

            Vector2f pixel = (currentFrame->getIntrinsics() * camCoord).hnormalized();

            // check image bounds
            if (pixel.x() < 0 || pixel.x() >= currentFrame->getWidth() || pixel.y() < 0 || pixel.y() >= currentFrame->getHeight())
            {
                continue;
            }

            float minDistance = std::numeric_limits<float>::infinity();
            int bestCandidate = -1;
            for (int j = 0; j < keyPoints.size(); j++) {

                //for now only consider keypoints that do not have matched 3D points already
                if (!currentFrame->getMapPoint(j)) {
                    cv::KeyPoint keypoint = keyPoints[j];

                    float invSigmaP = 1.0 / pow(1.2, keypoint.octave);
                    Vector2f pointObs = Vector2f(keypoint.pt.x, keypoint.pt.y);
                    float squaredDist = (pixel - pointObs).norm();

                    float chiSquare = squaredDist * invSigmaP;

                    // check reprojection error
                    if (chiSquare > chiThresh)
                    {
                        continue;
                    }
                    else {
                        // check descriptor distance of point
                        float distMapPoint = norm(currentFrame->getDescriptor(j), p->getDescriptor(), NORM_L2);

                        if (distMapPoint < m_thLow && distMapPoint < minDistance)
                        {
                            minDistance = distMapPoint;
                            bestCandidate = j;
                        }

                    }
                }
            }
           

            if (bestCandidate != -1) {
                //Don't register observation in mappoint, since it is not sure at this point if this frame will be a keyframe. This would change the descriptor as well as viewing direction.
                //p->addObservation(currentFrame, j);
                currentFrame->addAssociatedMapPoint(bestCandidate, p);
                p->increaseVisible();
                associatedPoints++;
            }
        }

    }

    return associatedPoints;
}

void SfMHelper::updateReferences(std::shared_ptr<Frame>currentFrame)
{
    //get frames observing mappoints of current frame and count how many points they see
    std:map<std::shared_ptr<Frame>, int> observedCounter;

    for (int i = 0; i < currentFrame->getMapPoints().size(); i++) {
        std::shared_ptr<MapPoint> point = currentFrame->getMapPoint(i);

        if (point) {
            if (!point->isInvalid()) {
                std::map<std::shared_ptr<Frame>, size_t> observations = point->getObservingKeyframes();

                for (auto it = observations.begin(); it != observations.end(); it++) {
                    observedCounter[it->first]++;
                }
            }
        }
    }


    //include all frames into the local map and keep track of keyframe with most observations
    int maxNum = 0;
    std::shared_ptr<Frame> maxFrame = nullptr;

    int id = currentFrame->getID();
    m_localKeyframes.clear();
    //this is done so that we can later also add neighbor frames
    m_localKeyframes.reserve(3 * observedCounter.size());

    for (auto it = observedCounter.begin(); it != observedCounter.end(); it++) {
        
        if (it->second > maxNum) {
            maxNum = it->second;
            maxFrame = it->first;
        }

        m_localKeyframes.push_back(it->first);
        it->first->setReferenceForFrame(id);
    }

    m_referenceFrame = maxFrame;


    //std::vector<std::shared_ptr<Frame>> additionalFrames;
    //also include some neighbor frames
    for (auto it = m_localKeyframes.begin(), end = m_localKeyframes.end(); it != end; it++) {

        //avoid accumulating too many frames
        if (m_localKeyframes.size() > 80) {
            break;
        }

        std::shared_ptr<Frame> frame = *it;
        
        std::vector<std::shared_ptr<Frame>> neighbors = frame->getBestCovisibilityFrames(10);
        
        for (auto itN = neighbors.begin(); itN != neighbors.end(); itN++) {
            std::shared_ptr<Frame> neighborFrame = *itN;
            
            if (neighborFrame->getReferenceForFrame() != id) {
                m_localKeyframes.push_back(neighborFrame);
                neighborFrame->setReferenceForFrame(id);
                break;
            }
        }
    }

    //update local map points

    m_localMapPoints.clear();


    for (auto it = m_localKeyframes.begin(); it != m_localKeyframes.end(); it++) {

        std::shared_ptr<Frame> frame = *it;
        std::vector<std::shared_ptr<MapPoint>> points = frame->getMapPoints();

        for (auto itP = points.begin(); itP != points.end(); itP++) {
            
            std::shared_ptr<MapPoint> point = *itP;
            if (!point) {
                continue;
            }
            if (point->getReferenceForFrame() == id) {
                continue;
            }
            if (!point->isInvalid()) {
                point->setReferenceForFrame(id);
                m_localMapPoints.push_back(point);
            }
        }
    }

    //std::cout << "Local Points: " << m_localMapPoints.size() << endl;
    //std::cout << "Local Frames: " << m_localKeyframes.size() << endl;
}

bool SfMHelper::needKeyframe(std::shared_ptr<Frame> currentFrame)
{
    //TODO: optionally abort if more than max keyframes in map

    int numPointsInReference = m_referenceFrame->getValidMapPointCount();

    int numPointsInCurrent = currentFrame->getValidMapPointCount();

    //cout << "Reference: " << numPointsInReference << endl;
    //cout << "Current: " << numPointsInCurrent << endl;
    //cout << "MapPoint Count: " << m_map->getMapPointCount() << endl;
    /*
    if (currentFrame->getID() < 9) {
        return true;
    }*/
    //two conditions taken from orb slam
    bool c1 = currentFrame->getID() >= m_map->getLastKeyFrameID() + 2; //greater than minframes have passed
    bool c2 = numPointsInCurrent < numPointsInReference * 0.9 && numPointsInCurrent > 15; //Less than 90% of points than reference keyframe and enough inliers

    if (c1 && c2)
    {
        return true;
    }

    return false;
}

Vector4f SfMHelper::IterativeLinearLSTriangulation(Vector3d u0, Matrix4d P0, Vector3d u1, Matrix4d P1)
{
    double EPS = 1e-5;
    double w0 = 1, w1 = 1;

    Vector4d x;
    for (int i = 0; i < 10; i++) {
        Matrix4d A = Matrix4d::Zero();
        A.row(0) = (u0.x() * P0.row(2) - P0.row(0)) / w0;
        A.row(1) = (u0.y() * P0.row(2) - P0.row(1)) / w0;
        A.row(2) = (u1.x() * P1.row(2) - P1.row(0)) / w1;
        A.row(3) = (u1.y() * P1.row(2) - P1.row(1)) / w1;

        JacobiSVD<Matrix4d> svd(A, ComputeFullV | ComputeFullU);
        x = A.jacobiSvd(Eigen::ComputeFullV).matrixV().col(A.rows() - 1);

        double new_w0 = P0.row(2) * x;
        double new_w1 = P1.row(2) * x;

        if (std::abs(w0 - new_w0) <= EPS && std::abs(w1 - new_w1) <= EPS)
        {
            break;
        }

        w0 = new_w0;
        w1 = new_w1;
    }
    return x.cast<float>();
}

void SfMHelper::insertRecentlyAddedPoints(std::vector<std::shared_ptr<MapPoint>> points)
{
    for (std::shared_ptr<MapPoint> point : points) {
        m_recentlyAddedPoints.push_back(point);
    }
}

bool SfMHelper::checkEpipolarLineDistance(Vector2f p1, Vector2f p2, Matrix3f fundamental, int octave)
{
    Vector3f epiline = p1.homogeneous() * fundamental;
    float dist = p2.dot(epiline);
    float normalLength = epiline.dot(epiline);

    if (normalLength == 0) {
        return false;
    }

    float normalizedDistSquared = dist * dist / normalLength;

    return normalizedDistSquared < 3.84 * pow(1.2, octave);
}
