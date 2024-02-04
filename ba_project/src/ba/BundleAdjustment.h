#pragma once

#include "FeatureProcessor.h"
#include "../model/SceneMap.h"
#include "Initializer.h"
#include "Optimizer.h"
#include "SfMHelper.h"
#include "../visualization/SimpleMesh.h"

#define DISPLAY_COLOR 0
#define DISPLAY_DEPTH 0
#define DISPLAY_MATCHES 0
#define DEBUG_TOGGLE 0

// Class to perform bundle adjustment
class BundleAdjustment
{
private:
    InitType initType;
    Initializer *initializer;
    FrameToFrameEstimationType estimation;
    SfMHelper *sfmHelper;
    FacesType facesType;
    SimpleMesh *mesh;
    SceneMap *map;
    GlobalBAOptimizerAngles *optimizer;
    std::string datasetPath;
    DatasetName datasetName;
    std::string outputPath;
    bool localBA;
    int processedFrames;
    FeatureType featureType;

    // Run local bundle adjustment by selecting keyframes and only optimizing the selected keyframes
    void runLocalBA();

public:
    BundleAdjustment(FeatureType featureType, InitType initType, FrameToFrameEstimationType estimation, FacesType facesType, std::string datasetPath, DatasetName datasetName, std::string outputPath, bool localBA, int processedFrames) : featureType(featureType), initType(initType), estimation(estimation), facesType(facesType), datasetPath(datasetPath), datasetName(datasetName), outputPath(outputPath), localBA(localBA), processedFrames(processedFrames)
    {
        // create scene map
        map = new SceneMap();
        sfmHelper = new SfMHelper(estimation);
        initializer = new Initializer(nullptr, initType, map, sfmHelper);
        mesh = new SimpleMesh(facesType);
    }
    ~BundleAdjustment(){};

    // Get the scene map
    SceneMap *getMap()
    {
        return map;
    }

    // Run bundle adjustment
    void run();
};