#include <iostream>
#include <string>
#include <map>
#include "./visualization/SimpleMesh.h"
#include "./ba/BundleAdjustment.h"
#include "./ba/SfMHelper.h"
#include "./ba/Initializer.h"
#include "./metrics/ReconstructionError.h"
#include "./ba/FeatureProcessor.h"

/*
 * TODO General:
 * - Update README.md
 * - Address sanitizing
 * - Check global ba function
 */

using namespace std;
using namespace cv;

// Define default values for your options
const std::map<std::string, InitType> initTypeMap = {{"standard", Standard}, {"gtdepth", GTDepth}};
const std::map<std::string, FrameToFrameEstimationType> estimationTypeMap = {{"pnp", PNP}, {"ba", BA}};
const std::map<std::string, FacesType> facesTypeMap = {{"poisson", Poisson}, {"greedy", GreedyProjectionTriangulation}};
const std::map<std::string, std::pair<DatasetName, std::string>> datasetNameMap = {
    {"FreiburgXYZ", {FreiburgXYZ, "../../../Data/rgbd_dataset_freiburg1_xyz/"}},
    {"FreiburgTeddy", {FreiburgTeddy, "../../../Data/rgbd_dataset_freiburg1_teddy/"}},
    {"ReplicaRoom", {ReplicaRoom, "../../../Data/Replica/Replica/room0/"}}};
const std::map<std::string, FeatureType> featureTypeMap = {
    {"harriscorner", HarrisCorner},
    {"shitomasi", ShiTomasi},
    {"surf", SURF}};

void printHelp()
{
    std::cout << "Usage: program [options]\n";
    std::cout << "Options:\n";
    std::cout << "  --help                        			                Print this help message\n";
    std::cout << "  --init-type [standard|gtdepth]                          Set the initialization type\n";
    std::cout << "  --estimation [pnp|ba]         			                Set the frame to frame estimation type\n";
    std::cout << "  --faces-type [poisson|greedy] 			                Set the faces type\n";
    std::cout << "  --dataset-path [path]                                   Set a custom dataset path (overrides standard path)\n";
    std::cout << "  --dataset-name [FreiburgXYZ|FreiburgTeddy|ReplicaRoom]  Set the dataset name which selects the predefined path\n";
    std::cout << "  --output-path [path]          			                Set the output path\n";
    std::cout << "  --local-ba [0|1]              			                Set local bundle adjustment (1 for true, 0 for false)\n";
    std::cout << "  --frames [number]             			                Set the number of frames to process\n";
    std::cout << "  --reconstruction-error [path]			                Compute reconstruction error. Provide the path to the dataset to compare against.\n"; 
    std::cout << "  --feature-type [harriscorner|shitomasi|surf]            Set the feature detection type\n";
}

int main(int argc, char *argv[])
{
    // Default values
    InitType initType = Standard;
    FrameToFrameEstimationType estimation = PNP;
    FacesType facesType = Poisson;
    std::string customDatasetPath; 
    bool customPathProvided = false;
    std::string datasetPath = "../../../Data/rgbd_dataset_freiburg1_xyz/";
    DatasetName selectedDataset = FreiburgXYZ;
    std::string outputPath = "./";
    bool localBA = false;
    int processedFrames = 10; // Default number of frames
    bool computeReconstructionError = false;
    std::string reconstructionErrorDatasetPath;
    FeatureType featureType = FeatureType::SURF;

    // Parse command-line arguments
    for (int i = 1; i < argc; ++i)
    {
        std::string arg = argv[i];

        if (arg == "--help")
        {
            printHelp();
            return 0;
        }
        else if (arg == "--init-type" && i + 1 < argc)
        {
            auto it = initTypeMap.find(argv[++i]);
            if (it != initTypeMap.end())
            {
                initType = it->second;
            }
            else
            {
                std::cerr << "Unknown init type: " << argv[i] << std::endl;
                return 1;
            }
        }
        else if (arg == "--estimation" && i + 1 < argc)
        {
            auto it = estimationTypeMap.find(argv[++i]);
            if (it != estimationTypeMap.end())
            {
                estimation = it->second;
            }
            else
            {
                std::cerr << "Unknown estimation type: " << argv[i] << std::endl;
                return 1;
            }
        }
        else if (arg == "--dataset-name" && i + 1 < argc)
        {
            auto it = datasetNameMap.find(argv[++i]);
            if (it != datasetNameMap.end())
            {
                selectedDataset = it->second.first;
                datasetPath = it->second.second;
            }
            else
            {
                std::cerr << "Unknown dataset name: " << argv[i] << std::endl;
                return 1;
            }
        }
        else if (arg == "--custom-dataset-path" && i + 1 < argc) {
            customDatasetPath = argv[++i];
            customPathProvided = true;
        }
        else if (arg == "--output-path" && i + 1 < argc)
        {
            outputPath = argv[++i];
        }
        else if (arg == "--local-ba" && i + 1 < argc)
        {
            localBA = std::stoi(argv[++i]) > 0;
        }
        else if (arg == "--frames" && i + 1 < argc)
        {
            processedFrames = std::stoi(argv[++i]);
        }
        else if (arg == "--reconstruction-error" && i + 1 < argc)
        {
            computeReconstructionError = true;
            reconstructionErrorDatasetPath = argv[++i];
        }
        if (arg == "--feature-type" && i + 1 < argc)
        {
            auto it = featureTypeMap.find(argv[++i]);
            if (it != featureTypeMap.end())
            {
                featureType = it->second;
            }
            else
            {
                std::cerr << "Unknown feature type: " << argv[i] << std::endl;
                return 1;
            }
        }
        else
        {
            std::cerr << "Unknown option: " << arg << std::endl;
            printHelp();
            return 1;
        }
    }

    if (customPathProvided) {
        datasetPath = customDatasetPath;
    }
    
    std::stringstream ss;
    ss << "output_" << datasetPath << "_"
       << (localBA ? "localBA" : "globalBA") << "_"
       << "frames" << processedFrames << "_"
       << "init" << initType << "_"
       << "est" << estimation << "_"
       << "faces" << facesType;

    // combine outputpath and stringstream
    outputPath = outputPath + ss.str();

    BundleAdjustment ba(featureType, initType, estimation, facesType, datasetPath, selectedDataset, outputPath, localBA, processedFrames);
    ba.run();

    if (computeReconstructionError)
    {
        // get scene map from first ba, then create second ba, do also optimiaztion and create reconstzruction error
        SceneMap *estimationSceneMap = ba.getMap();
        BundleAdjustment ba2(featureType, initType, estimation, facesType, reconstructionErrorDatasetPath, selectedDataset, outputPath, localBA, processedFrames);
        ba2.run();
        SceneMap *targetSceneMap = ba2.getMap();
        ReconstructionError re = ReconstructionError();
        double error = re.computeReconstructionError(estimationSceneMap, targetSceneMap);
    }

    return 0;
}