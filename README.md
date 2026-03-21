# BundleAdjustment-Project

This repository contains the code of the project work `bundle adjustment` for the TUM course `3D Scanning & Motion Capture` in the WiSe 2023/24.
We reimplemented an ORB-SLAM-like pipeline using OpenCV and other open-source libraries, focusing specifically on the bundle adjustment step. Ultimately, we failed to achieve real-time performance and did not reach on-par tracking or reconstruction results with the original ORB-SLAM due to the short time frame.

## Build
To build this project, create a build folder in the ```ba_project``` folder, then run ```cmake ..``` and ```make```. For that, make sure that you have installed OpenCV, Ceres, Glog, Eigen, FreeImage and PCL, and correctly linked in the ```CMakeLists.txt``` file. <br>
If you want to run it in a container, you can also use the Dockerfile in the root directory to build an image ```docker build -t <image_name> .```. Afterward, you can run a container with the image ```docker run -it -v "<path to folder>:/usr/src/app" <container_name>``` and follow the steps from above to build and run the project. 


## Run
Run ```./ba_project --help``` to find out about all the options to run the project. For now, you can only load the FreiburgXYZ, Replica, and FreiburgTeddy datasets. Make sure to provide the paths to these datasets and specify which one you want to use via a command-line argument.

## Contributors
<ul>
  <li>Jan Giedl</li>
  <li>Benedict Ruppel</li>
  <li>Damla Tuana Karasozen</li>
  <li>Matteo Wohlrapp</li>
</ul>
