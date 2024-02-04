# 3DSMC_Project

This is the repository for the bundle adjustment project in the course 3D Scanning & Motion Capture for the WiSe 2023/24

## Build
To build this project, create a build folder in the ```ba_project``` folder, then run ```cmake ..``` and ```make```. For that, make sure that you have the necessary libraries in the ```CMakeLists.txt``` file preinstalled. <br>
Alternatively, you can also use the Dockerfile in the root directory to build an image ```docker build -t <image_name> .```. Afterward you can run a container with the image ```docker run -it -v "<path to folder>:/usr/src/app" <container_name>```. 


## Run
Run ```./ba_project --help``` to find out about all the options to run the project. For now, you can only load the FreiburgXYZ, the Replica and the FreiburgTeddy dataset. Make sure to provide the path to these datasets. 

## Contributors
<ul>
  <li>First item</li>
  <li>Second item</li>
  <li>Third item</li>
  <li>Matteo Wohlrapp</li>
</ul>