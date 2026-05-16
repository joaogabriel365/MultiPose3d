# MultiPose3D
<<<<<<< HEAD

Assessing multiple construction workers' physical fatigue risks in 3D space

## Overview

The paper presents a practical pipeline for estimating multiple workers' 3D poses from images/video and using the reconstructed body kinematics to assess physical fatigue risk in construction environments.

At a high level, the framework:
- detects and localizes multiple workers in challenging, cluttered construction scenes,
- regresses 3D body keypoints with robust modeling for multi-person settings,
- supports downstream ergonomic and fatigue-risk analysis from estimated postures.

### Model Illustration

<p align="center">
   <img src="assets/model.jpg" alt="Model overview" width="640"/>
</p>

### Qualitative Results on Construction Scenes

<p align="center">
   <img src="assets/Qualitative_construction.jpg" alt="Construction qualitative results" width="640"/>
</p>

### Additional Qualitative Results

<p align="center">
   <img src="assets/qualitative_test.jpg" alt="Additional qualitative results" width="640"/>
</p>


## Repository Structure

- assets/: figures used in this README
- checkpoints/: model weights
- input/: sample input images
- models/: network definitions
- utils/: helper functions
- demo.py: demo entry script

## Quick Start

1. Create and activate a conda environment:

~~~bash
conda create -n MP3D python=3.10 -y
conda activate MP3D

# Download the code
git clone https://github.com/ChenWangHKU/MultiPose3D.git
cd MultiPose3D
~~~

2. Install dependencies:

~~~bash
pip install -r requirements.txt
~~~

3. Download pretrained checkpoints from [OneDrive](https://connecthkuhk-my.sharepoint.com/:f:/g/personal/wchen22_connect_hku_hk/IgApIsZgIBWvQ6uMdXL-3BiGAebO4fHhNQUV3QK4h34n4N0?e=4sxeph) or [BaiduDisk](https://pan.baidu.com/s/13aJDl_OyG7wrDiX6wD9PrQ?pwd=jhqg) (pw: jhqg), then place them under the checkpoints directory.

4. (Optional) Put test images in the input directory.

5. Run the demo:

~~~bash
python demo.py
~~~

## Citation

If you use this repository, please cite:

~~~bibtex
@article{gu2026assessing,
   title   = {Assessing multiple construction workers' physical fatigue risks in 3D space},
   author  = {Gu, Donglian and Jin, Wenzhe and Chen, Wang and Xu, Lu},
   journal = {Computer-Aided Civil and Infrastructure Engineering},
   volume  = {44},
   pages   = {100060},
   year    = {2026},
   doi     = {10.1016/j.cacaie.2026.100060},
   publisher = {Elsevier}
}
~~~
=======
Assessing multiple construction workers' physical fatigue risks in 3D space

**We will release the code once our paper is published**
>>>>>>> d743df6f0b89743d6bdb0895dbbde16e9e67f4e9
