# Vehicle Number Plate Blind Motion Deblurring using Deep Learning
## Overview
This project implements a **deep learning-based pipeline** for restoring motion-blurred vehicle license plate images. It estimates the **motion blur parameters** (angle and length) using trained models and reconstructs high-quality images using Wiener deconvolution.

It includes tools to **generate synthetic motion-blurred datasets**, **preprocess images**, and **train deep learning models** for angle and length estimation.

---

## Features
- **Blind deconvolution:** Restores license plate images without prior knowledge of the blur kernel.
- **Angle and length estimation:** Trains separate MiniVGG models for predicting blur angle and blur length.
- **Synthetic dataset generation:** Creates motion-blurred images with random angles and lengths.
- **FFT-based preprocessing:** Converts images to frequency domain for improved model learning.
- **HDF5 dataset creation:** Efficient storage and batch loading of large datasets.
- **Wiener deconvolution:** Produces high-quality restored images using predicted blur parameters.

---

## Getting Started

### Prerequisites
- Python 3.8+  
- TensorFlow / Keras  
- OpenCV  
- NumPy  
- scikit-learn  
- imutils  
- progressbar  

Install dependencies using:
```bash
pip install -r requirements.txt
```

---

### 1. Generate Synthetic Blurred Images
```bash
python blur_dataset/create_blur.py --input_dir /path/to/input_images --output_dir /path/to/save_blurred_images --max_imgs 20000
```
- Generates motion-blurred images with random angles and lengths.
- Automatically stores **angle and length labels** in a JSON file.

### 2. FFT Preprocessing
```bash
python fft_preprocess/create_fft.py --input_dir /path/to/images --output_dir /path/to/save_fft_images
```
- Converts images to frequency domain for improved model learning.

### 3. Build HDF5 Dataset
```bash
python hdf5_dataset/build_dataset.py --model_training angle --input_dir /path/to/images --train_output_file train.hdf5 --val_output_file val.hdf5 --label_file labels.json
```
- Prepares datasets for **angle or length models**.
- Resizes images, normalizes, and encodes labels.

### 4. Train Models
#### Angle Model
```bash
python angle_model/train_angle.py --output /path/to/save_model --epoch 0
```
#### Length Model
```bash
python length_model/train_length.py --output /path/to/save_model --epoch 0
```
- Models are **MiniVGG architectures** trained with SGD optimization.
- Uses **ManualCheckpoint** and **TrainMonitor** for tracking training.

### 5. Deblur Images
```bash
python deblur/deblur_image.py --image /path/to/blurred_image.jpg --angle_model /path/to/angle_model.h5 --length_model /path/to/length_model.h5
```
- Predicts **blur angle and length**.
- Applies **Wiener deconvolution** to restore sharp images.

---

## Tools & Libraries Used
- Python  
- TensorFlow / Keras  
- OpenCV  
- NumPy  
- scikit-learn  
- HDF5  
- imutils  
- progressbar  

---

