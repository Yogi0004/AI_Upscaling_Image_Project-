# PropVision AI — Property Image Super-Resolution System

## Overview

**PropVision AI** is an AI-powered property image enhancement system that transforms **low-resolution, blurry, or pixelated real-estate images into high-resolution, sharp, natural-looking images** using deep learning.

The system uses the **Real-ESRGAN Super-Resolution architecture implemented in PyTorch** and provides an **interactive Streamlit dashboard** for uploading, enhancing, and downloading improved images.
This project is designed for **real-estate platforms, property listing websites, and image-processing pipelines** where property images need to be enhanced automatically.
---
# Key Capabilities
### AI Super-Resolution
Enhances image quality using **Real-ESRGAN deep learning architecture**, capable of reconstructing fine details from low-resolution inputs.
### Property Image Optimization
Specially suitable for:
* Property gallery images
* Interior photos
* Exterior building photos
* Real-estate renders
* Floorplans and architectural layouts

### Multiple Enhancement Models
The system supports different pretrained Real-ESRGAN models optimized for different types of images.

| Model                | Description                                  |
| -------------------- | -------------------------------------------- |
| Real-ESRGAN ×4       | Best for real estate photos                  |
| Real-ESRGAN ×2       | Gentle upscale preserving natural appearance |
| Real-ESRGAN ×4 Anime | Best for floorplans, diagrams, and renders   |

### Automatic Hardware Acceleration
The application automatically selects the best available compute device:
* CUDA GPU
* Apple MPS GPU
* CPU fallback

### Memory-Safe Large Image Processing
Large images are processed using **tile-based inference**, preventing GPU or CPU memory overflow.

### Interactive Web Interface
The **Streamlit dashboard** allows users to:
* Upload images
* Choose AI model
* Configure inference settings
* Preview enhanced results
* Download processed images
---

# System Architecture
The enhancement pipeline follows the workflow below:

User Upload
↓
Image Preprocessing
↓
Tensor Conversion
↓
Real-ESRGAN Neural Network
↓
Tile-Based Super Resolution
↓
Postprocessing
↓
High Resolution Output
---

# Deep Learning Model

## Real-ESRGAN
The core model used in this project is **Real-ESRGAN (Enhanced Super Resolution Generative Adversarial Network)**.

It is designed to recover realistic textures and fine details from low-resolution images.
### Architecture Components
The model consists of:
* Convolutional Feature Extractor
* Residual Dense Blocks (RDB)
* Residual in Residual Dense Blocks (RRDB)
* Upsampling layers
* Reconstruction layers

### RRDBNet Backbone
The neural network backbone used in this system is **RRDBNet**, which contains multiple stacked **Residual Dense Blocks**.
These blocks allow the network to:
* Extract deep image features
* Preserve textures
* Restore missing image information
---

# Code Explanation

## Streamlit User Interface
The Streamlit interface manages the entire application workflow.
It performs the following tasks:
* Configures the web page
* Accepts image uploads
* Displays input and output images
* Provides enhancement controls
* Handles download functionality
The interface also includes a styled layout for professional presentation.
---

# Model Registry
The system contains a **model registry** that stores metadata for each pretrained model.
Each entry includes:
* Model download URL
* Model filename
* Number of RRDB blocks
* Upscale factor

When a user selects a model from the interface, the corresponding configuration is loaded automatically.
---

# Weight Download System
When the application starts:
1. The system checks if model weights already exist locally.
2. If not present, the model is automatically downloaded from the official Real-ESRGAN repository.
3. Download progress is displayed to the user.
This ensures the system always has the required pretrained weights.
---

# Model Loading
After downloading the weights:
1. The weight file is loaded using PyTorch.
2. The RRDBNet architecture is initialized.
3. The state dictionary is mapped into the network.
4. The model is moved to the selected device (GPU or CPU).
5. The model is set to evaluation mode.

This process prepares the neural network for inference.
---

# Image Preprocessing
Uploaded images undergo preprocessing before being passed to the model.

Steps include:
1. Convert image to RGB
2. Convert image to NumPy array
3. Normalize pixel values
4. Convert to PyTorch tensor
5. Move tensor to computation device
---

# Tile-Based Inference
High-resolution images can exceed available memory.

To solve this problem, the system performs **tile inference**:
1. The image is split into overlapping tiles.
2. Each tile is processed separately by the model.
3. A blending window is applied to reduce edge artifacts.
4. Tiles are merged back together.

This method allows processing of extremely large images without crashing.
---

# Super-Resolution Processing
During inference:
1. The neural network receives a low-resolution tensor.
2. Deep convolutional layers extract hierarchical features.
3. Residual dense blocks reconstruct textures.
4. Upsampling layers increase spatial resolution.
5. Final convolution layers generate the high-resolution output.
---

# Postprocessing
After inference:
1. Tensor output is converted back to image format.
2. Pixel values are rescaled to standard RGB range.
3. The final image is converted to PNG format.

The enhanced image is then ready for preview and download.
---

# File Download System
The processed image is converted into byte format and made available through a download button.
The downloaded filename follows this format:
```
original_filename_enhanced_SCALE.png
```
Example:
```
livingroom_enhanced_4x.png
```
---

# Installation
Install the required dependencies.
```bash
pip install torch torchvision pillow numpy streamlit basicsr facexlib gfpgan
pip install realesrgan
```
---

# Running the Application
Start the Streamlit application using:
```bash
streamlit run app.py
```

After execution, the application will launch in a browser window.
---

# Using the Application
1. Open the Streamlit interface.
2. Upload a property image.
3. Select an enhancement model.
4. Adjust tile size and overlap if necessary.
5. Click **Enhance Image**.
6. Preview the enhanced result.
7. Download the final image.
---

# Inference Configuration
Two parameters control performance and memory usage.

### Tile Size
Controls how large each processing tile is.
Lower values reduce memory usage.
Typical values:
* CPU: 256
* GPU: 384–512

### Tile Overlap
Controls blending between tiles to prevent visible seams.
Typical values:
* 32–64 pixels
---

# Supported Image Formats
The system supports the following formats:
* JPG
* JPEG
* PNG
* BMP
* TIFF
* WEBP
---

# Project Applications
This system can be used in many real-estate workflows:

### Real Estate Platforms
Enhance property listing images automatically.

### Property Marketplaces
Improve visual quality for listings on portals.

### Image Processing Pipelines
Integrate into backend services for automated enhancement.

### Architectural Visualization
Improve quality of renders and layouts.
---

# Performance Considerations
Processing time depends on:
* Image resolution
* Selected model
* Hardware capability

Typical runtime:
| Hardware | Processing Time |
| -------- | --------------- |
| GPU      | 1-5 seconds     |
| CPU      | 1-5 minutes     |
---

# Future Improvements
Possible enhancements include:
* Batch image processing
* REST API integration
* Automatic blur detection
* Real-time enhancement pipeline
* Cloud deployment support
---

# Technologies Used
| Technology  | Purpose                      |
| ----------- | ---------------------------- |
| Python      | Core programming language    |
| PyTorch     | Deep learning framework      |
| Real-ESRGAN | Image super-resolution model |
| Streamlit   | Interactive web interface    |
| NumPy       | Numerical operations         |
| Pillow      | Image processing             |

---
# License
This project is intended for **educational, research, and demonstration purposes**.
The Real-ESRGAN model follows its respective open-source license.
---

# Conclusion
PropVision AI demonstrates how **deep learning can significantly improve the visual quality of real-estate images**.
By combining **Real-ESRGAN super-resolution with a user-friendly Streamlit interface**, the system provides a practical and scalable solution for property image enhancement.
