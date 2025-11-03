
# License Plate Detection and Recognition

This project demonstrates a pipeline for detecting and recognizing license plates in images using two ONNX models from the NVIDIA TAO toolkit: LPDNet for detection and LPRNet for recognition.

## Project Description

The project utilizes a two-step process:
1. **License Plate Detection (LPDNet):** The LPDNet model is used to detect the bounding boxes of license plates within an input image. The model is an ONNX version of the LPDNet from NVIDIA TAO, pruned for efficiency.
2. **License Plate Recognition (LPRNet):** Once a license plate is detected and cropped, the LPRNet model takes the cropped image as input and outputs the predicted license plate characters. This model is also an ONNX version from NVIDIA TAO.

The provided code is a Jupyter Notebook designed to be run in a Google Colab environment, leveraging a GPU (preferably A100 as specified in the notebook) for accelerated inference.

## Setup

To run this project, you will need to set up your environment and obtain the necessary model files.

### Environment Setup

The code requires the following Python libraries with specific versions as installed in the notebook:

- `numpy==1.26.4`
- `opencv-python==4.11.0.86`
- `onnxruntime-gpu==1.23.2`
- `onnx==1.19.1`

These dependencies are installed automatically by the provided notebook in the second code cell using `pip install`.

### Obtaining Model and Character Set Files

The project requires the following files, which are typically available as examples or exports from the NVIDIA TAO toolkit:

- `LPDNet_usa_pruned_tao5.onnx`: The ONNX model for license plate detection.
- `us_lprnet_baseline18_deployable.onnx`: The ONNX model for license plate recognition.
- `us_lp_characters.txt`: A text file containing the character set used by the LPRNet model, with one character per line.

You should place these files in a location accessible by your Colab notebook. In the provided code, they are expected to be in Google Drive, and the notebook mounts the drive to access them. You can modify the `MODEL_PATH`, `LPR_ONNX`, and `CHARS_TXT` variables in the notebook to point to the actual location of your files. A suggested structure is to create a `models` directory in your Google Drive and place the `.onnx` and `.txt` files there.

## Input Data

Prepare the images you want to process. The notebook assumes the images are in `.jpg` format. In the provided code, input images are read from a directory specified by the `DATASET_DIR` variable. You should update this variable to the path of your image folder in Google Drive or another mounted location.

## Running the Code

The code is designed to be run sequentially in the provided Jupyter Notebook in a Google Colab environment with GPU acceleration.

1.  **Mount Google Drive:** The first code cell mounts your Google Drive to access the model files and input data.
2.  **Install Dependencies:** The second code cell installs the required Python libraries with specific versions.
3.  **Define Functions and Paths:** The third code cell defines the necessary functions for preprocessing, decoding, clustering, drawing, and cropping, and sets the paths for models, data, and results. **Ensure you update the paths in this cell to match the locations of your files and data.**
4.  **Build LPDNet Session and Collect Images:** The subsequent code cells build the ONNX Runtime session for LPDNet, perform a sanity check, and collect a list of sample images to process.
5.  **Run LPDNet and Save Results:** This major code block iterates through the selected images, performs LPDNet inference to detect license plates, draws the predicted bounding boxes on the image, crops the detected license plates, and saves the visualized images and cropped plates to the `RESULTS_DIR` and `CROPS_DIR` respectively.
6.  **Run LPRNet:** This code block runs the LPRNet model on the cropped license plate images saved in the `CROPS_DIR` and prints the recognized license plate text for each image.

Run each code cell in the notebook in order.

## Output Files

The results of the LPDNet detection and the cropped license plates are saved in the directory specified by the `RESULTS_DIR` variable and its subdirectory `CROPS_DIR`.

- `RESULTS_DIR`: Contains the original images with the detected license plate bounding boxes drawn on them.
- `CROPS_DIR`: Contains the cropped images of the detected license plates.

The LPRNet recognition results (the predicted license plate text) are printed directly to the notebook's output console.
