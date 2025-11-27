# Polygon Coloring UNet

This project implements a UNet model to color grayscale polygon images based on a text color prompt.

## Architecture

The model is a standard UNet architecture with the following modifications for color conditioning:
- **Input**: 4 channels.
    - Channel 0: Grayscale input image (128x128).
    - Channels 1-3: RGB color map (128x128) corresponding to the target color.
- **Output**: 3 channels (RGB image).
- **Conditioning**: Concatenation of the color map to the input image. This allows the model to "see" the desired color at every pixel location.

## Dataset

- **Inputs**: Grayscale/Outline images of polygons (Square, Triangle, Circle, etc.).
- **Outputs**: Filled colored images.
- **Colors**: Red, Green, Blue, Yellow, Magenta, Cyan, Orange, Purple.
- **Augmentations**: Random rotation (90, 180, 270), Horizontal Flip, Vertical Flip.

## Training

- **Loss Function**: MSE Loss (Mean Squared Error) between predicted RGB and target RGB.
- **Optimizer**: Adam (lr=1e-4).
- **Batch Size**: 16.
- **Epochs**: 50.
- **Logging**: Weights & Biases (wandb) is used to track loss and visualize predictions during training.

## Usage

### Prerequisites
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Training
To train the model:
```bash
python train.py --epochs 50 --batch_size 16 --project_name polygon-coloring
```

### Inference
Open `inference.ipynb` to visualize the results.
```bash
jupyter notebook inference.ipynb
```

## Key Learnings
- **Conditioning**: Concatenating the color map as extra channels is a simple and effective way to condition the UNet.
- **Augmentations**: Geometric augmentations help the model generalize to different orientations.
- **Loss**: MSE Loss works well for this task as the target colors are solid and distinct.



**SEE ONLY THE RESULTS HERE:** https://api.wandb.ai/links/abhayabha003-iiit-guwahati/9kczx8g2
IF NEEDED THE OUTPUT FOR COMPLETE RUN, YOU CAN EITHER ACCESS THE 'wandb' FOLDER and look into latest runs or ask me for the access through mail directly.


**THANKS**
