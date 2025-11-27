import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import torchvision.transforms.functional as TF
import random

COLORS = {
    'red': [1, 0, 0],
    'green': [0, 1, 0],
    'blue': [0, 0, 1],
    'yellow': [1, 1, 0],
    'magenta': [1, 0, 1],
    'cyan': [0, 1, 1],
    'orange': [1, 0.5, 0],
    'purple': [0.5, 0, 0.5]
}

class PolygonDataset(Dataset):
    def __init__(self, root_dir, split='training', transform=None, image_size=(128, 128)):
        """
        Args:
            root_dir (string): Directory with all the images.
            split (string): 'training' or 'validation'.
            transform (callable, optional): Optional transform to be applied on a sample.
            image_size (tuple): Target size for resizing (H, W).
        """
        self.root_dir = os.path.join(root_dir, split)
        self.inputs_dir = os.path.join(self.root_dir, 'inputs')
        self.outputs_dir = os.path.join(self.root_dir, 'outputs')
        self.image_size = image_size
        
        with open(os.path.join(self.root_dir, 'data.json'), 'r') as f:
            self.data = json.load(f)
            
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        input_filename = item['input_polygon']
        color_name = item['colour']
        output_filename = item['output_image']
        
        input_path = os.path.join(self.inputs_dir, input_filename)
        output_path = os.path.join(self.outputs_dir, output_filename)
        
        # Load images
        # Input is grayscale/outline, convert to RGB to have 3 channels (though it might be BW)
        # Actually, let's keep input as 1 channel if it's purely grayscale, 
        # but the plan said "Concatenation: stack color conditioning to input channels".
        # Let's load as L (grayscale) for input, and RGB for output.
        input_image = Image.open(input_path).convert('L')
        output_image = Image.open(output_path).convert('RGB')
        
        # Resize
        input_image = input_image.resize(self.image_size, Image.NEAREST)
        output_image = output_image.resize(self.image_size, Image.NEAREST)
        
        # Apply augmentations (same for input and output)
        if self.transform:
            # Random rotation
            if random.random() > 0.5:
                angle = random.choice([90, 180, 270])
                input_image = TF.rotate(input_image, angle)
                output_image = TF.rotate(output_image, angle)
            
            # Random horizontal flip
            if random.random() > 0.5:
                input_image = TF.hflip(input_image)
                output_image = TF.hflip(output_image)
                
            # Random vertical flip
            if random.random() > 0.5:
                input_image = TF.vflip(input_image)
                output_image = TF.vflip(output_image)

        # Convert to tensor
        input_tensor = TF.to_tensor(input_image) # [1, H, W]
        output_tensor = TF.to_tensor(output_image) # [3, H, W]
        
        # Create color map
        color_rgb = COLORS.get(color_name, [0, 0, 0])
        color_map = torch.tensor(color_rgb).view(3, 1, 1).expand(3, self.image_size[0], self.image_size[1])
        
        # Concatenate input and color map
        # Input: [1, H, W], ColorMap: [3, H, W] -> Combined: [4, H, W]
        combined_input = torch.cat([input_tensor, color_map], dim=0)
        
        return {
            'input': combined_input,
            'target': output_tensor,
            'color_name': color_name,
            'input_path': input_path
        }

if __name__ == '__main__':
    # Test the dataset
    dataset = PolygonDataset(root_dir='dataset', split='training', transform=True)
    sample = dataset[0]
    print(f"Input shape: {sample['input'].shape}")
    print(f"Target shape: {sample['target'].shape}")
    print(f"Color: {sample['color_name']}")
