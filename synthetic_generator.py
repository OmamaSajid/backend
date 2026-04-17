import numpy as np
import cv2
from skimage import draw, filters, morphology
import random

class IrisSyntheticGenerator:
    """
    Advanced synthetic iris image generator for testing and augmentation
    """
    
    def __init__(self, img_size=224):
        self.img_size = img_size
        
    def generate_real_iris(self):
        """Generate a synthetic real iris image"""
        img = np.zeros((self.img_size, self.img_size, 3), dtype=np.float32)
        
        # Draw pupil (dark circle)
        pupil_radius = random.randint(30, 50)
        pupil_center = (self.img_size // 2 + random.randint(-10, 10), 
                       self.img_size // 2 + random.randint(-10, 10))
        
        # Iris region
        iris_radius = pupil_radius + random.randint(40, 70)
        
        # Create radial texture for iris
        y, x = np.ogrid[:self.img_size, :self.img_size]
        mask = (x - pupil_center[0])**2 + (y - pupil_center[1])**2 <= iris_radius**2
        mask_pupil = (x - pupil_center[0])**2 + (y - pupil_center[1])**2 <= pupil_radius**2
        
        # Generate iris texture (fibrous patterns)
        angle = np.arctan2(y - pupil_center[1], x - pupil_center[0])
        radius = np.sqrt((x - pupil_center[0])**2 + (y - pupil_center[1])**2)
        
        # Iris color (blue, brown, green variations)
        iris_color = np.array([
            random.uniform(0.4, 0.8),  # R
            random.uniform(0.3, 0.7),  # G
            random.uniform(0.2, 0.6)   # B
        ])
        
        # Create radial striations
        radial_pattern = np.sin(angle * 8 + radius * 0.1) * 0.3 + 0.7
        radial_pattern = radial_pattern * (1 - (radius / iris_radius)**2)
        
        # Apply to RGB channels with variations
        for c in range(3):
            channel = img[:,:,c]
            channel[mask & ~mask_pupil] = iris_color[c] * radial_pattern[mask & ~mask_pupil]
            
            # Add noise/texture
            noise = np.random.randn(*channel.shape) * 0.05
            channel[mask & ~mask_pupil] += noise[mask & ~mask_pupil]
        
        # Pupil (black)
        img[mask_pupil] = 0.1
        
        # Add eyelashes (random dark streaks)
        for _ in range(random.randint(5, 15)):
            start_x = random.randint(0, self.img_size-1)
            start_y = random.randint(0, self.img_size//3)
            end_x = start_x + random.randint(-30, 30)
            end_y = start_y + random.randint(30, 60)
            
            rr, cc = draw.line(start_y, start_x, min(end_y, self.img_size-1), 
                              min(max(end_x, 0), self.img_size-1))
            valid = (rr < self.img_size) & (cc < self.img_size)
            img[rr[valid], cc[valid]] *= 0.3
        
        # Add specular reflections
        for _ in range(random.randint(1, 3)):
            spot_x = pupil_center[0] + random.randint(-10, 10)
            spot_y = pupil_center[1] + random.randint(-10, 10)
            if 0 <= spot_x < self.img_size and 0 <= spot_y < self.img_size:
                rr, cc = draw.disk((spot_y, spot_x), random.randint(2, 5))
                valid = (rr < self.img_size) & (cc < self.img_size)
                img[rr[valid], cc[valid]] = np.clip(img[rr[valid], cc[valid]] + 0.5, 0, 1)
        
        return np.clip(img, 0, 1), 0  # 0 for real
    
    def generate_fake_iris(self):
        """Generate a synthetic fake/presentation attack iris image"""
        # Start with a real iris base
        img, _ = self.generate_real_iris()
        
        # Add attack artifacts
        
        # Type 1: Printed photo artifacts
        if random.random() > 0.5:
            # Add moiré pattern
            y, x = np.ogrid[:self.img_size, :self.img_size]
            moire = np.sin(x * 0.5) * np.sin(y * 0.5) * 0.3
            img = img + moire[:,:,np.newaxis] * 0.3
        
        # Type 2: Screen artifacts
        else:
            # Add screen door effect
            grid = np.zeros((self.img_size, self.img_size))
            grid[::10, ::10] = 1
            grid = filters.gaussian(grid, sigma=1)
            img = img + grid[:,:,np.newaxis] * 0.4
        
        # Type 3: Print defects
        if random.random() > 0.3:
            # Add paper texture
            paper = np.random.rand(self.img_size, self.img_size) * 0.2
            img = img + paper[:,:,np.newaxis]
        
        # Add color distortion
        color_shift = np.random.randn(3) * 0.2
        img = img + color_shift
        
        # Add edge artifacts (print borders)
        border = random.randint(5, 20)
        img[:border, :] *= 0.7
        img[-border:, :] *= 0.7
        img[:, :border] *= 0.7
        img[:, -border:] *= 0.7
        
        return np.clip(img, 0, 1), 1  # 1 for fake
    
    def generate_batch(self, num_images):
        """Generate a batch of synthetic images"""
        images = []
        labels = []
        
        for i in range(num_images):
            if random.random() > 0.5:
                img, label = self.generate_real_iris()
            else:
                img, label = self.generate_fake_iris()
            
            images.append(img)
            labels.append(label)
        
        return np.array(images), np.array(labels)