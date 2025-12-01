"""
Automated ML Pipeline for ESP32 Binary Classification
"""

import os
import sys
import subprocess
import shutil
import random
import argparse
import requests
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageOps, ImageEnhance, ImageFilter
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras import layers, regularizers
import matplotlib.pyplot as plt

# Configuration
SIZE = (96, 96)
AUG_REPEAT = 6
BATCH_SIZE = 32
EPOCHS = 30

# Background image URLs
BACKGROUND_URLS = [
    # Indoor scenes
    "https://images.unsplash.com/photo-1556912172-45b7abe8b7e1?w=400",
    "https://images.unsplash.com/photo-1484154218962-a197022b5858?w=400",
    "https://images.unsplash.com/photo-1502672260266-1c1ef2d93688?w=400",
    "https://images.unsplash.com/photo-1616486338812-3dadae4b4ace?w=400",
    "https://images.unsplash.com/photo-1600210492486-724fe5c67fb0?w=400",
    # Outdoor scenes
    "https://images.unsplash.com/photo-1501594907352-04cda38ebc29?w=400",
    "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=400",
    "https://images.unsplash.com/photo-1470071459604-3b5ec3a7fe05?w=400",
    "https://images.unsplash.com/photo-1441974231531-c6227db76b6e?w=400",
    # Walls/textures
    "https://images.unsplash.com/photo-1494438639946-1ebd1d20bf85?w=400",
    "https://images.unsplash.com/photo-1533090161767-e6ffed986c88?w=400",
    "https://images.unsplash.com/photo-1513002749550-c59d786b8e6c?w=400",
    # Office/workspace
    "https://images.unsplash.com/photo-1497366754035-f200968a6e72?w=400",
    "https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=400",
    "https://images.unsplash.com/photo-1524758631624-e2822e304c36?w=400",
    # Abstract/blurred
    "https://images.unsplash.com/photo-1550684376-efcbd6e3f031?w=400",
    "https://images.unsplash.com/photo-1506905925346-21bda4d32df4?w=400",
    "https://images.unsplash.com/photo-1579546929662-711aa81148cf?w=400",
    # Kitchen/home
    "https://images.unsplash.com/photo-1556909114-f6e7ad7d3136?w=400",
    "https://images.unsplash.com/photo-1586023492125-27b2c045efd7?w=400"
]

class MLPipeline:
    def __init__(self, video_class_a, esp32_port=None, auto_upload=False):
        self.video_class_a = video_class_a  # Your target class (e.g., Person)
        self.esp32_port = esp32_port
        self.auto_upload = auto_upload
        
        # Create directory structure
        self.setup_directories()
        
    def setup_directories(self):
        dirs = [
            'frames/classA', 'frames/classB',
            'data/classA', 'data/classB',
            'model', 'src' 
        ]
        for d in dirs:
            os.makedirs(d, exist_ok=True)
        print("Class A: Your target (e.g., Person)")
        print("Class B: Everything else")
    
    def download_background_images(self):
        print("Downloading background images...")
        
        successful_downloads = 0
        for i, url in enumerate(BACKGROUND_URLS):
            try:
                response = requests.get(url, timeout=10)
                if response.status_code == 200:
                    img = Image.open(BytesIO(response.content))
                    img = ImageOps.fit(img, SIZE)
                    img.save(f'frames/classB/bg_{i:03d}.jpg')
                    successful_downloads += 1
                    print(f"  Downloaded background {i+1}/{len(BACKGROUND_URLS)}")
                else:
                    print(f"  Failed to download {url}")
            except Exception as e:
                print(f"  Error downloading {url}: {e}")
        
        print(f"Downloaded {successful_downloads} background images for 'everything else' class")
        
        # If downloads failed, generate synthetic backgrounds
        if successful_downloads < 10:
            print("Generating synthetic backgrounds to supplement...")
            self.generate_synthetic_backgrounds(20 - successful_downloads)
    
    def generate_synthetic_backgrounds(self, count):
        for i in range(count):
            # Create different types of backgrounds
            if i % 4 == 0:
                # Solid color backgrounds
                color = (random.randint(100, 200), random.randint(100, 200), random.randint(100, 200))
                img = Image.new('RGB', SIZE, color)
            elif i % 4 == 1:
                # Gradient backgrounds
                img = Image.new('RGB', SIZE)
                pixels = img.load()
                for x in range(SIZE[0]):
                    for y in range(SIZE[1]):
                        r = int(100 + (x / SIZE[0]) * 100)
                        g = int(100 + (y / SIZE[1]) * 100)
                        b = random.randint(100, 200)
                        pixels[x, y] = (r, g, b)
            elif i % 4 == 2:
                # Texture-like backgrounds
                img = Image.new('RGB', SIZE)
                pixels = img.load()
                for x in range(SIZE[0]):
                    for y in range(SIZE[1]):
                        base = random.randint(120, 180)
                        variation = random.randint(-20, 20)
                        pixels[x, y] = (base + variation, base + variation, base + variation)
            else:
                # Pattern backgrounds
                img = Image.new('RGB', SIZE, (150, 150, 150))
            
            img.save(f'frames/classB/synth_bg_{i:03d}.jpg')
        
        print(f"Generated {count} synthetic background images")
    
    def extract_frames(self):
        print("\n" + "="*50)
        print("STEP 1: EXTRACTING FRAMES")
        print("="*50)
        print("Class A: Your target (from video)")
        print("Class B: Everything else (backgrounds + empty scenes)")
        
        # Check if FFmpeg is installed
        try:
            subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("FFmpeg not found")
            sys.exit(1)
        
        # Extract frames for Class A (your target)
        print(f"Extracting frames from {self.video_class_a}...")
        subprocess.run([
            'ffmpeg', '-i', self.video_class_a, '-r', '5',
            'frames/classA/frame_%05d.jpg'
        ], check=True, capture_output=True)
        
        # Download/generate background images for Class B ("everything else")
        print("Setting up 'everything else' class (Class B)...")
        self.download_background_images()
        
        count_a = len(os.listdir('frames/classA'))
        count_b = len(os.listdir('frames/classB'))
        print(f"Extracted {count_a} frames for Class A (your target)")
        print(f"Prepared {count_b} images for Class B (everything else)")
        
    def augment_images(self):
        print("\n" + "="*50)
        print("STEP 2: AUGMENTING IMAGES")
        print("="*50)
        
        def process_folder(src, dst):
            for fname in os.listdir(src):
                if not fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                    continue
                
                path = os.path.join(src, fname)
                im = Image.open(path).convert("RGB")
                im = ImageOps.fit(im, SIZE)
                
                base = os.path.splitext(fname)[0]
                im.save(os.path.join(dst, f"{base}_orig.jpg"))
                
                # Create augmented versions
                for i in range(AUG_REPEAT):
                    aug = im.copy()
                    
                    if random.random() < 0.5:
                        aug = ImageOps.mirror(aug)
                    if random.random() < 0.7:
                        aug = aug.rotate(random.uniform(-25, 25), fillcolor=(128, 128, 128))
                    if random.random() < 0.6:
                        enh = ImageEnhance.Brightness(aug)
                        aug = enh.enhance(random.uniform(0.7, 1.3))
                    if random.random() < 0.6:
                        enh = ImageEnhance.Contrast(aug)
                        aug = enh.enhance(random.uniform(0.7, 1.4))
                    if random.random() < 0.5:
                        enh = ImageEnhance.Color(aug)
                        aug = enh.enhance(random.uniform(0.8, 1.2))
                    if random.random() < 0.4:
                        enh = ImageEnhance.Sharpness(aug)
                        aug = enh.enhance(random.uniform(0.5, 2.0))
                    if random.random() < 0.3:
                        aug = aug.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 2.0)))
                    if random.random() < 0.4:
                        crop_percent = random.uniform(0.8, 0.95)
                        w, h = aug.size
                        new_w, new_h = int(w * crop_percent), int(h * crop_percent)
                        left = random.randint(0, w - new_w)
                        top = random.randint(0, h - new_h)
                        aug = aug.crop((left, top, left + new_w, top + new_h))
                        aug = aug.resize(SIZE)
                    if random.random() < 0.3:
                        img_array = np.array(aug)
                        noise = np.random.normal(0, 10, img_array.shape).astype(np.uint8)
                        noisy = np.clip(img_array.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                        aug = Image.fromarray(noisy)
                    
                    aug.save(os.path.join(dst, f"{base}_aug{i}.jpg"))
        
        print("Processing Class A (your target)...")
        process_folder('frames/classA', 'data/classA')
        
        print("Processing Class B (everything else)...")
        process_folder('frames/classB', 'data/classB')
        
        count_a = len(os.listdir('data/classA'))
        count_b = len(os.listdir('data/classB'))
        print(f"Created {count_a} samples for Class A")
        print(f"Created {count_b} samples for Class B")
    
    def train_model(self):
        print("\n" + "="*50)
        print("STEP 3: TRAINING MODEL")
        print("="*50)
        print("Binary Classification: Your Target vs Everything Else")
        
        # Load dataset - Binary classification
        print("Loading dataset...")
        dataset = image_dataset_from_directory(
            'data',
            labels='inferred',
            label_mode='binary',  # Binary classification
            shuffle=True,
            seed=42,
            batch_size=BATCH_SIZE,
            image_size=SIZE
        )
        
        # Split dataset
        dataset_size = len(list(dataset))
        train_size = int(0.8 * dataset_size)
        
        dataset = dataset.shuffle(buffer_size=1000, seed=42)
        train_dataset = dataset.take(train_size)
        val_dataset = dataset.skip(train_size)
        
        # Data augmentation
        data_augmentation = tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.2),
            layers.RandomZoom(0.2),
            layers.RandomTranslation(0.1, 0.1),
            layers.RandomContrast(0.2),
        ])
        
        train_dataset = train_dataset.map(
            lambda x, y: (data_augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
        
        AUTOTUNE = tf.data.AUTOTUNE
        train_dataset = train_dataset.cache().prefetch(buffer_size=AUTOTUNE)
        val_dataset = val_dataset.cache().prefetch(buffer_size=AUTOTUNE)
        
        print(f"Training batches: {train_size}, Validation batches: {dataset_size - train_size}")
        print(f"Classes: Class A (your target) vs Class B (everything else)")
        
        # Build model - Binary classification
        print("\nBuilding binary classification model...")
        preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input
        
        IMG_SHAPE = SIZE + (3,)
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=IMG_SHAPE,
            include_top=False,
            alpha=0.35,
            weights='imagenet'
        )
        base_model.trainable = False
        
        inputs = tf.keras.Input(shape=(96, 96, 3))
        x = preprocess_input(inputs)
        x = base_model(x, training=False)
        x = layers.Flatten()(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
        x = layers.Dropout(0.4)(x)
        x = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01))(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)  # Binary output
        
        model = tf.keras.Model(inputs, outputs)
        
        # Compile - Binary classification
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.00005),
            loss=tf.keras.losses.BinaryCrossentropy(),  # Binary loss
            metrics=['accuracy']
        )
        
        # Train
        print("\nTraining binary classifier...")
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=7,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=0.000001,
                verbose=1
            )
        ]
        
        history = model.fit(
            train_dataset,
            epochs=EPOCHS,
            validation_data=val_dataset,
            callbacks=callbacks,
            verbose=1
        )
        
        # Evaluate
        loss, accuracy = model.evaluate(val_dataset)
        print(f"\nBinary Training complete!")
        print(f"  Final validation accuracy: {accuracy*100:.2f}%")
        
        self.model = model
        self.history = history
        
    def convert_to_tflite(self):
        print("\n" + "="*50)
        print("STEP 4: CONVERTING TO TFLITE")
        print("="*50)
        
        # Reload dataset for quantization
        val_dataset = image_dataset_from_directory(
            'data',
            labels='inferred',
            label_mode='binary',  # Binary
            shuffle=True,
            seed=42,
            batch_size=BATCH_SIZE,
            image_size=SIZE
        )
        
        # Create int8 quantized model
        print("Creating int8 quantized binary model...")
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        
        def representative_data_gen():
            for input_value, _ in val_dataset.take(100):
                yield [input_value]
        
        converter.representative_dataset = representative_data_gen
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.float32
        converter.inference_output_type = tf.float32
        
        tflite_model_quant = converter.convert()
        
        tflite_path = Path('model/model-int8.tflite')
        tflite_path.write_bytes(tflite_model_quant)
        print(f"Binary quantized model saved: {len(tflite_model_quant)/1024:.2f} KB")
    
    def generate_c_array(self):
        print("\n" + "="*50)
        print("STEP 5: GENERATING C ARRAY")
        print("="*50)
        
        tflite_path = 'model/model-int8.tflite'
        
        # Check if the model file exists
        if not os.path.exists(tflite_path):
            print(f"TFLite model not found: {tflite_path}")
            return False
        
        try:
            # Read the TFLite model as binary
            with open(tflite_path, 'rb') as f:
                model_bytes = f.read()
            
            print(f"Read TFLite model: {len(model_bytes)} bytes")
            
            # Generate C array content
            c_lines = []
            c_lines.append('// Auto-generated from TensorFlow Lite model')
            c_lines.append('')
            c_lines.append('#include <cstddef>')
            c_lines.append('#include <cstdint>')
            c_lines.append('')
            c_lines.append('// Model data array')
            c_lines.append('const unsigned char gmodel[] = {')
            
            # Convert bytes to hex array (16 bytes per line for readability)
            for i in range(0, len(model_bytes), 16):
                chunk = model_bytes[i:i+16]
                hex_line = '  ' + ', '.join([f'0x{byte:02x}' for byte in chunk])
                if i + 16 < len(model_bytes):
                    hex_line += ','
                c_lines.append(hex_line)
            
            c_lines.append('};')
            c_lines.append('')
            c_lines.append('// Model length')
            c_lines.append(f'const unsigned int gmodel_len = {len(model_bytes)};')
            c_lines.append('')
            
            # Write to file
            with open('src/model.cc', 'w') as f:
                f.write('\n'.join(c_lines))
            
            print(f"model.cc generated successfully")
            print(f"  - Model size: {len(model_bytes)} bytes")
            print(f"  - Output file: src/model.cc")
            return True
            
        except Exception as e:
            print(f"Error generating C array: {e}")
            return False
    
    def run(self):
        """Run the complete binary classification pipeline"""
        print("\n" + "="*60)
        print("ESP32 BINARY CLASSIFICATION PIPELINE")
        print("="*60)
        print("Class A: Your target (from video)")
        print("Class B: Everything else (backgrounds, empty space, etc.)")
        
        try:
            self.extract_frames()
            self.augment_images()
            self.train_model()
            self.convert_to_tflite()
            self.generate_c_array()
            
            print("\nBinary Classification Model complete!")
            print(f"  - Class A: Your target")
            print(f"  - Class B: Everything else")
            
            print("\n" + "="*60)
            print("PIPELINE COMPLETE!")
            print("="*60)
            
        except Exception as e:
            print(f"\nError:{e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)

def main():
    parser = argparse.ArgumentParser(description='Binary Classification: Your Target vs Everything Else')
    parser.add_argument('video_class_a', help='Path to Class A video file (your target)')
    parser.add_argument('--port', help='ESP32 serial port (e.g., /dev/ttyUSB0 or COM3)')
    parser.add_argument('--upload', action='store_true', help='Automatically build and upload firmware')
    
    args = parser.parse_args()
    
    pipeline = MLPipeline(
        video_class_a=args.video_class_a,
        esp32_port=args.port,
        auto_upload=args.upload
    )
    
    pipeline.run()

if __name__ == '__main__':
    main()