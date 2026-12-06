import cv2
import numpy as np
import matplotlib.pyplot as plt
import random
import urllib.request

# Step 1: Attempt to download a sample image from the internet (using 'main' branch)
image_url = "https://raw.githubusercontent.com/scikit-image/scikit-image/main/skimage/data/chelsea.png"
try:
    urllib.request.urlretrieve(image_url, "image.jpg")
except Exception as e:
    print(f"Warning: Online download failed ({e}). Generating a high-contrast synthetic image.")
    
    # Generate a dark background (low values: around 30)
    fallback_img = np.random.normal(30, 5, (300, 300)).astype(np.int16)
    fallback_img = np.clip(fallback_img, 0, 255).astype(np.uint8)
    
    # Add a very bright foreground circle in the center (high values: around 220)
    cv2.circle(fallback_img, (150, 150), 70, 220, -1)
    
    # Add a secondary bright pattern (cross) to make it visually interesting
    cv2.rectangle(fallback_img, (135, 50), (165, 250), 200, -1)
    cv2.rectangle(fallback_img, (50, 135), (250, 165), 200, -1)
    
    # Re-draw the center core to look like a bright target
    cv2.circle(fallback_img, (150, 150), 40, 255, -1)
    
    # Save the high-contrast image
    cv2.imwrite("image.jpg", fallback_img)

# Load grayscale image
img = cv2.imread('image.jpg', 0)

if img is None:
    raise ValueError("Image not found or could not be loaded!")

# Step 2: Initialize GWO parameters
wolves = 20
iterations = 50

# Step 3: Define fitness function
def fitness(threshold):
    threshold = int(threshold)

    foreground = img[img > threshold]
    background = img[img <= threshold]

    if len(foreground) == 0 or len(background) == 0:
        return 0

    # Between-class variance (Otsu criterion)
    w1 = len(background) / img.size
    w2 = len(foreground) / img.size

    m1 = np.mean(background)
    m2 = np.mean(foreground)

    score = w1 * w2 * (m1 - m2) ** 2

    return score

# Step 4: Initialize wolf positions
positions = np.random.uniform(0, 255, wolves)

# Step 5: GWO algorithm
for t in range(iterations):

    scores = [fitness(p) for p in positions]

    alpha = positions[np.argmax(scores)]
    sorted_pos = positions[np.argsort(scores)[::-1]]

    beta = sorted_pos[1]
    delta = sorted_pos[2]

    a = 2 - 2 * t / iterations

    for i in range(wolves):
        r1, r2 = random.random(), random.random()
        A1 = 2 * a * r1 - a
        C1 = 2 * r2

        D_alpha = abs(C1 * alpha - positions[i])
        X1 = alpha - A1 * D_alpha

        r1, r2 = random.random(), random.random()
        A2 = 2 * a * r1 - a
        C2 = 2 * r2

        D_beta = abs(C2 * beta - positions[i])
        X2 = beta - A2 * D_beta

        r1, r2 = random.random(), random.random()
        A3 = 2 * a * r1 - a
        C3 = 2 * r2

        D_delta = abs(C3 * delta - positions[i])
        X3 = delta - A3 * D_delta

        positions[i] = np.clip((X1 + X2 + X3) / 3, 0, 255)

# Step 6: Get optimal threshold
best_threshold = int(alpha)

# Step 7: Perform image segmentation
segmented = np.where(img > best_threshold, 255, 0).astype(np.uint8)

# Step 8: Display results
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap='gray')
plt.title("Original Image (Gray Levels)")
plt.axis('off')

plt.subplot(1, 2, 2)
plt.imshow(segmented, cmap='gray')
plt.title("Segmented Image (Clean Binary)")
plt.axis('off')

plt.show()

print("Optimal Threshold:", best_threshold)
