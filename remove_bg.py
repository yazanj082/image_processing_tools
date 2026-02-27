import cv2
import numpy as np
import os

def remove_background(image_path, output_path, dark_thresh=100, light_thresh=220):
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not load image at {image_path}")
        return

    # Convert to grayscale to evaluate pixel brightness
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Create a "Soft Alpha Mask"
    # Pixels darker than dark_thresh -> Alpha = 255 (fully opaque)
    # Pixels lighter than light_thresh -> Alpha = 0 (fully transparent)
    # Pixels in between are linearly interpolated
    
    # Ensure float for math
    gray_float = gray.astype(np.float32)
    
    # Calculate alpha map (0.0 to 1.0)
    # y = (light_thresh - x) / (light_thresh - dark_thresh)
    alpha = (light_thresh - gray_float) / (light_thresh - dark_thresh)
    
    # Clip values to explicitly be between 0.0 and 1.0
    alpha = np.clip(alpha, 0.0, 1.0)
    
    # Convert to 0-255 scale
    alpha_mask = (alpha * 255).astype(np.uint8)

    # 2. Modify RGB Channels to extract and use the original ink color
    # By making the color uniform (using the actual ink color), we prevent 
    # edge pixels from capturing the white background (halo effect).
    
    color_thresh = (dark_thresh + light_thresh) // 2
    ink_mask = (gray < color_thresh).astype(np.uint8) * 255
    
    if np.any(ink_mask):
        avg_color = cv2.mean(img, mask=ink_mask)[:3]
    else:
        avg_color = (0, 0, 0)

    uniform_color_img = np.zeros_like(img)
    uniform_color_img[:] = avg_color

    # Create BGRA image using the extracted uniform original color and the soft alpha mask
    b, g, r = cv2.split(uniform_color_img)
    bgra = cv2.merge([b, g, r, alpha_mask])

    # Save output
    cv2.imwrite(output_path, bgra)
    print(f"Saved image with soft background removal: {output_path}")


if __name__ == "__main__":
    # Work on the first screenshot
    input_img = "/home/yazan/Downloads/image2.png"
    output_img = "/home/yazan/Downloads/image_processing/output/no_bg_single.png"
    
    os.makedirs(os.path.dirname(output_img), exist_ok=True)
    remove_background(input_img, output_img)
