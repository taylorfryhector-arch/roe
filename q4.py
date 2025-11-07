import base64
import os

# 🔹 Change this to your image filename
image_path = "q4.png"

# Detect file type automatically (png, jpg, etc.)
file_ext = os.path.splitext(image_path)[1][1:]  # e.g. "png"

# Convert to Base64
with open(image_path, "rb") as img_file:
    base64_str = base64.b64encode(img_file.read()).decode("utf-8")

# Make it a proper data URL
data_url = f"data:image/{file_ext};base64,{base64_str}"

# Print the result
print("\n✅ Base64 Image URL:\n")
print(data_url)  # preview first 300 chars
print(f"\nFull string length: {len(data_url)} characters")
