# # import os
# # BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # iris_app/
# # MODEL_PATH = os.path.join(BASE_DIR, "models", "resnet50_imagenet.h5")
# # GALLERY_PATH = os.path.join(BASE_DIR, "models", "iris_gallery_fixed.pkl")
# # PAD_MODEL_PATH   = os.path.join(BASE_DIR, "models", "dnet_pad_model.pth")
# # # GAN_MODEL_PATH   = os.path.join(BASE_DIR, "models", "gan_model.pth")
# # UPLOAD_FOLDER    = "static/uploads"
# # ALLOWED_EXT      = {".jpg", ".jpeg", ".png", ".bmp"}
# # IMG_SIZE         = (224, 224)
# # COSINE_WEIGHT    = 0.85
# # COSINE_THRESHOLD = 0.72
# # HYBRID_THRESHOLD = 0.40


# # import os

# # class Config:
# #     # Base directory
# #     BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    
# #     # Upload folders
# #     UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
# #     GENERATED_FOLDER = os.path.join(BASE_DIR, 'static', 'generated')
# #     MODEL_FOLDER = os.path.join(BASE_DIR, 'models')
    
# #     # Create directories if they don't exist
# #     os.makedirs(UPLOAD_FOLDER, exist_ok=True)
# #     os.makedirs(GENERATED_FOLDER, exist_ok=True)
    
# #     # Allowed extensions
# #     ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'bmp', 'tiff'}
    
# #     # Max file size (16MB)
# #     MAX_CONTENT_LENGTH = 16 * 1024 * 1024
    
# #     # GAN settings
# #     Z_DIM = 128
# #     IMAGE_SIZE = 256


# import os

# class Config:
#     # ─────────────────────────────────────────
#     # Base Directory
#     # ─────────────────────────────────────────
#     BASE_DIR = os.path.abspath(os.path.dirname(__file__))

#     # ─────────────────────────────────────────
#     # Folders
#     # # ─────────────────────────────────────────
#     MODEL_FOLDER     = os.path.join(BASE_DIR, "models")
#     UPLOAD_FOLDER    = os.path.join(BASE_DIR, "static", "uploads")
#     GENERATED_FOLDER = os.path.join(BASE_DIR, "static", "generated")

#     # Create folders if not exist
#     os.makedirs(UPLOAD_FOLDER, exist_ok=True)
#     os.makedirs(GENERATED_FOLDER, exist_ok=True)

#     # ─────────────────────────────────────────
#     # Model Paths
#     # ─────────────────────────────────────────
#     # MODEL_PATH      = os.path.join(MODEL_FOLDER, "resnet50_imagenet.h5")
#     GALLERY_PATH    = os.path.join(MODEL_FOLDER, "iris_gallery_fixed.pkl")
#     # PAD_MODEL_PATH  = os.path.join(MODEL_FOLDER, "dnet_pad_model.pth")
#     # GAN_MODEL_PATH  = os.path.join(MODEL_FOLDER, "gan_model.pth")

#     # ─────────────────────────────────────────
#     # Image Settings
#     # ─────────────────────────────────────────
#     IMG_SIZE   = (224, 224)
#     IMAGE_SIZE = 256   # For GAN output

#     # ─────────────────────────────────────────
#     # File Handling
#     # ─────────────────────────────────────────
#     ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
#     MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB

#     # ─────────────────────────────────────────
#     # Recognition Thresholds
#     # ─────────────────────────────────────────
#     COSINE_WEIGHT    = 0.85
#     COSINE_THRESHOLD = 0.72
#     HYBRID_THRESHOLD = 0.40

#     # ─────────────────────────────────────────
#     # GAN Settings
#     # ─────────────────────────────────────────
#     Z_DIM = 128




import os

class Config:
    # ─────────────────────────────────────────
    # Base Directory
    # ─────────────────────────────────────────
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))

    # ─────────────────────────────────────────
    # Folders
    # # ─────────────────────────────────────────
    MODEL_FOLDER     = os.path.join(BASE_DIR, "models")
    UPLOAD_FOLDER    = os.path.join(BASE_DIR, "static", "uploads")
    GENERATED_FOLDER = os.path.join(BASE_DIR, "static", "generated")

    # Create folders if not exist
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(GENERATED_FOLDER, exist_ok=True)

    # ─────────────────────────────────────────
    # Model Paths
    # ─────────────────────────────────────────
    # MODEL_PATH      = os.path.join(MODEL_FOLDER, "resnet50_imagenet.h5")
    GALLERY_PATH    = os.path.join(MODEL_FOLDER, "iris_gallery_fixed.pkl")
    # PAD_MODEL_PATH  = os.path.join(MODEL_FOLDER, "dnet_pad_model.pth")
    # GAN_MODEL_PATH  = os.path.join(MODEL_FOLDER, "gan_model.pth")

    # ─────────────────────────────────────────
    # Image Settings
    # ─────────────────────────────────────────
    IMG_SIZE   = (224, 224)
    IMAGE_SIZE = 256   # For GAN output

    # ─────────────────────────────────────────
    # File Handling
    # ─────────────────────────────────────────
    ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB

    # ─────────────────────────────────────────
    # Recognition Thresholds
    # ─────────────────────────────────────────
    COSINE_WEIGHT    = 0.85
    COSINE_THRESHOLD = 0.72
    HYBRID_THRESHOLD = 0.40

    # ─────────────────────────────────────────
    # GAN Settings
    # ─────────────────────────────────────────
    Z_DIM = 128