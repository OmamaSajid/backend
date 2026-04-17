# import numpy as np
# import cv2
# from sklearn.metrics.pairwise import cosine_similarity
# from scipy.stats import weibull_min
# from tensorflow.keras.models import load_model
# from tensorflow.keras.applications.resnet import preprocess_input
# # from config import MODEL_PATH, IMG_SIZE, COSINE_WEIGHT, COSINE_THRESHOLD, HYBRID_THRESHOLD
# from config import Config
# from gallery import load_gallery
# import os
# from huggingface_hub import hf_hub_download
# MODEL_REPO = "Omamaa12/iris-models"
# model_path = hf_hub_download(
#     repo_id=MODEL_REPO,
#     filename="resnet50_imagenet.h5",
#     token=os.getenv("HF_TOKEN")
# )

# base_model = load_model(model_path)
# # Load model
# # base_model = load_model( Config.MODEL_PATH)

# # Load gallery
# gallery_data = load_gallery()
# gallery        = gallery_data["gallery"]
# weibull_models = gallery_data["weibull_models"]
# mean_all       = gallery_data["mean_all"]
# std_all        = gallery_data["std_all"]

# # def embed_image(path):
# #     img = cv2.imread(path)
# #     h, w = img.shape[:2]
# #     crop = img[h//4:3*h//4, w//4:3*w//4]
# #     img = cv2.resize(crop,  Config.IMG_SIZE)
# #     if len(img.shape) == 2 or img.shape[2] == 1:
# #         img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
# #     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
# #     img_prep = preprocess_input(np.expand_dims(img.astype(np.float32), axis=0))
# #     emb = base_model.predict(img_prep, verbose=0).flatten()
# #     emb = (emb - mean_all) / std_all
# #     emb = emb / (np.linalg.norm(emb)+1e-10)
# #     return emb

# # def predict_hybrid(vec):
# #     sims = {c: cosine_similarity(emb, vec.reshape(1,-1)).max() for c, emb in gallery.items()}
# #     pred_class = max(sims, key=sims.get)
# #     cosine_score = sims[pred_class]
# #     if cosine_score <  Config.COSINE_THRESHOLD:
# #         return "unknown", cosine_score

# #     mean_vec = gallery[pred_class].mean(axis=0)
# #     dist = np.linalg.norm(vec - mean_vec)
# #     shape, loc, scale = weibull_models[pred_class]
# #     evt_prob = 1 - weibull_min.cdf(dist, shape, loc=loc, scale=scale)
# #     hybrid =  Config.COSINE_WEIGHT * cosine_score + (1 -  Config.COSINE_WEIGHT) * evt_prob
# #     if hybrid <  Config.HYBRID_THRESHOLD:
# #         return "unknown", hybrid
# #     return pred_class, hybrid


# def embed_image(path):
#     img = cv2.imread(path)
#     if img is None:
#         raise ValueError(f"Cannot read image: {path}")

#     h, w = img.shape[:2]
#     crop = img[h//4:3*h//4, w//4:3*w//4]

#     img = cv2.resize(crop, Config.IMG_SIZE)

#     if len(img.shape) == 2 or img.shape[2] == 1:
#         img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

#     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

#     img_prep = preprocess_input(np.expand_dims(img.astype(np.float32), axis=0))
#     emb = base_model.predict(img_prep, verbose=0).flatten()

#     emb = (emb - mean_all) / std_all
#     emb = emb / (np.linalg.norm(emb) + 1e-10)

#     return emb


# def predict_hybrid(vec):
#     sims = {
#         c: cosine_similarity(emb, vec.reshape(1, -1)).max()
#         for c, emb in gallery.items()
#     }

#     pred_class  = max(sims, key=sims.get)
#     cosine_score = sims[pred_class]

#     if cosine_score < Config.COSINE_THRESHOLD:
#         return "unknown", cosine_score

#     mean_vec = gallery[pred_class].mean(axis=0)
#     dist     = np.linalg.norm(vec - mean_vec)

#     shape, loc, scale = weibull_models[pred_class]
#     evt_prob = 1 - weibull_min.cdf(dist, shape, loc=loc, scale=scale)

#     hybrid = Config.COSINE_WEIGHT * cosine_score + (1 - Config.COSINE_WEIGHT) * evt_prob

#     if hybrid < Config.HYBRID_THRESHOLD:
#         return "unknown", hybrid

#     return pred_class, hybrid




import os
import numpy as np
import cv2
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import weibull_min
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.resnet import preprocess_input
from huggingface_hub import hf_hub_download

from config import Config
from gallery import load_gallery

# ─────────────────────────────────────────
# HuggingFace repo (set HF_TOKEN env var if repo is private)
# ─────────────────────────────────────────
MODEL_REPO = "Omamaa12/iris-models"
HF_TOKEN   = os.getenv("HF_TOKEN")


# ─────────────────────────────────────────
# Load ResNet50 from HuggingFace
# ─────────────────────────────────────────
print("⏳ Downloading ResNet50 from HuggingFace…")
_resnet_path = hf_hub_download(
    repo_id=MODEL_REPO,
    filename="resnet50_imagenet.h5",
    token=HF_TOKEN,
)
base_model = load_model(_resnet_path)
print("✅ ResNet50 ready.")


# ─────────────────────────────────────────
# Load gallery from HuggingFace
# ─────────────────────────────────────────
print("⏳ Downloading iris gallery from HuggingFace…")
_gallery_path = hf_hub_download(
    repo_id=MODEL_REPO,
    filename="iris_gallery_fixed.pkl",
    token=HF_TOKEN,
)
# Temporarily point Config.GALLERY_PATH to the downloaded file so
# gallery.py's load_gallery() can find it without modification.
Config.GALLERY_PATH = _gallery_path

gallery_data   = load_gallery()
gallery        = gallery_data["gallery"]        # {class: np.array of normed embeddings}
weibull_models = gallery_data["weibull_models"] # {class: (shape, loc, scale)}
mean_all       = gallery_data["mean_all"]
std_all        = gallery_data["std_all"]
print(f"✅ Gallery loaded — {len(gallery)} identities.")


# ─────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────
def embed_image(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")

    h, w = img.shape[:2]
    crop = img[h//4:3*h//4, w//4:3*w//4]
    img  = cv2.resize(crop, Config.IMG_SIZE)

    if len(img.shape) == 2 or img.shape[2] == 1:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    img     = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_arr = preprocess_input(np.expand_dims(img.astype(np.float32), axis=0))

    emb = base_model.predict(img_arr, verbose=0).flatten()
    emb = (emb - mean_all) / std_all
    emb = emb / (np.linalg.norm(emb) + 1e-10)
    return emb


# ─────────────────────────────────────────
# Hybrid prediction (cosine + Weibull EVT)
# ─────────────────────────────────────────
def predict_hybrid(vec):
    sims = {
        c: cosine_similarity(emb, vec.reshape(1, -1)).max()
        for c, emb in gallery.items()
    }

    pred_class   = max(sims, key=sims.get)
    cosine_score = sims[pred_class]

    if cosine_score < Config.COSINE_THRESHOLD:
        return "unknown", cosine_score

    mean_vec         = gallery[pred_class].mean(axis=0)
    dist             = np.linalg.norm(vec - mean_vec)
    shape, loc, scale = weibull_models[pred_class]
    evt_prob         = 1 - weibull_min.cdf(dist, shape, loc=loc, scale=scale)

    hybrid = Config.COSINE_WEIGHT * cosine_score + (1 - Config.COSINE_WEIGHT) * evt_prob

    if hybrid < Config.HYBRID_THRESHOLD:
        return "unknown", hybrid

    return pred_class, hybrid
