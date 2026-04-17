# # """
# # Iris Recognition Web App — Real World Version
# # Loads iris_gallery_fixed.pkl and provides:
# #   1. LOGIN  — upload 1 iris image → check identity
# #   2. REGISTER — upload 4 iris images → add new person
# # """

# # import os, pickle, uuid
# # import numpy as np
# # import cv2
# # from flask import Flask, request, jsonify, render_template
# # from flask_cors import CORS
# # from werkzeug.utils import secure_filename
# # from sklearn.metrics.pairwise import cosine_similarity
# # from scipy.stats import weibull_min
# # from tensorflow.keras.models import load_model
# # from tensorflow.keras.applications.resnet import preprocess_input
# # import torch
# # import torch.nn as nn
# # import torch.nn.functional as F
# # import torchvision.transforms as transforms
# # from PIL import Image
# # import matplotlib.pyplot as plt
# # import io
# # import base64

# # # ─────────────────────────────────────────
# # # Config
# # # ─────────────────────────────────────────
# # GALLERY_PATH     = "iris_gallery_fixed.pkl"   # put your .pkl here
# # MODEL_PATH       = "resnet50_imagenet.h5"      # put your .h5 here
# # UPLOAD_FOLDER    = "static/uploads"
# # ALLOWED_EXT      = {".jpg", ".jpeg", ".png", ".bmp"}
# # IMG_SIZE         = (224, 224)
# # COSINE_WEIGHT    = 0.85
# # COSINE_THRESHOLD = 0.72
# # HYBRID_THRESHOLD = 0.40

# # app = Flask(__name__)
# # CORS(app)  # Allow Flutter (any origin) to call this API
# # app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
# # os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# # # ─────────────────────────────────────────
# # # Load model
# # # ─────────────────────────────────────────
# # print("⏳ Loading ResNet50 from local file …")
# # base_model = load_model(MODEL_PATH)
# # print("✅ Model ready.")

# # # ─────────────────────────────────────────
# # # Load gallery
# # # ─────────────────────────────────────────
# # def load_gallery():
# #     if not os.path.exists(GALLERY_PATH):
# #         raise FileNotFoundError(f"Gallery not found: {GALLERY_PATH}")
# #     with open(GALLERY_PATH, "rb") as f:
# #         data = pickle.load(f)
# #     return data

# # def save_gallery(data):
# #     with open(GALLERY_PATH, "wb") as f:
# #         pickle.dump(data, f)

# # gallery_data = load_gallery()
# # gallery        = gallery_data["gallery"]          # {class: np.array of normed embeddings}
# # weibull_models = gallery_data["weibull_models"]   # {class: (shape, loc, scale)}
# # mean_all       = gallery_data["mean_all"]
# # std_all        = gallery_data["std_all"]

# # # ─────────────────────────────────────────
# # # Feature extraction
# # # ─────────────────────────────────────────
# # def embed_image(path):
# #     img = cv2.imread(path)
# #     if img is None:
# #         raise ValueError(f"Cannot read image: {path}")
# #     h, w = img.shape[:2]
# #     crop = img[h//4:3*h//4, w//4:3*w//4]
# #     img = cv2.resize(crop, IMG_SIZE)
# #     if len(img.shape) == 2 or img.shape[2] == 1:
# #         img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
# #     img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
# #     img_prep = preprocess_input(np.expand_dims(img.astype(np.float32), axis=0))
# #     emb = base_model.predict(img_prep, verbose=0).flatten()
# #     # Global normalization (same as training)
# #     emb = (emb - mean_all) / std_all
# #     # L2 normalize
# #     emb = emb / (np.linalg.norm(emb) + 1e-10)
# #     return emb

# # # ─────────────────────────────────────────
# # # Hybrid prediction
# # # ─────────────────────────────────────────
# # def predict_hybrid(vec):
# #     sims = {c: cosine_similarity(emb, vec.reshape(1,-1)).max()
# #             for c, emb in gallery.items()}
# #     pred_class  = max(sims, key=sims.get)
# #     cosine_score = sims[pred_class]

# #     if cosine_score < COSINE_THRESHOLD:
# #         return "unknown", cosine_score

# #     mean_vec = gallery[pred_class].mean(axis=0)
# #     dist     = np.linalg.norm(vec - mean_vec)
# #     shape, loc, scale = weibull_models[pred_class]
# #     evt_prob  = 1 - weibull_min.cdf(dist, shape, loc=loc, scale=scale)
# #     hybrid    = COSINE_WEIGHT * cosine_score + (1 - COSINE_WEIGHT) * evt_prob

# #     if hybrid < HYBRID_THRESHOLD:
# #         return "unknown", hybrid

# #     return pred_class, hybrid

# # # ─────────────────────────────────────────
# # # Helpers
# # # ─────────────────────────────────────────
# # def allowed(filename):
# #     return os.path.splitext(filename)[1].lower() in ALLOWED_EXT

# # def save_upload(file):
# #     ext      = os.path.splitext(secure_filename(file.filename))[1].lower()
# #     filename = uuid.uuid4().hex + ext
# #     path     = os.path.join(app.config["UPLOAD_FOLDER"], filename)
# #     file.save(path)
# #     return path

# # def pad_predict_and_explain_flask(image_path, confidence_threshold=0.6):
# #     """Run PAD model and generate explanation + base64 overlay for Flutter"""
# #     res = pad_predict_and_explain(image_path, confidence_threshold)
    
# #     # Convert overlay heatmap to base64
# #     overlay_img = res['heatmap_image']
# #     pil_img = Image.fromarray(np.uint8(overlay_img))
# #     buffered = io.BytesIO()
# #     pil_img.save(buffered, format="PNG")
# #     heatmap_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
    
# #     return {
# #         "prediction": res["prediction"],
# #         "confidence": res["confidence"],
# #         "heatmap_base64": heatmap_base64
# #     }

# # # ─────────────────────────────────────────
# # # Routes
# # # ─────────────────────────────────────────
# # @app.route("/")
# # def index():
# #     return render_template("index.html")


# # @app.route("/login", methods=["POST"])
# # def login():
# #     if "image" not in request.files:
# #         return jsonify(success=False, message="No image provided."), 400
# #     f = request.files["image"]
# #     if not allowed(f.filename):
# #         return jsonify(success=False, message="Unsupported file type."), 400
# #     try:
# #         path  = save_upload(f)
# #         # Iris recognition
# #         vec   = embed_image(path)
# #         label, score = predict_hybrid(vec)
# #         # PAD prediction + overlay
# #         pad_res = pad_predict_and_explain_flask(path)
# #         os.remove(path)

# #         if label == "unknown":
# #             return jsonify(
# #                 success=False,
# #                 identity=None,
# #                 iris_score=round(float(score),4),
# #                 pad_prediction=pad_res["prediction"],
# #                 pad_confidence=pad_res["confidence"],
# #                 message="Identity not recognized."
# #             )

# #         return jsonify(
# #             success=True,
# #             identity=label,
# #             iris_score=round(float(score),4),
# #             pad_prediction=pad_res["prediction"],
# #             pad_confidence=pad_res["confidence"],
# #             message=f"Welcome, {label}!"
# #         )
# #     except Exception as e:
# #         return jsonify(success=False, message=str(e)), 500
# # # def login():
# # #     if "image" not in request.files:
# # #         return jsonify(success=False, message="No image provided."), 400
# # #     f = request.files["image"]
# # #     if not allowed(f.filename):
# # #         return jsonify(success=False, message="Unsupported file type."), 400
# # #     try:
# # #         path  = save_upload(f)
# # #         vec   = embed_image(path)
# # #         label, score = predict_hybrid(vec)
# # #         os.remove(path)
# # #         if label == "unknown":
# # #             return jsonify(success=False, identity=None,
# # #                            message="Identity not recognized.",
# # #                            score=round(float(score), 4))
# # #         return jsonify(success=True, identity=label,
# # #                        message=f"Welcome, {label}!",
# # #                        score=round(float(score), 4))
# # #     except Exception as e:
# # #         return jsonify(success=False, message=str(e)), 500

# # @app.route("/register", methods=["POST"])
# # def register():
# #     person_id = request.form.get("person_id", "").strip()
# #     if not person_id:
# #         return jsonify(success=False, message="Person ID is required."), 400

# #     files = request.files.getlist("images")
# #     if len(files) < 2:
# #         return jsonify(success=False, message="Upload at least 2 images."), 400

# #     embeddings = []
# #     saved_paths = []
# #     try:
# #         for f in files:
# #             if not allowed(f.filename):
# #                 continue
# #             path = save_upload(f)
# #             saved_paths.append(path)
# #             emb  = embed_image(path)
# #             embeddings.append(emb)

# #         if len(embeddings) < 2:
# #             return jsonify(success=False, message="Need at least 2 valid iris images."), 400

# #         emb_matrix = np.array(embeddings)
# #         # Update gallery
# #         if person_id in gallery:
# #             gallery[person_id] = np.vstack([gallery[person_id], emb_matrix])
# #         else:
# #             gallery[person_id] = emb_matrix

# #         # Refit Weibull for this person
# #         mean_vec  = gallery[person_id].mean(axis=0)
# #         dists     = np.linalg.norm(gallery[person_id] - mean_vec, axis=1)
# #         tail_size = max(3, int(0.07 * len(dists)))
# #         tail      = np.sort(dists)[-tail_size:]
# #         shape, loc, scale = weibull_min.fit(tail, floc=0)
# #         weibull_models[person_id] = (shape, loc, scale)

# #         # Persist
# #         gallery_data["gallery"]        = gallery
# #         gallery_data["weibull_models"] = weibull_models
# #         save_gallery(gallery_data)

# #         return jsonify(success=True,
# #                        message=f"'{person_id}' registered with {len(embeddings)} images.",
# #                        person_id=person_id,
# #                        total_registered=len(gallery))
# #     except Exception as e:
# #         return jsonify(success=False, message=str(e)), 500
# #     finally:
# #         for p in saved_paths:
# #             if os.path.exists(p):
# #                 os.remove(p)

# # @app.route("/gallery_info")
# # def gallery_info():
# #     return jsonify(total_persons=len(gallery),
# #                    persons=list(gallery.keys())[:20])  # first 20 only

# # # ─────────────────────────────────────────
# # # PAD Model + XAI Setup
# # # ─────────────────────────────────────────

# # class DNetPAD(nn.Module):
# #     def __init__(self, num_classes=2):
# #         super(DNetPAD, self).__init__()
# #         self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
# #         self.bn1 = nn.BatchNorm2d(32)
# #         self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
# #         self.bn2 = nn.BatchNorm2d(64)
# #         self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
# #         self.bn3 = nn.BatchNorm2d(128)
# #         self.conv4 = nn.Conv2d(128, 256, 3, padding=1)
# #         self.bn4 = nn.BatchNorm2d(256)
# #         self.pool = nn.MaxPool2d(2, 2)
# #         self.dropout = nn.Dropout(0.5)
# #         self.gap = nn.AdaptiveAvgPool2d(1)
# #         self.fc1 = nn.Linear(256, 128)
# #         self.fc2 = nn.Linear(128, 64)
# #         self.fc3 = nn.Linear(64, num_classes)
# #         self.last_conv_output = None

# #     def forward(self, x):
# #         x = F.relu(self.bn1(self.conv1(x))); x = self.pool(x)
# #         x = F.relu(self.bn2(self.conv2(x))); x = self.pool(x)
# #         x = F.relu(self.bn3(self.conv3(x))); x = self.pool(x)
# #         x = F.relu(self.bn4(self.conv4(x))); self.last_conv_output = x; x = self.pool(x)
# #         x = self.gap(x)
# #         x = x.view(x.size(0), -1)
# #         x = F.relu(self.fc1(x)); x = self.dropout(x)
# #         x = F.relu(self.fc2(x)); x = self.dropout(x)
# #         x = self.fc3(x)
# #         return x

# # # Initialize model
# # PAD_MODEL_PATH = "dnet_pad_model.pth"  # your trained PAD model
# # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# # pad_model = DNetPAD(num_classes=2).to(device)
# # pad_model.load_state_dict(torch.load(PAD_MODEL_PATH, map_location=device))
# # pad_model.eval()

# # # Transform for PAD images
# # pad_transform = transforms.Compose([
# #     transforms.Resize((224, 224)),
# #     transforms.ToTensor(),
# #     transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
# # ])
# # def pad_predict_and_explain(image_path, confidence_threshold=0.6):
# #     """Run PAD model and generate explanation as text + heatmap"""
# #     from matplotlib import cm
# #     # Load and preprocess
# #     img = Image.open(image_path).convert("RGB")
# #     input_tensor = pad_transform(img).unsqueeze(0).to(device)

# #     # Prediction
# #     with torch.no_grad():
# #         outputs = pad_model(input_tensor)
# #         probs = torch.softmax(outputs, dim=1)
# #         pred_class = torch.argmax(probs, dim=1).item()
# #         confidence = probs[0, pred_class].item()
# #         label = "Fake" if pred_class == 1 else "Real"

# #     # Generate simple Grad-CAM overlay
# #     try:
# #         pad_model.zero_grad()
# #         outputs[0, pred_class].backward(retain_graph=True)
# #         activations = pad_model.last_conv_output
# #         gradients = activations.grad if activations.grad is not None else torch.ones_like(activations)
# #         pooled_gradients = torch.mean(gradients, dim=[0,2,3])
# #         for i in range(activations.shape[1]):
# #             activations[:,i,:,:] *= pooled_gradients[i]
# #         heatmap = torch.mean(activations, dim=1).squeeze().cpu().numpy()
# #         heatmap = np.maximum(heatmap, 0)
# #         if np.max(heatmap) > 0:
# #             heatmap /= np.max(heatmap)
# #         heatmap = cv2.resize(heatmap, (224,224))
# #         heatmap_colored = cv2.applyColorMap(np.uint8(255*heatmap), cv2.COLORMAP_JET)
# #         heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
# #         overlay = cv2.addWeighted(np.array(img.resize((224,224))), 0.6, heatmap_colored, 0.4, 0)
# #     except Exception:
# #         overlay = np.array(img.resize((224,224)))

# #     return {
# #         "prediction": label,
# #         "confidence": round(float(confidence),3),
# #         "heatmap_image": overlay
# #     }
# # if __name__ == "__main__":
# #     app.run(debug=True, host="0.0.0.0", port=5000)




# import traceback

# from PIL import Image
# import numpy as np
# import torch
# from flask import Flask, request, jsonify, render_template
# from flask_cors import CORS

# from iris_recognition import embed_image, predict_hybrid,weibull_models, gallery_data,gallery
# # from pad_model import pad_predict_and_explain
# from utils import allowed, save_upload, to_base64
# from gallery import save_gallery, load_gallery

# import os
# import torchvision.transforms as transforms
# import torchvision.utils as vutils
# import io
# from flask import send_file
# from config import Config
# from datetime import datetime
# from models import (
#     load_phase1_model, load_phase2_model, load_gan_model,
#     phase1_transform, phase2_transform,
#     device, Generator
# )
# from utils import save_uploaded_file, allowed_file
# from models import pad_explainable
# from scipy.stats import weibull_min
# app = Flask(__name__)
# CORS(app)
# # # gan = GAN(checkpoint_path="gan_model.pth")
# # gan = GAN(checkpoint_path=GAN_MODEL_PATH)
# print("🚀 Loading models...")

# # Phase 1 Model
# phase1_model = load_phase1_model(
#     os.path.join(Config.MODEL_FOLDER, "phase1_iris_classifier.pth")
# )
# print("✅ Phase 1 model loaded")

# # Phase 2 Model
# phase2_model = load_phase2_model(
#     os.path.join(Config.MODEL_FOLDER, "dnet_pad_model.pth")
# )
# print("✅ Phase 2 model loaded")
# try:
#     gan_model = load_gan_model(
#         os.path.join(Config.MODEL_FOLDER, "gan_model.pth"),
#         z_dim=Config.Z_DIM
#     )
#     print("✅ GAN model loaded")
# except Exception as e:
#     print(f"⚠️ GAN model not loaded: {e}")
#     gan_model = None

# print(f"💻 Using device: {device}")

# @app.route("/")
# def index():
#     return render_template("index.html")

# # @app.route("/login", methods=["POST"])
# # def login():
# #     if "image" not in request.files:
# #         return jsonify(success=False, message="No image provided."), 400

# #     f = request.files["image"]

# #     if not allowed(f.filename):
# #         return jsonify(success=False, message="Unsupported file type."), 400

# #     path = save_upload(f)

# #     try:
# #         vec = embed_image(path)
# #         label, score = predict(vec)

# #     finally:
# #         os.remove(path)

# #     return jsonify(
# #         success=(label is not None),
# #         identity=label,
# #         iris_score=round(float(score), 4)
# #     )


# @app.route("/login", methods=["POST"])
# def login():
#     if "image" not in request.files:
#         return jsonify(success=False, message="No image provided."), 400

#     f = request.files["image"]

#     if not allowed(f.filename):
#         return jsonify(success=False, message="Unsupported file type."), 400

#     try:
#         # path = save_upload(f, app.config["UPLOAD_FOLDER"])
#         path = save_upload(f)
#         vec = embed_image(path)
#         label, score = predict_hybrid(vec)

#         os.remove(path)

#         if label == "unknown":
#             return jsonify(
#                 success=False,
#                 identity=None,
#                 message="Identity not recognized.",
#                 score=round(float(score), 4)
#             )

#         return jsonify(
#             success=True,
#             identity=label,
#             message=f"Welcome, {label}!",
#             score=round(float(score), 4)
#         )

#     except Exception as e:
#         return jsonify(success=False, message=str(e)), 500


# # @app.route("/login", methods=["POST"])
# # def login():
# #     print("\n================ LOGIN REQUEST =================")

# #     try:
# #         print("📥 Request files:", request.files)

# #         if "image" not in request.files:
# #             print("❌ No image key in request.files")
# #             return jsonify(success=False, message="No image provided."), 400

# #         f = request.files["image"]
# #         print("📸 File received:", f.filename)

# #         if not allowed(f.filename):
# #             print("❌ File type not allowed:", f.filename)
# #             return jsonify(success=False, message="Unsupported file type."), 400

# #         print("💾 Saving upload...")

# #         path = save_upload(f)
# #         print("📁 Saved path:", path)

# #         print("🧠 Extracting embedding...")
# #         vec = embed_image(path)
# #         print("✅ Embedding shape:", vec.shape)

# #         print("🔍 Running prediction...")
# #         label, score = predict_hybrid(vec)

# #         print("🎯 Prediction:", label, score)

# #         os.remove(path)
# #         print("🧹 Temp file removed")

# #         return jsonify(
# #             success=True,
# #             identity=label,
# #             message=f"Welcome {label}",
# #             score=float(score)
# #         )

# #     except Exception as e:
# #         print("🔥 ERROR OCCURRED IN LOGIN")
# #         print("❌ Error:", e)
# #         print("📌 Full traceback:")
# #         traceback.print_exc()

# #         return jsonify(success=False, message=str(e)), 500


# # @app.route("/register", methods=["POST"])
# # def register():
# #     person_id = request.form.get("person_id", "").strip()

# #     if not person_id:
# #         return jsonify(success=False, message="Person ID is required."), 400

# #     files = request.files.getlist("images")

# #     if len(files) < 2:
# #         return jsonify(success=False, message="Upload at least 2 images."), 400

# #     embeddings = []
# #     saved_paths = []

# #     try:
# #         for f in files:
# #             if not allowed(f.filename):
# #                 continue

# #             path = save_upload(f, app.config["UPLOAD_FOLDER"])
# #             saved_paths.append(path)

# #             emb = embed_image(path)
# #             embeddings.append(emb)

# #         if len(embeddings) < 2:
# #             return jsonify(success=False, message="Need at least 2 valid iris images."), 400

# #         emb_matrix = np.array(embeddings)

# #         if person_id in gallery:
# #             gallery[person_id] = np.vstack([gallery[person_id], emb_matrix])
# #         else:
# #             gallery[person_id] = emb_matrix

# #         mean_vec = gallery[person_id].mean(axis=0)
# #         dists = np.linalg.norm(gallery[person_id] - mean_vec, axis=1)

# #         tail_size = max(3, int(0.07 * len(dists)))
# #         tail = np.sort(dists)[-tail_size:]

# #         from scipy.stats import weibull_min
# #         shape, loc, scale = weibull_min.fit(tail, floc=0)

# #         weibull_models[person_id] = (shape, loc, scale)

# #         gallery_data["gallery"] = gallery
# #         gallery_data["weibull_models"] = weibull_models

# #         save_gallery(gallery_data)

# #         return jsonify(
# #             success=True,
# #             message=f"'{person_id}' registered with {len(embeddings)} images.",
# #             person_id=person_id,
# #             total_registered=len(gallery)
# #         )

# #     except Exception as e:
# #         return jsonify(success=False, message=str(e)), 500

# #     finally:
# #         for p in saved_paths:
# #             if os.path.exists(p):
# #                 os.remove(p)

# @app.route("/register", methods=["POST"])
# def register():
#     print("\n================ REGISTER API CALLED ================")

#     person_id = request.form.get("person_id", "").strip()
#     print("🟢 Person ID received:", person_id)

#     if not person_id:
#         print("🔴 ERROR: No person_id provided")
#         return jsonify(success=False, message="Person ID is required."), 400

#     files = request.files.getlist("images")
#     print(f"🟢 Total files received: {len(files)}")

#     if len(files) < 2:
#         print("🔴 ERROR: Less than 2 files")
#         return jsonify(success=False, message="Upload at least 2 images."), 400

#     embeddings = []
#     saved_paths = []

#     try:
#         print("📂 Current gallery size BEFORE:", len(gallery))
#         print("📂 Existing IDs:", list(gallery.keys())[:10])

#         # ================= PROCESS IMAGES =================
#         for i, f in enumerate(files):
#             print(f"\n📸 Processing image {i}: {f.filename}")

#             if not allowed(f.filename):
#                 print(f"⚠️ Skipped (invalid type): {f.filename}")
#                 continue

#             # path = save_upload(f, app.config["UPLOAD_FOLDER"])
#             path = save_upload(f)
#             print(f"💾 Saved to: {path}")

#             saved_paths.append(path)

#             try:
#                 emb = embed_image(path)
#                 print(f"🧠 Embedding shape: {emb.shape}")
#                 embeddings.append(emb)
#             except Exception as e:
#                 print(f"🔴 Embedding FAILED for {path}: {e}")

#         print(f"\n🧠 Total embeddings extracted: {len(embeddings)}")

#         if len(embeddings) < 2:
#             print("🔴 ERROR: Not enough valid embeddings")
#             return jsonify(success=False, message="Need at least 2 valid iris images."), 400

#         emb_matrix = np.array(embeddings)
#         print("🧠 Embedding matrix shape:", emb_matrix.shape)

#         # ================= UPDATE GALLERY =================
#         if person_id in gallery:
#             print(f"🟡 Existing user found: {person_id} → appending data")
#             old_shape = gallery[person_id].shape
#             gallery[person_id] = np.vstack([gallery[person_id], emb_matrix])
#             print(f"🟢 Updated shape: {old_shape} → {gallery[person_id].shape}")
#         else:
#             print(f"🆕 New user: {person_id}")
#             gallery[person_id] = emb_matrix
#             print(f"🟢 Stored embeddings shape: {emb_matrix.shape}")

#         print("📂 Gallery size AFTER update:", len(gallery))

#         # ================= WEIBULL FIT =================
#         mean_vec = gallery[person_id].mean(axis=0)
#         dists = np.linalg.norm(gallery[person_id] - mean_vec, axis=1)

#         print("📊 Distance stats:")
#         print("   Min:", np.min(dists))
#         print("   Max:", np.max(dists))
#         print("   Count:", len(dists))

#         tail_size = max(3, int(0.07 * len(dists)))
#         tail = np.sort(dists)[-tail_size:]

#         print("📊 Tail size:", tail_size)
#         print("📊 Tail values:", tail)

#         from scipy.stats import weibull_min
#         shape, loc, scale = weibull_min.fit(tail, floc=0)

#         print("📈 Weibull params:")
#         print("   shape:", shape)
#         print("   loc:", loc)
#         print("   scale:", scale)

#         weibull_models[person_id] = (shape, loc, scale)

#         # ================= SAVE =================
#         print("💾 Saving gallery to file...")

#         gallery_data["gallery"] = gallery
#         gallery_data["weibull_models"] = weibull_models

#         save_gallery(gallery_data)

#         print("✅ Save completed")

#         # 🔥 VERIFY SAVE
#         print("🔍 Reloading gallery to verify...")
#         reloaded = load_gallery()
#         print("📂 Reloaded gallery size:", len(reloaded["gallery"]))
#         print("📂 Does user exist after reload?:", person_id in reloaded["gallery"])

#         print("================ REGISTER SUCCESS ================\n")

#         return jsonify(
#             success=True,
#             message=f"'{person_id}' registered with {len(embeddings)} images.",
#             person_id=person_id,
#             total_registered=len(gallery)
#         )

#     except Exception as e:
#         print("\n🔥🔥🔥 REGISTER FAILED 🔥🔥🔥")
#         print("❌ Error:", e)

#         import traceback
#         traceback.print_exc()

#         return jsonify(success=False, message=str(e)), 500

#     finally:
#         print("🧹 Cleaning up temp files...")
#         for p in saved_paths:
#             if os.path.exists(p):
#                 os.remove(p)
#                 print(f"🗑️ Deleted: {p}")

#         print("================ END REGISTER CALL ================\n")


# @app.route("/gallery_info")
# def gallery_info():
#     return jsonify(
#         total_persons=len(gallery),
#         persons=list(gallery.keys())[:20]
#     )

# # @app.route("/register", methods=["POST"])
# # def register():
# #     person_id = request.form.get("person_id", "").strip()
# #     if not person_id:
# #         return jsonify(success=False, message="Person ID is required."), 400

# #     files = request.files.getlist("images")
# #     if len(files) < 2:
# #         return jsonify(success=False, message="Upload at least 2 images."), 400

# #     embeddings = []
# #     saved_paths = []
# #     try:
# #         for f in files:
# #             if not allowed(f.filename):
# #                 continue
# #             path = save_upload(f)
# #             saved_paths.append(path)
# #             emb  = embed_image(path)
# #             embeddings.append(emb)

# #         if len(embeddings) < 2:
# #             return jsonify(success=False, message="Need at least 2 valid iris images."), 400

# #         emb_matrix = np.array(embeddings)
# #         # Update gallery
# #         if person_id in gallery:
# #             gallery[person_id] = np.vstack([gallery[person_id], emb_matrix])
# #         else:
# #             gallery[person_id] = emb_matrix

# #         # Refit Weibull for this person
# #         mean_vec  = gallery[person_id].mean(axis=0)
# #         dists     = np.linalg.norm(gallery[person_id] - mean_vec, axis=1)
# #         tail_size = max(3, int(0.07 * len(dists)))
# #         tail      = np.sort(dists)[-tail_size:]
# #         shape, loc, scale = weibull_min.fit(tail, floc=0)
# #         weibull_models[person_id] = (shape, loc, scale)

# #         # Persist
# #         gallery_data["gallery"]        = gallery
# #         gallery_data["weibull_models"] = weibull_models
# #         save_gallery(gallery_data)

# #         return jsonify(success=True,
# #                        message=f"'{person_id}' registered with {len(embeddings)} images.",
# #                        person_id=person_id,
# #                        total_registered=len(gallery))
# #     except Exception as e:
# #         return jsonify(success=False, message=str(e)), 500
# #     finally:
# #         for p in saved_paths:
# #             if os.path.exists(p):
# #                 os.remove(p)

# # @app.route("/gallery_info")
# # def gallery_info():
# #     return jsonify(total_persons=len(gallery),
# #                    persons=list(gallery.keys())[:20])  # first 20 only
# # def login():
# #     if "image" not in request.files:
# #         return jsonify(success=False, message="No image provided."),400
# #     f = request.files["image"]
# #     if not allowed(f.filename):
# #         return jsonify(success=False,message="Unsupported file type."),400
# #     path = save_upload(f)
# #     vec = embed_image(path)
# #     label, score = predict_hybrid(vec)
# #     pad_res = pad_predict_and_explain(path)
# #     os.remove(path)
# #     return jsonify(
# #         success = label != "unknown",
# #         identity = None if label=="unknown" else label,
# #         iris_score = round(float(score),4),
# #         pad_prediction = pad_res["prediction"],
# #         pad_confidence = pad_res["confidence"],
# #         heatmap_base64 = to_base64(pad_res["heatmap_image"])
# #     )



# # @app.route("/phase2", methods=["POST"])
# # def phase2():
# #     """Phase 2: Detect if iris is real or fake (PAD) - Flutter API"""

# #     if "image" not in request.files:
# #         return jsonify({
# #             "success": False,
# #             "message": "No image provided"
# #         }), 400

# #     file = request.files["image"]

# #     if file.filename == "":
# #         return jsonify({
# #             "success": False,
# #             "message": "Empty filename"
# #         }), 400

# #     # Save file
# #     filepath = save_uploaded_file(file)
# #     if not filepath:
# #         return jsonify({
# #             "success": False,
# #             "message": "Invalid file type"
# #         }), 400

# #     try:
# #         # Process image
# #         # image = Image.open(filepath).convert("RGB")
# #         with Image.open(filepath) as img:
# #           image = img.convert("RGB")
# #         input_tensor = phase2_transform(image).unsqueeze(0).to(device)

# #         # Inference
# #         with torch.no_grad():
# #             outputs = phase2_model(input_tensor)
# #             probabilities = torch.softmax(outputs, dim=1)
# #             confidence, predicted = torch.max(probabilities, 1)

# #         confidence_score = float(confidence.item()) * 100

# #         is_real = predicted.item() == 0

# #         response = {
# #             "success": True,
# #             "is_real": is_real,
# #             "label": "GENUINE" if is_real else "FAKE",
# #             "confidence": round(confidence_score, 2),
# #             "message": "Authentication successful" if is_real 
# #                        else "Presentation attack detected"
# #         }

# #         # OPTIONAL: send image back
# #         # response["image_base64"] = to_base64(Image.open(filepath))
# #         with Image.open(filepath) as img:
# #          response["image_base64"] = to_base64(img.convert("RGB"))
# #         # cleanup
# #         if os.path.exists(filepath):
# #             os.remove(filepath)

# #         return jsonify(response)

# #     except Exception as e:
# #         if os.path.exists(filepath):
# #             os.remove(filepath)

# #         return jsonify({
# #             "success": False,
# #             "message": str(e)
# #         }), 500

# # @app.route("/phase2", methods=["POST"])
# # def phase2():
# #     """Phase 2: Detect if iris is real or fake (PAD + Explainable AI)"""

# #     if "image" not in request.files:
# #         return jsonify({
# #             "success": False,
# #             "message": "No image provided"
# #         }), 400

# #     file = request.files["image"]

# #     if file.filename == "":
# #         return jsonify({
# #             "success": False,
# #             "message": "Empty filename"
# #         }), 400

# #     # Save file
# #     filepath = save_uploaded_file(file)
# #     if not filepath:
# #         return jsonify({
# #             "success": False,
# #             "message": "Invalid file type"
# #         }), 400

# #     try:
# #         # =========================
# #         # 🔥 EXPLAINABLE AI (Grad-CAM)
# #         # =========================
# #         explain = pad_explainable(filepath, phase2_model)

# #         pred_label = explain["prediction"]          # REAL / FAKE
# #         confidence_score = explain["confidence"] * 100
# #         heatmap_img = explain["heatmap_image"]

# #         is_real = (pred_label == "REAL")

# #         # =========================
# #         # RESPONSE
# #         # =========================
# #         response = {
# #             "success": True,
# #             "is_real": is_real,
# #             "label": pred_label,
# #             "confidence": round(confidence_score, 2),
# #             "message": (
# #                 "Authentication successful"
# #                 if is_real
# #                 else "Presentation attack detected"
# #             ),
# #             "heatmap_base64": to_base64(Image.fromarray(heatmap_img))
# #         }

# #         # =========================
# #         # CLEANUP
# #         # =========================
# #         if os.path.exists(filepath):
# #             os.remove(filepath)

# #         return jsonify(response)

# #     except Exception as e:
# #         if os.path.exists(filepath):
# #             os.remove(filepath)

# #         return jsonify({
# #             "success": False,
# #             "message": str(e)
# #         }), 500


# # @app.route("/phase2", methods=["POST"])
# # def phase2():
# #     """Phase 2: PAD + Explainable AI"""

# #     if "image" not in request.files:
# #         return jsonify({
# #             "success": False,
# #             "message": "No image provided"
# #         }), 400

# #     file = request.files["image"]

# #     if file.filename == "":
# #         return jsonify({
# #             "success": False,
# #             "message": "Empty filename"
# #         }), 400

# #     filepath = save_uploaded_file(file)

# #     if not filepath:
# #         return jsonify({
# #             "success": False,
# #             "message": "Invalid file type"
# #         }), 400

# #     try:
# #         # 🔥 ALL LOGIC IS INSIDE models.py
# #         result = pad_explainable(filepath, phase2_model)

# #         pred_label = result["prediction"]
# #         confidence = result["confidence"] * 100
# #         heatmap_img = result["heatmap_image"]

# #         is_real = (pred_label == "REAL")

# #         response = {
# #             "success": True,
# #             "is_real": is_real,
# #             "label": pred_label,
# #             "confidence": round(confidence, 2),
# #             "message": "Authentication successful" if is_real else "Presentation attack detected",

# #             # convert numpy → base64 image
# #             "heatmap_base64": to_base64(Image.fromarray(heatmap_img))
# #         }

# #         if os.path.exists(filepath):
# #             os.remove(filepath)

# #         return jsonify(response)

# #     except Exception as e:
# #         if os.path.exists(filepath):
# #             os.remove(filepath)

# #         return jsonify({
# #             "success": False,
# #             "message": str(e)
# #         }), 500
    
# @app.route("/phase2", methods=["POST"])
# def phase2():
#     """Phase 2: PAD + Explainable AI"""

#     if "image" not in request.files:
#         return jsonify({
#             "success": False,
#             "message": "No image provided"
#         }), 400

#     file = request.files["image"]

#     if file.filename == "":
#         return jsonify({
#             "success": False,
#             "message": "Empty filename"
#         }), 400

#     filepath = save_uploaded_file(file)

#     if not filepath:
#         return jsonify({
#             "success": False,
#             "message": "Invalid file type"
#         }), 400

#     try:
#         # 🔥 RUN MODEL + EXPLANATION
#         result = pad_explainable(filepath, phase2_model)

#         # Core outputs
#         pred_label = result["prediction"]
#         confidence = result["confidence"] * 100
#         heatmap_img = result["heatmap_image"]

#         # 🔥 NEW EXPLANATIONS
#         human_explanation = result.get("human_explanation", "")
#         region_explanation = result.get("region_explanation", "")

#         # Decision
#         is_real = (pred_label == "REAL")

#         response = {
#             "success": True,
#             "is_real": is_real,
#             "label": pred_label,
#             "confidence": round(confidence, 2),
#             "message": "Authentication successful" if is_real else "Presentation attack detected",

#             # 🔥 NEW FIELDS ADDED
#             "human_explanation": human_explanation,
#             "region_explanation": region_explanation,

#             # image output
#             "heatmap_base64": to_base64(Image.fromarray(heatmap_img))
#         }

#         # cleanup
#         if os.path.exists(filepath):
#             os.remove(filepath)

#         return jsonify(response)

#     except Exception as e:
#         if os.path.exists(filepath):
#             os.remove(filepath)

#         return jsonify({
#             "success": False,
#             "message": str(e)
#         }), 500

# @app.route("/phase1", methods=["POST"])
# def phase1():
#     """Phase 1: Detect if image contains an iris (Flutter API)"""

#     if "image" not in request.files:
#         return jsonify({
#             "success": False,
#             "message": "No image provided"
#         }), 400

#     file = request.files["image"]

#     if file.filename == "":
#         return jsonify({
#             "success": False,
#             "message": "Empty filename"
#         }), 400

#     # Save uploaded file
#     filepath = save_uploaded_file(file)
#     if not filepath:
#         return jsonify({
#             "success": False,
#             "message": "Invalid file type"
#         }), 400

#     try:
#         # Process image
#         image = Image.open(filepath).convert("RGB")
#         input_tensor = phase1_transform(image).unsqueeze(0).to(device)

#         # Inference
#         with torch.no_grad():
#             outputs = phase1_model(input_tensor)
#             probabilities = torch.softmax(outputs, dim=1)
#             confidence, predicted = torch.max(probabilities, 1)

#         confidence_score = float(confidence.item()) * 100

#         # Class 0: Iris, Class 1: Non-Iris
#         is_iris = predicted.item() == 0

#         response = {
#             "success": True,
#             "is_iris": is_iris,
#             "label": "IRIS" if is_iris else "NON_IRIS",
#             "confidence": round(confidence_score, 2),
#             "allow_phase2": is_iris
#         }

#         # OPTIONAL: send image back as base64 (Flutter-friendly)
#         # response["image_base64"] = to_base64(Image.open(filepath))
#         with Image.open(filepath) as img:
#          response["image_base64"] = to_base64(img)

#         # Clean up file
#         if os.path.exists(filepath):
#             os.remove(filepath)

#         return jsonify(response)

#     except Exception as e:
#         if os.path.exists(filepath):
#             os.remove(filepath)

#         return jsonify({
#             "success": False,
#             "message": str(e)
#         }), 500


# @app.route("/generate", methods=["POST"])
# def generate():
#     """Generate synthetic iris images using GAN (Flutter API)"""

#     if gan_model is None:
#         return jsonify({
#             "success": False,
#             "message": "GAN model not available"
#         }), 500

#     # Get number of images from request (default = 1)
#     try:
#         num_images = int(request.form.get("num_images", 1))
#         if num_images < 1 or num_images > 10:
#             num_images = 1
#     except:
#         num_images = 1

#     generated_images = []

#     try:
#         for i in range(num_images):
#             # Generate noise
#             noise = torch.randn(1, Config.Z_DIM, 1, 1).to(device)

#             with torch.no_grad():
#                 fake_img = gan_model(noise)

#             # Convert [-1,1] → [0,1]
#             img = (fake_img[0] + 1) / 2

#             # Save image
#             timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
#             filename = f"gan_{timestamp}_{i}.png"
#             save_path = os.path.join(Config.GENERATED_FOLDER, filename)

#             vutils.save_image(img.cpu(), save_path)

#             # Store URL (Flutter can load this)
#             generated_images.append(f"/static/generated/{filename}")

#         return jsonify({
#             "success": True,
#             "num_images": num_images,
#             "images": generated_images
#         })

#     except Exception as e:
#         return jsonify({
#             "success": False,
#             "message": str(e)
#         }), 500


# # if __name__=="__main__":
# #     app.run(debug=True,host="0.0.0.0",port=5000)



"""
IrisAuth Flask Backend
======================
All models are downloaded automatically from HuggingFace on first startup.
Set the HF_TOKEN environment variable if your repo is private.
"""

import os
import traceback
from datetime import datetime

import numpy as np
import torch
import torchvision.utils as vutils
from PIL import Image
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from scipy.stats import weibull_min

from config import Config
from gallery import save_gallery, load_gallery
from iris_recognition import embed_image, predict_hybrid, gallery, gallery_data, weibull_models
from models import (
    load_phase1_model, load_phase2_model, load_gan_model,
    phase1_transform, pad_explainable,
    device, Generator,
)
from utils import allowed, save_upload, to_base64, save_uploaded_file, allowed_file

# ─────────────────────────────────────────
# App init
# ─────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────
# Load models from HuggingFace
# ─────────────────────────────────────────
print("🚀 Loading models from HuggingFace…")

phase1_model = load_phase1_model()
print("✅ Phase 1 model ready")

phase2_model = load_phase2_model()
print("✅ Phase 2 model ready")

try:
    gan_model = load_gan_model(z_dim=Config.Z_DIM)
    print("✅ GAN model ready")
except Exception as e:
    print(f"⚠️  GAN model not loaded: {e}")
    gan_model = None

print(f"💻 Device: {device}")


# ─────────────────────────────────────────
# Routes
# ─────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/login", methods=["POST"])
def login():
    """Phase 3 — Iris recognition (identity verification)."""
    if "image" not in request.files:
        return jsonify(success=False, message="No image provided."), 400

    f = request.files["image"]
    if not allowed(f.filename):
        return jsonify(success=False, message="Unsupported file type."), 400

    try:
        path         = save_upload(f)
        vec          = embed_image(path)
        label, score = predict_hybrid(vec)
        os.remove(path)

        if label == "unknown":
            return jsonify(
                success=False,
                identity=None,
                message="Identity not recognized.",
                score=round(float(score), 4),
            )

        return jsonify(
            success=True,
            identity=label,
            message=f"Welcome, {label}!",
            score=round(float(score), 4),
        )

    except Exception as e:
        traceback.print_exc()
        return jsonify(success=False, message=str(e)), 500


@app.route("/register", methods=["POST"])
def register():
    """Register a new iris identity into the gallery."""
    person_id = request.form.get("person_id", "").strip()
    if not person_id:
        return jsonify(success=False, message="Person ID is required."), 400

    files = request.files.getlist("images")
    if len(files) < 2:
        return jsonify(success=False, message="Upload at least 2 images."), 400

    embeddings   = []
    saved_paths  = []

    try:
        for f in files:
            if not allowed(f.filename):
                continue
            path = save_upload(f)
            saved_paths.append(path)
            try:
                emb = embed_image(path)
                embeddings.append(emb)
            except Exception as emb_err:
                print(f"⚠️  Embedding failed for {path}: {emb_err}")

        if len(embeddings) < 2:
            return jsonify(success=False, message="Need at least 2 valid iris images."), 400

        emb_matrix = np.array(embeddings)

        # Update in-memory gallery
        if person_id in gallery:
            gallery[person_id] = np.vstack([gallery[person_id], emb_matrix])
        else:
            gallery[person_id] = emb_matrix

        # Refit Weibull for this person
        mean_vec  = gallery[person_id].mean(axis=0)
        dists     = np.linalg.norm(gallery[person_id] - mean_vec, axis=1)
        tail_size = max(3, int(0.07 * len(dists)))
        tail      = np.sort(dists)[-tail_size:]
        shape, loc, scale = weibull_min.fit(tail, floc=0)
        weibull_models[person_id] = (shape, loc, scale)

        # Persist to disk
        gallery_data["gallery"]        = gallery
        gallery_data["weibull_models"] = weibull_models
        save_gallery(gallery_data)

        return jsonify(
            success=True,
            message=f"'{person_id}' registered with {len(embeddings)} images.",
            person_id=person_id,
            total_registered=len(gallery),
        )

    except Exception as e:
        traceback.print_exc()
        return jsonify(success=False, message=str(e)), 500

    finally:
        for p in saved_paths:
            if os.path.exists(p):
                os.remove(p)


@app.route("/gallery_info")
def gallery_info():
    return jsonify(
        total_persons=len(gallery),
        persons=list(gallery.keys())[:20],
    )


@app.route("/phase1", methods=["POST"])
def phase1():
    """Phase 1 — Detect whether the image contains an iris."""
    if "image" not in request.files:
        return jsonify(success=False, message="No image provided"), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify(success=False, message="Empty filename"), 400

    filepath = save_uploaded_file(file)
    if not filepath:
        return jsonify(success=False, message="Invalid file type"), 400

    try:
        image        = Image.open(filepath).convert("RGB")
        input_tensor = phase1_transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs       = phase1_model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        is_iris          = predicted.item() == 0
        confidence_score = float(confidence.item()) * 100

        response = {
            "success":     True,
            "is_iris":     is_iris,
            "label":       "IRIS" if is_iris else "NON_IRIS",
            "confidence":  round(confidence_score, 2),
            "allow_phase2": is_iris,
        }

        with Image.open(filepath) as img:
            response["image_base64"] = to_base64(img.convert("RGB"))

        return jsonify(response)

    except Exception as e:
        traceback.print_exc()
        return jsonify(success=False, message=str(e)), 500

    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


@app.route("/phase2", methods=["POST"])
def phase2():
    """Phase 2 — Presentation Attack Detection + Grad-CAM explanation."""
    if "image" not in request.files:
        return jsonify(success=False, message="No image provided"), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify(success=False, message="Empty filename"), 400

    filepath = save_uploaded_file(file)
    if not filepath:
        return jsonify(success=False, message="Invalid file type"), 400

    try:
        result = pad_explainable(filepath, phase2_model)

        pred_label  = result["prediction"]
        confidence  = result["confidence"] * 100
        heatmap_img = result["heatmap_image"]
        is_real     = (pred_label == "REAL")

        return jsonify({
            "success":            True,
            "is_real":            is_real,
            "label":              pred_label,
            "confidence":         round(confidence, 2),
            "message":            "Authentication successful" if is_real else "Presentation attack detected",
            "human_explanation":  result.get("human_explanation", ""),
            "region_explanation": result.get("region_explanation", ""),
            "heatmap_base64":     to_base64(Image.fromarray(heatmap_img)),
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify(success=False, message=str(e)), 500

    finally:
        if os.path.exists(filepath):
            os.remove(filepath)


@app.route("/generate", methods=["POST"])
def generate():
    """Generate synthetic iris images using the GAN."""
    if gan_model is None:
        return jsonify(success=False, message="GAN model not available"), 500

    try:
        num_images = int(request.form.get("num_images", 1))
        num_images = max(1, min(num_images, 10))
    except (ValueError, TypeError):
        num_images = 1

    generated_images = []

    try:
        for i in range(num_images):
            noise = torch.randn(1, Config.Z_DIM, 1, 1).to(device)
            with torch.no_grad():
                fake_img = gan_model(noise)

            img       = (fake_img[0] + 1) / 2
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename  = f"gan_{timestamp}_{i}.png"
            save_path = os.path.join(Config.GENERATED_FOLDER, filename)
            vutils.save_image(img.cpu(), save_path)
            generated_images.append(f"/static/generated/{filename}")

        return jsonify(success=True, num_images=num_images, images=generated_images)

    except Exception as e:
        traceback.print_exc()
        return jsonify(success=False, message=str(e)), 500
# if __name__=="__main__":
#     app.run(debug=True,host="0.0.0.0",port=5000)
