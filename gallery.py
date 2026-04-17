# # import pickle
# # # from config import GALLERY_PATH
# # from config import Config

# # def load_gallery():
# #     with open(Config.GALLERY_PATH, "rb") as f:
# #         return pickle.load(f)

# # def save_gallery(data):
# #     with open(Config.GALLERY_PATH, "wb") as f:
# #         pickle.dump(data, f)



# import os
# import pickle

# # from config import GALLERY_PATH
# from config import Config


# def load_gallery():
#     if not os.path.exists(Config.GALLERY_PATH):
#         raise FileNotFoundError(f"Gallery not found: {Config.GALLERY_PATH}")
#     with open(Config.GALLERY_PATH, "rb") as f:
#         data = pickle.load(f)
#     return data

# def save_gallery(data):
#     with open(Config.GALLERY_PATH, "wb") as f:
#         pickle.dump(data, f)




import os
import pickle

# from config import GALLERY_PATH
from config import Config


def load_gallery():
    if not os.path.exists(Config.GALLERY_PATH):
        raise FileNotFoundError(f"Gallery not found: {Config.GALLERY_PATH}")
    with open(Config.GALLERY_PATH, "rb") as f:
        data = pickle.load(f)
    return data

def save_gallery(data):
    with open(Config.GALLERY_PATH, "wb") as f:
        pickle.dump(data, f)


