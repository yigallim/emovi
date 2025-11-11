import os
IMG_SIZE = 112
EMOTION_TO_IDX = {
    "happy": 0, "surprise": 1, "sad": 2, "anger": 3,
    "disgust": 4, "fear": 5, "neutral": 6
}
IDX_TO_EMOTION = {
    0: "happy",
    1: "surprise",
    2: "sad",
    3: "anger",
    4: "disgust",
    5: "fear",
    6: "neutral"
}
VALID_CLASS_NAMES = set({"happy", "surprise", "sad", "anger", "disgust", "fear", "neutral"})
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")
BASE_DIR = os.path.join(os.getcwd(), "datasets")
SAVED_MODELS_PATH = os.path.join(os.getcwd(), "saved_models")
AFFECTNET_ROOT = os.path.join(BASE_DIR, "affectnet")
FERPLUS_ROOT   = os.path.join(BASE_DIR, "ferplus")
RAFDB_ROOT     = os.path.join(BASE_DIR, "raf-db")
ELDER_REACT_ROOT = os.path.join(BASE_DIR, "elder-react")
MODEL_NAMES_MAP = {
"resnet": "ResNet",
"tf_efficientnet_b1": "EfficientNet-B1",
"deit_small_distilled_patch16_224": "DeiT-Small",
"convnextv2_tiny": "ConvNeXtV2-Tiny"
}