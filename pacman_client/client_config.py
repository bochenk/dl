# ==========================================================
#  參賽設定：只需要改這個檔案
# ==========================================================

# 排行榜伺服器
SERVER_URL = "https://pacman.e806.tw"

# 學號
STUDENT_ID = "413770859"

# 暱稱：排行榜上顯示的名字，1~24 個字。之後想改名，改這裡再上傳一局就會更新
PLAYER_NAME = "67"

# 頭像：圖片路徑（png / jpg / webp / gif），例如 "avatar.png"
# 設成 None 就用預設的小鬼頭像。圖片會自動裁成正方形、縮成 128x128 再隨成績一起上傳
AVATAR_PATH = None

# 要拿來玩的模型（train() 預設存在這裡）
MODEL_PATH = "models/MsPacman-v5.zip"

# 這個模型訓練時有沒有開 use_custom_obs（自訂觀察處理）？要跟訓練時一樣，模型才看得懂畫面
USE_CUSTOM_OBS = False


# ----------------------------------------------------------
import re as _re


def check():
    """開始玩之前先檢查設定，避免玩完一局才發現上傳不了。"""
    problems = []
    if not _re.fullmatch(r"[A-Za-z0-9]{4,20}", str(STUDENT_ID).strip()):
        problems.append("STUDENT_ID 請填你的學號（4~20 個英文或數字）")
    if not 1 <= len(str(PLAYER_NAME).strip()) <= 24:
        problems.append("PLAYER_NAME 請填 1~24 個字的暱稱")
    if AVATAR_PATH is not None:
        import os
        if not os.path.isfile(AVATAR_PATH):
            problems.append(f"找不到頭像圖片 {AVATAR_PATH}（不想設頭像請改成 None）")
    if problems:
        raise SystemExit("請先修改 client_config.py：\n  - " + "\n  - ".join(problems))
