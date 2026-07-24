"""
Assignment #5.2 - Selective Color + Hue Modulo
310-3311 Image Processing

โจทย์ (สไลด์ Lecture 5 หน้า 64)
    1) อ่านรูปภาพสี (RGB)
    2) ทำให้ภาพเหลือเฉพาะโทนสีที่กำหนดเพียงสีเดียว (เช่น โทนสีเขียว)
       โดยที่ยังคงมีองค์ประกอบของวัตถุต่าง ๆ คงเดิม แต่เป็นสี Grayscale
    3) เขียนโปรแกรมเปลี่ยนสีของภาพ โดยใช้วิธีการ Modulo ค่าสีในโดเมน Hue (0 - 360 องศา)

Input   : โฟลเดอร์ input/  (A.jpg ... E.jpg)
Process : แปลง BGR -> HSV แล้วทำงานกับช่อง Hue
Output  : โฟลเดอร์ output/5_2/<ชื่อภาพ>/  เช่น output/5_2/A/
"""

import os
import numpy as np
import cv2 as cv

# ---------------- Settings ----------------
INPUT_DIR  = "input"                         # โฟลเดอร์ที่เก็บภาพต้นฉบับ
OUT_ROOT   = os.path.join("output", "5_2")   # โฟลเดอร์ที่เก็บผลลัพธ์
WORK_WIDTH = 512

SAT_MIN = 60    # ความอิ่มตัวขั้นต่ำ กันไม่ให้สีเทา/ขาว/ดำ ถูกนับเป็นสี
VAL_MIN = 40    # ความสว่างขั้นต่ำ กันไม่ให้พื้นที่มืดสนิทถูกนับเป็นสี

SHOW = True     # True = เปิดหน้าต่างแสดงภาพบนจอ (แบบเดโมของอาจารย์) / False = เซฟไฟล์อย่างเดียว

SHIFT_LIST = [60, 120, 180, 240, 300]   # มุมที่จะใช้หมุนสีในข้อ 3 (ใช้เลขคู่ ดูหมายเหตุท้ายไฟล์)

# โทนสีเป้าหมายของแต่ละภาพ ตั้งแยกกันเพราะแต่ละภาพมีสีเด่นคนละสี
# ถ้าใช้ค่าเดียวกันหมด ภาพที่ไม่มีสีนั้นจะกลายเป็นขาวดำล้วนทั้งภาพ
IMAGE_CONFIG = {
    "A": {"hue":  15, "tol": 30, "desc": "โทนแดง-ส้ม (ชุดและดอกไม้ของตัวละคร)"},
    "B": {"hue":  75, "tol": 30, "desc": "โทนเขียว (ทุ่งนา) - ตรงกับตัวอย่างในสไลด์"},
    "C": {"hue":  15, "tol": 30, "desc": "โทนส้ม (ใบไม้ฤดูใบไม้ร่วง)"},
    "D": {"hue": 195, "tol": 30, "desc": "โทนฟ้า (ทะเลและท้องฟ้า)"},
    "E": {"hue": 195, "tol": 30, "desc": "โทนฟ้า (ทะเลสาบ)"},
}


def get_hue_degree(hsv):
    """
    ดึงช่อง Hue ออกมาเป็นหน่วย "องศา" (0 - 358)

    หมายเหตุ: OpenCV เก็บ Hue ของภาพ 8-bit ไว้ในช่วง 0 - 179 (ไม่ใช่ 0 - 360)
             เพราะ 1 ไบต์เก็บได้แค่ 0 - 255 จึงหารครึ่งไว้
             ดังนั้นเวลาจะคิดในโดเมน 0 - 360 องศาตามโจทย์ ต้องคูณ 2 กลับเสมอ
             (ต้อง astype(int32) ก่อน ไม่งั้น uint8 จะล้น)
    """
    return hsv[:, :, 0].astype(np.int32) * 2


def make_hue_mask(hsv, center_deg, tol_deg, sat_min, val_min):
    """
    สร้าง mask ของพิกเซลที่มี Hue อยู่ในช่วง center_deg +/- tol_deg

    Hue เป็นค่าเชิงมุมที่วนรอบ (0 องศา กับ 360 องศา คือสีเดียวกัน)
    จึงต้องหาระยะเชิงมุมที่สั้นที่สุด ไม่ใช่ผลต่างตรง ๆ
    ไม่อย่างนั้นโทนสีแดงที่คร่อม 0 องศาจะถูกตัดออกไปครึ่งหนึ่ง
    """
    hue_deg = get_hue_degree(hsv)
    diff = np.abs(hue_deg - center_deg)
    diff = np.minimum(diff, 360 - diff)          # ระยะเชิงมุมที่สั้นที่สุดบนวงกลมสี

    mask = (diff <= tol_deg) & (hsv[:, :, 1] >= sat_min) & (hsv[:, :, 2] >= val_min)
    return (mask.astype(np.uint8)) * 255


def keep_only_one_tone(bgr, mask):
    """
    ข้อ 2) เก็บสีจริงไว้เฉพาะพิกเซลใน mask ส่วนที่เหลือเปลี่ยนเป็น Grayscale
    องค์ประกอบของวัตถุยังอยู่ครบ เพราะ Grayscale ยังเก็บความสว่างเดิมไว้
    """
    gray     = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY)
    gray_bgr = cv.cvtColor(gray, cv.COLOR_GRAY2BGR)   # แปลงกลับเป็น 3 ช่อง เพื่อให้ซ้อนกับภาพสีได้

    out = gray_bgr.copy()
    out[mask == 255] = bgr[mask == 255]
    return out


def rotate_hue_modulo(bgr, shift_deg, mask=None):
    """
    ข้อ 3) เปลี่ยนสีด้วยวิธี Modulo ในโดเมน Hue 0 - 360 องศา

        Hue_ใหม่ = (Hue_เดิม + shift) mod 360

    ที่ต้องใช้ mod เพราะ Hue เป็นวงกลม เมื่อบวกแล้วเกิน 360 ต้องวนกลับมาเริ่มที่ 0
    ส่วน Saturation กับ Value ไม่แตะเลย ภาพจึงเปลี่ยนแค่ "เนื้อสี"
    แต่ความสว่างและความอิ่มตัวยังเท่าเดิม
    """
    hsv     = cv.cvtColor(bgr, cv.COLOR_BGR2HSV)
    hue_deg = get_hue_degree(hsv)

    new_hue_deg = (hue_deg + shift_deg) % 360          # <-- Modulo ในโดเมน 0-360 ตามโจทย์
    new_hue_cv  = (new_hue_deg // 2).astype(np.uint8)  # แปลงกลับเป็นสเกล 0-179 ของ OpenCV

    hsv_new = hsv.copy()
    if mask is None:
        hsv_new[:, :, 0] = new_hue_cv
    else:
        hsv_new[:, :, 0] = np.where(mask == 255, new_hue_cv, hsv[:, :, 0])

    return cv.cvtColor(hsv_new, cv.COLOR_HSV2BGR)


def show_images(title_prefix, pictures):
    """
    แสดงภาพบนหน้าจอแบบเดียวกับไฟล์เดโมของอาจารย์
    pictures = รายการ (ชื่อหน้าต่าง, ภาพ)
    กดปุ่มอะไรก็ได้เพื่อปิดหน้าต่างทั้งหมดแล้วไปต่อ
    """
    for name, pic in pictures:
        win = f"{title_prefix} - {name}"
        cv.namedWindow(win, cv.WINDOW_NORMAL)
        cv.imshow(win, pic)

    print("     >> กำลังแสดงภาพบนหน้าจอ กดปุ่มใดก็ได้ที่หน้าต่างภาพเพื่อไปต่อ")
    cv.waitKey(0)
    cv.destroyAllWindows()


def process_one_image(letter, config):
    """ทำข้อ 1 - 2 - 3 ให้กับภาพหนึ่งภาพ แล้วเก็บผลลัพธ์ลงโฟลเดอร์ของภาพนั้น"""
    input_file = os.path.join(INPUT_DIR, f"{letter}.jpg")
    out_dir    = os.path.join(OUT_ROOT, letter)
    os.makedirs(out_dir, exist_ok=True)

    # ---- ข้อ 1) อ่านรูปภาพสี ----
    img = cv.imread(input_file)          # OpenCV อ่านมาเป็น BGR (ไม่ใช่ RGB)
    if img is None:
        print(f"[{letter}] ข้ามไป - อ่านไฟล์ {input_file} ไม่ได้")
        print("          ไฟล์ที่มีอยู่จริงในโฟลเดอร์ input:", os.listdir(INPUT_DIR) if os.path.isdir(INPUT_DIR) else "ไม่พบโฟลเดอร์")
        return

    original_shape = img.shape
    scale = WORK_WIDTH / img.shape[1]
    img   = cv.resize(img, (WORK_WIDTH, int(img.shape[0] * scale)), interpolation=cv.INTER_AREA)
    cv.imwrite(os.path.join(out_dir, "00_input.png"), img)

    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)

    print("=" * 66)
    print(f"[{letter}] {input_file}  {original_shape[1]}x{original_shape[0]} -> {img.shape[1]}x{img.shape[0]}")
    print(f"     โทนสีที่เลือกเก็บ : Hue = {config['hue']} +/- {config['tol']} องศา  ({config['desc']})")

    # แสดงว่าในภาพมีสีอะไรอยู่บ้าง (นับเฉพาะพิกเซลที่มีสีจริง ไม่นับเทา/ขาว/ดำ)
    colored = (hsv[:, :, 1] >= SAT_MIN) & (hsv[:, :, 2] >= VAL_MIN)
    hue_of_colored = get_hue_degree(hsv)[colored]
    print("     สัดส่วนพิกเซลที่มีสีจริง : {:.1f} %".format(100 * colored.mean()))
    tops = []
    for lo in range(0, 360, 30):
        n = int(np.sum((hue_of_colored >= lo) & (hue_of_colored < lo + 30)))
        if n > 0:
            tops.append((n, lo))
    tops.sort(reverse=True)
    for n, lo in tops[:3]:
        print(f"        ช่วง Hue {lo:3d}-{lo+30:3d} องศา : {n:7d} พิกเซล")

    # ---- ข้อ 2) เหลือเฉพาะโทนสีเดียว ที่เหลือเป็น Grayscale ----
    mask = make_hue_mask(hsv, config["hue"], config["tol"], SAT_MIN, VAL_MIN)
    cv.imwrite(os.path.join(out_dir, "01_mask.png"), mask)

    gray_all = cv.cvtColor(cv.cvtColor(img, cv.COLOR_BGR2GRAY), cv.COLOR_GRAY2BGR)
    cv.imwrite(os.path.join(out_dir, "02_grayscale_all.png"), gray_all)

    selective = keep_only_one_tone(img, mask)
    cv.imwrite(os.path.join(out_dir, "03_selective_color.png"), selective)

    kept = 100 * (mask == 255).mean()
    print(f"     ข้อ 2) พิกเซลที่ถูกเก็บสีไว้ : {kept:.1f} % ของภาพ")

    # ---- ข้อ 3) เปลี่ยนสีด้วย Modulo ในโดเมน Hue ----
    shown = []
    for shift in SHIFT_LIST:
        # 3.1 หมุนสีทั้งภาพ
        whole = rotate_hue_modulo(img, shift)
        cv.imwrite(os.path.join(out_dir, f"04_hue_shift_{shift:03d}_whole.png"), whole)

        # 3.2 หมุนสีเฉพาะโทนที่เลือกไว้ในข้อ 2 (ส่วนอื่นยังเป็น Grayscale)
        combo = rotate_hue_modulo(selective, shift, mask)
        cv.imwrite(os.path.join(out_dir, f"05_hue_shift_{shift:03d}_selective.png"), combo)

        if shift == 180:
            shown.append((f"hue +{shift} selective", combo))

    new_hues = [(config["hue"] + s) % 360 for s in SHIFT_LIST]
    print(f"     ข้อ 3) หมุนสี {SHIFT_LIST} องศา -> โทนเป้าหมายกลายเป็น {new_hues} องศา")
    print(f"     บันทึกไว้ที่ : {out_dir}")

    # แสดงภาพบนหน้าจอแบบเดโมของอาจารย์
    if SHOW:
        show_images(letter, [("input", img),
                             ("mask", mask),
                             ("selective color", selective)] + shown)


# ---------------- Main ----------------
os.makedirs(OUT_ROOT, exist_ok=True)

for letter, config in IMAGE_CONFIG.items():
    process_one_image(letter, config)

print("=" * 66)
print("เสร็จทั้งหมด - ผลลัพธ์แยกตามภาพอยู่ในโฟลเดอร์", OUT_ROOT)

# หมายเหตุ: SHIFT_LIST ควรใช้เลขคู่ เพราะ OpenCV เก็บ Hue เป็น 0-179
# ค่าองศาจึงกระโดดทีละ 2 ถ้าใช้เลขคี่ สีจะเพี้ยนเล็กน้อยจากการปัดเศษ
