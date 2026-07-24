"""
Assignment #5.1 - Convolution with dot / line filters (Intensity = 1)
310-3311 Image Processing

โจทย์ (สไลด์ Lecture 5 หน้า 33-34)
    วาดจุด หรือ เส้น เป็นรูปร่างต่าง ๆ ที่มีค่า Intensity เท่ากับ 1
    นำไป convolve กับภาพ  ->  What will happen? อธิบายว่าเกิดอะไรขึ้น เพราะอะไร

Input   : โฟลเดอร์ input/  (A.jpg ... E.jpg)
Process : สร้าง filter (kernel) ที่มีค่า 0 ทุกช่อง ยกเว้นจุดที่กำหนดให้มีค่า 1
          แล้วทำ convolution ระหว่างภาพกับ filter แต่ละแบบ
Output  : โฟลเดอร์ output/5_1/<ชื่อภาพ>/  เช่น output/5_1/A/

โปรแกรมนี้ทำ convolution 2 วิธี
    1) convolve_manual()  เขียนวนลูปเองทีละพิกเซลตามนิยามในสไลด์ ใช้พิสูจน์ว่าเข้าใจกลไก
    2) convolve()         เรียก cv.filter2D ของ OpenCV ใช้สร้างภาพผลลัพธ์จริงเพราะเร็วกว่ามาก
แล้วมีขั้นตอนตรวจสอบว่าทั้ง 2 วิธีให้ผลตรงกัน
"""

import os
import numpy as np
import cv2 as cv

# ---------------- Settings ----------------
INPUT_DIR  = "input"                         # โฟลเดอร์ที่เก็บภาพต้นฉบับ
OUT_ROOT   = os.path.join("output", "5_1")   # โฟลเดอร์ที่เก็บผลลัพธ์

PROCESS    = ["A"]            # ภาพที่จะประมวลผล เพิ่มเป็น ["A","B","C","D","E"] ได้เลยถ้าอยากทำครบ

WORK_WIDTH = 512    # ย่อภาพให้กว้างเท่ากันทุกครั้ง เพื่อให้ขนาด filter สัมพันธ์กับภาพเสมอ
KSIZE      = 101    # ขนาด filter ต้องเป็นเลขคี่ จะได้มีจุดกึ่งกลางที่ชัดเจน
CENTER     = KSIZE // 2   # = 50 คือตำแหน่งกึ่งกลางของ filter

SHOW         = True    # True = เปิดหน้าต่างแสดงภาพบนจอ (แบบเดโมของอาจารย์) / False = เซฟไฟล์อย่างเดียว
VERIFY       = True    # True = ตรวจสอบว่า convolution ที่เขียนเองตรงกับ cv.filter2D
VERIFY_WIDTH = 96      # ย่อภาพให้เล็กลงตอนตรวจสอบ เพราะการวนลูปใน Python ช้ามาก


# =====================================================================
#  ส่วนที่ 1 : Convolution ที่เขียนวนลูปเอง (ใช้พิสูจน์ความเข้าใจ)
# =====================================================================

def reflect101(i, n):
    """
    จำลองการจัดการขอบภาพแบบ BORDER_REFLECT_101 ซึ่งเป็นค่าเริ่มต้นของ cv.filter2D
    คือสะท้อนกลับโดยไม่นับพิกเซลริมซ้ำ  เช่น n=5 : ... 2 1 [0 1 2 3 4] 3 2 ...
    ต้องทำให้เหมือนกัน ผลถึงจะเทียบกันได้ตรง ๆ
    """
    if n == 1:
        return 0
    period = 2 * (n - 1)
    i = i % period
    return i if i < n else period - i


def convolve_manual(gray, kernel, normalize=True):
    """
    Convolution ที่เขียนวนลูปเองทีละพิกเซล ตามนิยามในสไลด์ (ใช้กับภาพ Grayscale 2 มิติ)

        out(y, x) = ผลรวมของ  kernel(i, j) * img(y + CENTER - i , x + CENTER - j)

    เครื่องหมายลบตรง (CENTER - i) คือสิ่งที่ทำให้เป็น convolution ไม่ใช่ correlation
    ถ้าเป็น correlation จะเป็นบวก (y - CENTER + i) แทน

    ฟังก์ชันนี้ช้ามาก ใช้เพื่อพิสูจน์ว่าเข้าใจกลไก ไม่ได้ใช้สร้างภาพผลลัพธ์จริง
    """
    ksize = kernel.shape[0]
    c = ksize // 2
    H, W = gray.shape

    k = kernel.astype(np.float64)
    if normalize and k.sum() != 0:
        k = k / k.sum()

    # เก็บเฉพาะช่องที่ค่าไม่เป็นศูนย์ เพราะช่องที่เป็น 0 คูณแล้วได้ 0 ไม่ต้องเสียเวลาวน
    points = [(i, j, k[i, j]) for i in range(ksize) for j in range(ksize) if k[i, j] != 0]

    out = np.zeros((H, W), dtype=np.float64)
    for y in range(H):
        for x in range(W):
            total = 0.0
            for (i, j, w) in points:
                sy = reflect101(y + c - i, H)
                sx = reflect101(x + c - j, W)
                total += w * gray[sy, sx]
            out[y, x] = total

    return np.clip(out + 0.5, 0, 255).astype(np.uint8)   # +0.5 = ปัดเศษแบบเดียวกับ OpenCV


def demo_manual_calculation():
    """
    สาธิตการคำนวณ convolution ด้วยมือบนเมทริกซ์เล็ก ๆ แบบเดียวกับตัวอย่างในสไลด์
    เพื่อให้เห็นว่าตัวเลขแต่ละช่องมาจากไหน
    """
    print("=" * 66)
    print("สาธิตการคำนวณ Convolution ทีละช่อง (เมทริกซ์ 5x5 กับ filter 3x3)")
    print("=" * 66)

    img = np.array([[ 10,  20,  30,  40,  50],
                    [ 60,  70,  80,  90, 100],
                    [110, 120, 130, 140, 150],
                    [160, 170, 180, 190, 200],
                    [210, 220, 230, 240, 250]], dtype=np.uint8)

    print("ภาพเข้า (5x5):")
    print(img)

    # ---- แบบที่ 1 : filter เฉลี่ย 3x3 (ทุกช่องมีค่า 1) ----
    avg = np.ones((3, 3), dtype=np.float32)
    print("\n[1] filter เฉลี่ย 3x3 (ทุกช่อง = 1 แล้วหารด้วย 9):")
    print(avg.astype(int))

    print("\n    คำนวณช่องกลาง out(2,2) ด้วยมือ:")
    total = 0.0
    for i in range(3):
        for j in range(3):
            sy, sx = 2 + 1 - i, 2 + 1 - j          # ใช้สูตร y + CENTER - i
            v = int(img[sy, sx])
            total += (1 / 9) * v
            print(f"      kernel[{i}][{j}]=1/9  x  img[{sy}][{sx}]={v:3d}   ->  สะสม = {total:7.2f}")
    print(f"    ผลรวม = {total:.2f}  ->  ปัดเศษได้ {int(total + 0.5)}")

    out_avg = convolve_manual(img, avg, normalize=True)
    print("\n    ผลลัพธ์ทั้งภาพ:")
    print(out_avg)

    # ---- แบบที่ 2 : filter จุดเดียวที่มุมขวาบน (แสดง shifting property) ----
    dot = np.zeros((3, 3), dtype=np.float32)
    dot[0, 2] = 1.0
    print("\n[2] filter จุดเดียวที่มุมขวาบน (Intensity = 1):")
    print(dot.astype(int))

    out_dot = convolve_manual(img, dot, normalize=True)
    print("\n    ผลลัพธ์ทั้งภาพ:")
    print(out_dot)
    print("    สังเกต: ค่าทุกตัวเลื่อนขึ้น 1 แถว และไปทางขวา 1 หลัก")
    print("            เช่น out[1][1] =", out_dot[1, 1], "ซึ่งเดิมคือ img[2][0] =", img[2, 0])
    print("            ตรงกับ shifting property ของ delta function พอดี")


def verify_manual_vs_opencv(gray, filters):
    """เทียบผลของ convolution ที่เขียนเอง กับผลของ cv.filter2D ว่าตรงกันหรือไม่"""
    print("=" * 66)
    print(f"ตรวจสอบ: convolution ที่เขียนเอง  vs  cv.filter2D  (ภาพขนาด {gray.shape[1]}x{gray.shape[0]})")
    print("=" * 66)

    all_ok = True
    for name, points in filters.items():
        kernel = make_filter(KSIZE, points)
        mine   = convolve_manual(gray, kernel, normalize=True)
        opencv = convolve(gray, kernel, normalize=True)

        diff = cv.absdiff(mine, opencv)
        ok = diff.max() <= 1          # ต่างได้ไม่เกิน 1 ระดับ จากการปัดเศษ
        all_ok = all_ok and ok
        print(f"   {name:22s} | ต่างกันมากสุด {diff.max():3d} | เฉลี่ย {diff.mean():6.4f} | {'ตรงกัน' if ok else 'ไม่ตรง'}")

    print("-" * 66)
    print("สรุป:", "ทั้งสองวิธีให้ผลตรงกัน แสดงว่าเข้าใจกลไกถูกต้อง" if all_ok else "ยังมีจุดที่ไม่ตรง ต้องตรวจสอบ")
    return all_ok


# =====================================================================
#  ส่วนที่ 2 : Convolution ด้วย OpenCV (ใช้สร้างภาพผลลัพธ์จริง)
# =====================================================================

def make_filter(ksize, points):
    """
    สร้าง filter ขนาด ksize x ksize
    ทุกช่องมีค่า 0 ยกเว้นตำแหน่ง (row, col) ที่ระบุใน points ซึ่งมีค่า Intensity = 1
    """
    f = np.zeros((ksize, ksize), dtype=np.float32)
    for (row, col) in points:
        f[row, col] = 1.0
    return f


def convolve(image, kernel, normalize=True):
    """
    ทำ convolution ระหว่างภาพกับ kernel ด้วย OpenCV

    หมายเหตุสำคัญ:
        cv.filter2D ของ OpenCV ทำ "correlation" ไม่ใช่ "convolution"
        ถ้าต้องการ convolution ตามนิยามคณิตศาสตร์ ต้องพลิก kernel ทั้งแนวตั้งและแนวนอนก่อน
        (cv.flip(kernel, -1) คือการพลิกทั้ง 2 แกนพร้อมกัน)

    normalize=True   หารด้วยผลรวมของ kernel เพื่อให้ความสว่างรวมของภาพเท่าเดิม
    normalize=False  ไม่หาร ค่าของหลาย ๆ จุดจะบวกกันจนเกิน 255 แล้วถูกตัดทิ้ง (saturate)
    """
    k = cv.flip(kernel, -1)          # flip ทั้ง 2 แกน => เปลี่ยน correlation ให้เป็น convolution
    if normalize and k.sum() != 0:
        k = k / k.sum()
    return cv.filter2D(image, -1, k)


def save_filter_picture(kernel, path, display_size=303):
    """บันทึกภาพของ filter เอง (จุดที่มีค่า 1 = สีขาว, ค่า 0 = สีดำ) ขยายให้มองเห็นง่าย"""
    pic = (kernel * 255).astype(np.uint8)
    pic = cv.resize(pic, (display_size, display_size), interpolation=cv.INTER_NEAREST)
    cv.imwrite(path, pic)


def build_filters():
    """
    นิยาม filter แต่ละแบบ
    แต่ละ filter คือรายการตำแหน่ง (row, col) ที่ให้ค่า Intensity = 1
    """
    return {
        # 1) จุดเดียว "ตรงกลาง" -> ควรได้ภาพเดิมทุกประการ
        "01_dot_center": [(CENTER, CENTER)],

        # 2) จุดเดียวแต่ "ไม่อยู่ตรงกลาง" (เยื้องขึ้นบน 30 px และไปทางขวา 30 px)
        "02_dot_offset": [(CENTER - 30, CENTER + 30)],

        # 3) เส้นทแยงมุม 5 จุด (แบบเดียวกับตัวอย่างในสไลด์)
        "03_line_diagonal": [(CENTER + d, CENTER + d) for d in (-40, -20, 0, 20, 40)],

        # 4) เส้นแนวนอน 9 จุด
        "04_line_horizontal": [(CENTER, CENTER + d) for d in range(-40, 41, 10)],

        # 5) เส้นแนวตั้ง 9 จุด
        "05_line_vertical": [(CENTER + d, CENTER) for d in range(-40, 41, 10)],

        # 6) รูปกากบาท (เส้นแนวนอน + เส้นแนวตั้ง)
        "06_cross": [(CENTER, CENTER + d) for d in range(-40, 41, 10)]
                  + [(CENTER + d, CENTER) for d in range(-40, 41, 10)],

        # 7) จุดกระจาย 3 จุด -> ควรได้ภาพซ้อนกัน 3 ชุด
        "07_three_dots": [(CENTER - 35, CENTER), (CENTER + 25, CENTER - 35), (CENTER + 25, CENTER + 35)],
    }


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


# =====================================================================
#  ส่วนที่ 3 : ประมวลผลภาพจริง
# =====================================================================

def process_one_image(letter):
    """ทำ convolution ทุก filter ให้กับภาพหนึ่งภาพ แล้วเก็บผลลัพธ์ลงโฟลเดอร์ของภาพนั้น"""
    input_file = os.path.join(INPUT_DIR, f"{letter}.jpg")
    out_dir    = os.path.join(OUT_ROOT, letter)
    os.makedirs(out_dir, exist_ok=True)

    img = cv.imread(input_file)
    if img is None:
        print(f"[{letter}] ข้ามไป - อ่านไฟล์ {input_file} ไม่ได้")
        print("          ไฟล์ที่มีอยู่จริงในโฟลเดอร์ input:", os.listdir(INPUT_DIR) if os.path.isdir(INPUT_DIR) else "ไม่พบโฟลเดอร์")
        return

    original_shape = img.shape

    # ย่อภาพให้กว้าง WORK_WIDTH โดยรักษาสัดส่วนเดิม
    scale = WORK_WIDTH / img.shape[1]
    img   = cv.resize(img, (WORK_WIDTH, int(img.shape[0] * scale)), interpolation=cv.INTER_AREA)
    cv.imwrite(os.path.join(out_dir, "00_input.png"), img)

    print("=" * 66)
    print(f"[{letter}] {input_file}  {original_shape[1]}x{original_shape[0]} -> {img.shape[1]}x{img.shape[0]}")
    print(f"     ขนาด filter : {KSIZE} x {KSIZE}  | จุดกึ่งกลาง = {CENTER}")

    filters = build_filters()
    results = {}

    for name, points in filters.items():
        kernel = make_filter(KSIZE, points)

        save_filter_picture(kernel, os.path.join(out_dir, f"{name}_filter.png"))

        # ผลลัพธ์แบบ normalize (หารด้วยจำนวนจุด) - ความสว่างรวมเท่าเดิม
        out_norm = convolve(img, kernel, normalize=True)
        cv.imwrite(os.path.join(out_dir, f"{name}_result.png"), out_norm)
        results[name] = out_norm

        # ผลลัพธ์แบบไม่ normalize - ใช้ดูว่าค่าบวกกันจนล้น 255 อย่างไร (เฉพาะ filter ที่มีมากกว่า 1 จุด)
        if len(points) > 1:
            out_raw = convolve(img, kernel, normalize=False)
            cv.imwrite(os.path.join(out_dir, f"{name}_result_no_normalize.png"), out_raw)

        # วัดว่าผลลัพธ์ต่างจากภาพเดิมมากแค่ไหน (ใช้ยืนยันข้อ 1 ว่าได้ภาพเดิมจริง)
        diff = cv.absdiff(img, out_norm).mean()
        print(f"     {name:22s} | จำนวนจุด = {len(points):2d} | ค่าต่างจากภาพเดิมเฉลี่ย = {diff:6.2f}")

    print(f"     บันทึกไว้ที่ : {out_dir}")

    # ตรวจสอบว่า convolution ที่เขียนเองให้ผลตรงกับ OpenCV
    if VERIFY:
        s      = VERIFY_WIDTH / img.shape[1]
        small  = cv.resize(img, (VERIFY_WIDTH, int(img.shape[0] * s)), interpolation=cv.INTER_AREA)
        gray   = cv.cvtColor(small, cv.COLOR_BGR2GRAY)
        verify_manual_vs_opencv(gray, filters)

    # แสดงภาพบนหน้าจอแบบเดโมของอาจารย์
    if SHOW:
        show_images(letter, [
            ("input",            img),
            ("dot center",       results["01_dot_center"]),
            ("dot offset",       results["02_dot_offset"]),
            ("line diagonal",    results["03_line_diagonal"]),
        ])


# ---------------- Main ----------------
os.makedirs(OUT_ROOT, exist_ok=True)

if VERIFY:
    demo_manual_calculation()

for letter in PROCESS:
    process_one_image(letter)

print("=" * 66)
print("เสร็จทั้งหมด - ผลลัพธ์แยกตามภาพอยู่ในโฟลเดอร์", OUT_ROOT)
