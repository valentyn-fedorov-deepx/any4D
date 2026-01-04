import pickle
import numpy as np
import rerun as rr
import torch
import os

# --- НАЛАШТУВАННЯ ---
INPUT_PKL = "outputs/my_result.pkl"
OUTPUT_RRD = "my_result.rrd"

def convert():
    # 1. Перевірка файлу
    if not os.path.exists(INPUT_PKL):
        print(f"❌ Файл {INPUT_PKL} не знайдено!")
        return

    print(f"🔄 Завантаження {INPUT_PKL}...")
    with open(INPUT_PKL, "rb") as f:
        pred_result = pickle.load(f)

    # 2. Ініціалізація Rerun (запис у файл)
    print("🎥 Ініціалізація Rerun...")
    rr.init("Any4D_Conversion", spawn=False)

    # 3. Проходимо по кадрах
    # Сортуємо ключі, щоб кадри йшли по порядку (pred1, pred2, ...)
    sorted_keys = sorted([k for k in pred_result.keys() if k.startswith("pred")], 
                         key=lambda x: int(x.replace("pred", "")))

    for i, key in enumerate(sorted_keys):
        data = pred_result[key]
        
        # Отримуємо точки (враховуємо, що це може бути Tensor або Numpy)
        pts3d = data["pts3d"]
        
        # Якщо це список/кортеж або батч, беремо [0]
        if isinstance(pts3d, (list, tuple)) or (isinstance(pts3d, (np.ndarray, torch.Tensor)) and len(pts3d.shape) == 4):
             pts3d = pts3d[0]

        # Конвертуємо в numpy, якщо це torch tensor
        if isinstance(pts3d, torch.Tensor):
            pts3d = pts3d.detach().cpu().numpy()

        # Any4D часто видає карту (H, W, 3), Rerun хоче список точок (N, 3)
        # Тому робимо reshape
        if pts3d.ndim == 3: # (H, W, 3) або (3, H, W) -> треба перевірити
            if pts3d.shape[0] == 3: # Якщо канали перші (3, H, W) -> (H, W, 3)
                pts3d = np.transpose(pts3d, (1, 2, 0))
            pts3d = pts3d.reshape(-1, 3)

        if pts3d.size == 0:
            continue

        # --- ВАЖЛИВО: Встановлюємо час ---
        # Це створить повзунок (слайдер) знизу плеєра
        rr.set_time_sequence("frame_idx", i)
        
        # Логуємо точки
        # Використовуємо кольори, або просто білий колір
        rr.log(
            "world/reconstruction", 
            rr.Points3D(pts3d, colors=[200, 200, 200], radii=0.02)
        )
        
        if i % 5 == 0:
            print(f"Обробка кадру {i}/{len(sorted_keys)}...")

    # 4. Збереження у файл
    rr.save(OUTPUT_RRD)
    print(f"✅ Готово! Файл збережено: {OUTPUT_RRD}")
    print(f"👉 Відкрийте його тут: https://rerun.io/viewer або запустіть 'rerun {OUTPUT_RRD}'")

if __name__ == "__main__":
    convert()