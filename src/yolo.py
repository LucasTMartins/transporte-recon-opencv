# ==========================================
# Trabalho Visão Computacional
# Alunos:
# Lucas Martins de Oliveira
# Rodrigo Rodrigues Ribeiro Dutra
# Luiz Gustavo Madureira
# Unifan - Turma ESN7
# ==========================================

import os
import cv2
from ultralytics import YOLO

try:
    from google.colab import files
    from google.colab.patches import cv2_imshow
    COLAB = True
except:
    COLAB = False
    cv2_imshow = None

model = YOLO("yolov8n.pt")

VEHICLE_IDS = [2, 3, 5, 6, 7]

output_dir = "resultados_veiculos"
os.makedirs(output_dir, exist_ok=True)

if COLAB:
    print("Selecione imagens — apenas veículos serão detectados!")
    uploaded = files.upload()
    img_files = list(uploaded.keys())
else:
    print("Execução local detectada!")
    pasta_imgs = input("Digite o caminho da pasta contendo as imagens: ")
    img_files = [os.path.join(pasta_imgs, f) for f in os.listdir(pasta_imgs) if f.lower().endswith((".jpg",".png",".jpeg"))]

for img_path in img_files:
    print(f"\n Analisando: {img_path}")

    img = cv2.imread(img_path)
    results = model(img_path)

    total_veiculos = 0
    detections_summary = []

    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            if cls not in VEHICLE_IDS:
                continue

            total_veiculos += 1
            label = model.names[cls]
            conf = float(box.conf[0]) * 100

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections_summary.append((label, conf))

            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,255), 3)
            text = f"VEICULO - {conf:.2f}% ({label})"
            cv2.putText(img, text, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,0), 2)

    if COLAB:
        cv2_imshow(img)
    else:
        cv2.imshow("Resultado", img)
        cv2.waitKey(0)

    save_name = f"{output_dir}/veiculo_{os.path.basename(img_path)}"
    cv2.imwrite(save_name, img)

    print("\n====== RESULTADO ======")
    if total_veiculos == 0:
        print("⚠ Nenhum veículo encontrado.")
    else:
        for label, conf in detections_summary:
            print(f"{label}: {conf:.2f}%")

        print(f"\Total detectado: {total_veiculos} veículo(s)")

    print(f"Salvo em: {save_name}")
    print("========================\n")

print("FINALIZADO — Somente veículos detectados com sucesso!")
