folder = r"data/train/HR"

for img_name in os.listdir(folder):
    img_path = os.path.join(folder, img_name)
    img = cv2.imread(img_path)

    if img is None:
        print(f"Skipping {img_name}")
        continue

    lr = cv2.resize(img, (img.shape[1]//4, img.shape[0]//4))
