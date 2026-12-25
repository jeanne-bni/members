# 顔の位置を計算する（GitHub Actions で自動実行）
# faces/in/<写真ID>.jpg を読み、顔が円の真ん中に来る「横位置・縦位置・大きさ(%)」を faces/pos.json に書く
# 管理表のスクリプトが pos.json を読み、「写真の位置」タブに自動で入れる
import cv2, glob, json, os, sys, urllib.request

ROOT = sys.argv[1] if len(sys.argv) > 1 else 'faces'
POS = os.path.join(ROOT, 'pos.json')
MODEL = '/tmp/yunet.onnx'
URL = 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
FACE_W = 0.40   # 顔の幅を円の直径の何割にするか
FACE_Y = 0.47   # 顔の中心を円の上から何割の高さに置くか

def yunet():
    try:
        if not os.path.exists(MODEL) or os.path.getsize(MODEL) < 100000:
            urllib.request.urlretrieve(URL, MODEL)
        return cv2.FaceDetectorYN.create(MODEL, '', (320, 320), 0.7)
    except Exception as e:
        print('YuNet使えず:', e); return None

HAAR = cv2.CascadeClassifier(os.environ.get('HAAR') or (cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'))

def find_face(img, det):
    h, w = img.shape[:2]
    if det is not None:
        det.setInputSize((w, h))
        _, faces = det.detect(img)
        if faces is not None and len(faces):
            f = max(faces, key=lambda f: f[2] * f[3])
            return float(f[0]), float(f[1]), float(f[2]), float(f[3])
    g = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    fs = HAAR.detectMultiScale(g, 1.1, 5, minSize=(max(24, w // 12), max(24, w // 12)))
    if len(fs):
        x, y, fw, fh = max(fs, key=lambda f: f[2] * f[3])
        return float(x), float(y), float(fw), float(fh)
    return None

def position(w, h, box):
    x, y, bw, bh = box
    fx, fy, fw, r = (x + bw / 2) / w, (y + bh / 2) / h, bw / w, h / w
    z = min(350.0, max(100.0, 100.0 / r, 100.0 * FACE_W / fw))
    W = z / 100.0; H = W * r
    px = 50.0 if abs(1 - W) < 1e-6 else (0.5 - fx * W) / (1 - W) * 100
    py = 50.0 if abs(1 - H) < 1e-6 else (FACE_Y - fy * H) / (1 - H) * 100
    clamp = lambda v: round(min(100.0, max(0.0, v)), 1)
    return {'x': clamp(px), 'y': clamp(py), 'z': round(z, 1)}

def main():
    pos = json.load(open(POS, encoding='utf-8')) if os.path.exists(POS) else {}
    det = None; done = 0
    for f in sorted(glob.glob(os.path.join(ROOT, 'in', '*.jpg'))):
        pid = os.path.splitext(os.path.basename(f))[0]
        if pid in pos: continue
        if det is None: det = yunet() or False
        img = cv2.imread(f)
        if img is None: pos[pid] = None; continue
        box = find_face(img, det or None)
        pos[pid] = position(img.shape[1], img.shape[0], box) if box else None
        print(pid, pos[pid]); done += 1
    json.dump(pos, open(POS, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, sort_keys=True)
    print('計算した写真:', done)

if __name__ == '__main__':
    main()
